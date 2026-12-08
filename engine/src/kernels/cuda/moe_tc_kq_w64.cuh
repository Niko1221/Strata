// moe_tc_kq_w64.cuh - Spec K7-2: Blackwell sm_120 (sm_80+) O(1) tile-split Swap-AB INT8 Tensor Core
// grouped MoE for K-quant experts (Q4_K=12, Q5_K=13, Q6_K=14) at wide verify / batch windows (T=16..64).
//
// Design:
//   1. `moe_tc_kq_build_tiles_kernel`: 1-CTA deterministic prefix sum over active groups [0..n_groups),
//      splitting each group into BN=16 token tiles into scratch-resident `tile_desc[]` (0 extra VRAM,
//      0 global atomics, 100% CUDA-Graph safe).
//   2. `moe_tc_kq_gu_kernel<TG>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      32 gate + 32 up rows x <=16 tokens per tile (mma.m16n8k32 for Q4_K/Q5_K, m16n8k16 for Q6_K),
//      skipping the 2nd N-tile when r_cnt <= 8, followed by union-shared SMEM SwiGLU + Q8_1 quantization
//      written directly to `hq` (<=19 KiB SMEM -> 4-6 CTAs/SM, 0 intermediate gate/up/h global traffic).
//   3. `moe_tc_kq_down_kernel<TD>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      64 output rows x <=16 tokens per tile with coalesced float4 union-SMEM epilogue (lock-free,
//      0 atomicAdd, <=19 KiB SMEM -> 4-6 CTAs/SM).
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
    else return 212;   // 210 B padded to 4-byte alignment in SMEM
}

// Stage 0: 1-CTA O(1) deterministic tile descriptor builder (0 atomics, 0 extra VRAM).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
__global__ void __launch_bounds__(512) moe_tc_kq_build_tiles_kernel(
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    int32_t* total_ntiles_,
    uint32_t* tile_desc_,
    int max_groups,
    int max_tiles,
    int min_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    int32_t* STRATA_PDL_RESTRICT total_ntiles = total_ntiles_;
    uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;

    __shared__ int32_t s_warp_sum[16];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_trigger();
    pdl_wait();

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    if (ng > max_groups) ng = max_groups;
    if (ng > 512) ng = 512;

    int r0 = 0, cnt = 0, nt = 0;
    if (tid < ng) {
        r0 = grp_start[tid];
        const int r1 = grp_start[tid + 1];
        cnt = (r1 > r0) ? (r1 - r0) : 0;
        nt = (cnt >= min_cnt) ? ((cnt + kW64TcBN - 1) / kW64TcBN) : 0;
    }

    int val = nt;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        if (lane >= s) val += y;
    }
    if (lane == 31) s_warp_sum[warp] = val;
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            if (lane >= s) wv += y;
        }
        if (lane < 16) s_warp_sum[lane] = wv;
    }
    __syncthreads();

    const int base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl = base + val - nt;
    if (tid == 511) {
        const int tot = base + val;
        total_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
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
    }
#else
    (void) grp_start_; (void) n_groups_; (void) total_ntiles_; (void) tile_desc_;
    (void) max_groups; (void) max_tiles; (void) min_cnt;
    __trap();
#endif
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// `blk0` = SMEM row (r0 = warp_row0 + g), `blk1` = SMEM row (r1 = r0 + 8), `g = lane>>2`, `tig = lane&3`.
template <int GTYPE>
__device__ __forceinline__ void w64_tc_mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const int8_t* s_xq, const float* s_dx, const float* s_xs,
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
#pragma unroll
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

                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (g * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (g * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig, t1 = t0 + 1;
                    acc[0][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[0][0]));
                    acc[0][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[0][1]));
                    acc[0][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[0][2]));
                    acc[0][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig, t1 = t0 + 1;
                    acc[1][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[1][0]));
                    acc[1][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[1][1]));
                    acc[1][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[1][2]));
                    acc[1][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[1][3]));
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
#pragma unroll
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

                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (g * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (g * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig, t1 = t0 + 1;
                    acc[0][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[0][0]));
                    acc[0][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[0][1]));
                    acc[0][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[0][2]));
                    acc[0][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig, t1 = t0 + 1;
                    acc[1][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[1][0]));
                    acc[1][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[1][1]));
                    acc[1][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[1][2]));
                    acc[1][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ6K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

                    {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (g * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig, t1 = t0 + 1;
                        acc[0][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig, t1 = t0 + 1;
                        acc[1][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq; (void) s_dx; (void) s_xs;
    (void) g; (void) tig; (void) r_cnt; (void) acc;
#endif
}

// Warp-coalesced, zero-division loader for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block from global expert weight matrix into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_load_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    if constexpr (GTYPE == kW64TcQ4K || GTYPE == kW64TcQ5K) {
        // 8 half-warps x 8 rows/half-warp = 64 rows; each half-warp issues 1 contiguous 144B/176B transaction per row!
        constexpr int U4_R = SB_B / 16;   // 9 (Q4_K) or 11 (Q5_K)
        const int hw = tid >> 4;          // 0..7
        const int hl = tid & 15;          // 0..15
        if (hl < U4_R) {
            const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
            const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sr = hw * 8 + i;
                const uint8_t* src = base + (size_t) (r0 + i) * row_bytes + k_off + (size_t) hl * 16u;
                *reinterpret_cast<uint4*>(s_w + (size_t) sr * SB_S + (size_t) hl * 16u) =
                    *reinterpret_cast<const uint4*>(src);
            }
        }
    } else {
        // Q6_K (210 B/row): 4 warps x 16 rows/warp = 64 rows, coalesced 32-bit LDG.32 (+ __funnelshift_r on odd kb)!
        const int warp = tid >> 5;   // 0..3
        const int lane = tid & 31;
        const uint8_t* base = (!SPLIT_HALF || warp < 2) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || warp < 2) ? (warp * 16) : ((warp - 2) * 16);
        const uintptr_t addr0 = reinterpret_cast<uintptr_t>(base + k_off);
        const bool row4 = (row_bytes & 3u) == 0u;
        if (row4 && (addr0 & 3u) == 0u) {
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = warp * 16 + i;
                const uint8_t* rp = base + (size_t) (r0 + i) * row_bytes + k_off;
                uint8_t* dp = s_w + (size_t) sr * SB_S;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(rp);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(dp);
                dst32[lane] = src32[lane];
                if (lane < 20) dst32[32 + lane] = src32[32 + lane];
                if (lane == 20) *reinterpret_cast<uint16_t*>(dp + 208) = *reinterpret_cast<const uint16_t*>(rp + 208);
            }
        } else if (row4 && kb > 0 && (addr0 & 3u) == 2u) {
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = warp * 16 + i;
                const uint8_t* rp = base + (size_t) (r0 + i) * row_bytes + k_off;
                uint8_t* dp = s_w + (size_t) sr * SB_S;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(rp - 2);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(dp);
                const uint32_t v0 = src32[lane];
                const uint32_t v1 = __shfl_down_sync(0xffffffffu, v0, 1);
                const uint32_t w0 = (lane < 21) ? src32[32 + lane] : 0u;
                const uint32_t v32 = __shfl_sync(0xffffffffu, w0, 0);
                dst32[lane] = __funnelshift_r(v0, (lane == 31) ? v32 : v1, 16);
                const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
                if (lane < 20) dst32[32 + lane] = __funnelshift_r(w0, w1, 16);
                if (lane == 20) *reinterpret_cast<uint16_t*>(dp + 208) = (uint16_t) (w0 >> 16);
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                const int sr = warp * 16 + i;
                const uint8_t* rp = base + (size_t) (r0 + i) * row_bytes + k_off;
                uint8_t* dp = s_w + (size_t) sr * SB_S;
                for (int c = lane; c < 105; c += 32) {
                    *reinterpret_cast<uint16_t*>(dp + c * 2) = *reinterpret_cast<const uint16_t*>(rp + c * 2);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
template <int TG>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_gu_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kNeedXs = (TG == kW64TcQ4K || TG == kW64TcQ5K);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        struct {
            float gate[kW64TcBN][32];
            float up[kW64TcBN][32];
        } epi;
    } u;
    __shared__ alignas(16) int8_t s_xq[kW64TcBN * 256];
    __shared__ alignas(16) float s_dx[kW64TcBN * 8];
    __shared__ alignas(16) float s_xs[kNeedXs ? (kW64TcBN * 8) : 1];
    __shared__ int32_t s_tok[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    pdl_trigger();
    pdl_wait();

    const int ntile = (int) blockIdx.y;
    if (ntile >= total_ntiles_p[0]) return;
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);   // n_ff / 32
    const int n_sb = (int) (L.n_embd >> 8);    // n_embd / 256
    const int nb_x = (int) (L.n_embd >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            // Load <=16 tokens x 8 Q8_1 blocks into s_xq / s_dx / s_xs (1 thread = 1 Q8_1 block!)
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const float d8 = __low2float(xb->ds);
                s_dx[tid] = d8;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(s_xq + tid * 32);
                int qsum = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint32_t w = src_q[q];
                    dst_q[q] = w;
                    if constexpr (kNeedXs) qsum = __dp4a(0x01010101, (int) w, qsum);
                }
                if constexpr (kNeedXs) s_xs[tid] = d8 * (float) qsum;
            } else {
                s_dx[tid] = 0.0f;
                if constexpr (kNeedXs) s_xs[tid] = 0.0f;
                uint4* dst_q = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst_q[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_q[1] = make_uint4(0u, 0u, 0u, 0u);
            }

            // Load 32 gate rows into s_w[0..31] and 32 up rows into s_w[32..63] (coalesced, zero division)
            w64_tc_load_w64<TG, true>(u.sw, w_gate, w_up, row_bytes, kb, tid);
            __syncthreads();

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            w64_tc_mma_sb<TG>(u.sw + (size_t) wr0 * SB_S, u.sw + (size_t) wr1 * SB_S,
                              s_xq, s_dx, s_xs, g, tig, r_cnt, acc);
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
    __shared__ alignas(16) int8_t s_xq[kW64TcBN * 256];
    __shared__ alignas(16) float s_dx[kW64TcBN * 8];
    __shared__ alignas(16) float s_xs[kNeedXs ? (kW64TcBN * 8) : 1];
    __shared__ int32_t s_dst[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    pdl_trigger();
    pdl_wait();

    const int ntile = (int) blockIdx.y;
    if (ntile >= total_ntiles_p[0]) return;
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (L.n_ff >> 8);        // n_ff / 256
    const int nb_h = (int) (L.n_ff >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int tk = tid >> 3;
            const int b8 = tid & 7;
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const float d8 = __low2float(hb->ds);
                s_dx[tid] = d8;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(s_xq + tid * 32);
                int qsum = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint32_t w = src_q[q];
                    dst_q[q] = w;
                    if constexpr (kNeedXs) qsum = __dp4a(0x01010101, (int) w, qsum);
                }
                if constexpr (kNeedXs) s_xs[tid] = d8 * (float) qsum;
            } else {
                s_dx[tid] = 0.0f;
                if constexpr (kNeedXs) s_xs[tid] = 0.0f;
                uint4* dst_q = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst_q[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_q[1] = make_uint4(0u, 0u, 0u, 0u);
            }

            w64_tc_load_w64<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid);
            __syncthreads();

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            w64_tc_mma_sb<TD>(u.sw + (size_t) wr0 * SB_S, u.sw + (size_t) wr1 * SB_S,
                              s_xq, s_dx, s_xs, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue (lock-free, 0 atomicAdd)
        const int lr0 = warp * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][lr0] = acc[0][0]; u.sout[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][lr0] = acc[0][1]; u.sout[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][lr0] = acc[1][0]; u.sout[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][lr0] = acc[1][1]; u.sout[8 + t1][lr1] = acc[1][3]; }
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
        cudaFuncAttributes fa{};
        const bool ok_bin = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            strata::cc_major_of(maj) >= 8 && sms > 0 &&
                            cudaFuncGetAttributes(&fa, moe_tc_kq_gu_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok_bin) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            sm_cache[dev].store(sms, std::memory_order_relaxed);
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;   // desktop sm_120, a #8211 part: opt-in (strata/core/nv8211.hpp); sm_121 Spark opt-in only
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    sm_cnt_out = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm_cnt_out <= 0) sm_cnt_out = 1;
    if (want > 0) return want;
    return c == 2 ? 5 : 0;   // Default mode 5 on desktop sm_120: Hot/Cold cnt>8 disjoint split (T>=32, 8x smaller TC grid)
}

// Returns:
//   0 = skipped (caller runs standard mode-8 for all experts)
//   1 = ALL experts GU+Down complete in TC (caller returns immediately)
//   2 = ALL experts GU complete in TC, Down delegated to mode-8 (mode=3/4 Q6_K Down)
//   3 = HOT experts (cnt > 8) GU+Down complete in TC; caller runs cold-only (cnt <= 8) mode-8 GU+Down (mode=5/6/7)
//   4 = HOT experts (cnt > 8) GU complete in TC; caller runs cold-only mode-8 GU + full mode-8 Q6_K Down (mode=7 Q6_K)
static int launch_moe_w64_tc_kq(
    const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch, float* out,
    bool hot_cold_ok, cudaStream_t s) {
    if (cap_entries < 256 || cap_entries > 4096 || cap_groups <= 0 || cap_groups > 512) return 0;
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_embd % 256) != 0 || (L.n_ff % 256) != 0) return 0;
    if ((L.up_off & 15u) != 0 || (L.down_off & 15u) != 0) return 0;
    if (!moe_w64_tc_type_ok(L.gu_type) || !moe_w64_tc_type_ok(L.d_type)) return 0;
    int sm_cnt = 1;
    // STRATA_SM120_PERF=1 sets STRATA_EXP_MODE=8 at startup; allow default auto-dispatch when exp_mode() == 8!
    const int mode = moe_w64_tc_mode(sm_cnt, exp_mode() == 8);
    (void) sm_cnt;
    if (mode <= 0) return 0;
    // mode=1/2: all-TC at T>=32/48; mode=3/4: all-TC GU + hybQ6 Down at T>=32/48;
    // mode=5/6: Hot/Cold cnt>8 disjoint split (all K-quants hot in TC, cold<=8 in mode-8) at T>=32/48;
    // mode=7:   Hot/Cold cnt>8 disjoint split at T>=32 with hybQ6 (Q6_K Down stays full mode-8).
    const bool hot_only = (mode >= 5);
    if (hot_only && !hot_cold_ok) return 0;
    const int min_ent = (mode == 2 || mode == 4 || mode == 6) ? 384 : 256;
    if (cap_entries < min_ent) return 0;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    // For hot_only (cnt >= 9, BN = 16): ceil(cnt / 16) <= cnt / 8 for every integer cnt >= 9,
    // so sum(n_tiles) <= cap_entries / 8 (8x smaller TC grid than full-mode cap_entries!).
    const int min_cnt = hot_only ? 9 : 1;
    const int max_tiles = hot_only ? (int) ((cap_entries + 7) / 8) : (int) cap_entries;
    if ((size_t) max_tiles * sizeof(uint32_t) + 64u > 3u * fa) return 0;

    int32_t* total_ntiles = reinterpret_cast<int32_t*>(scratch);
    uint32_t* tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 16);
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3u * fa);

    const dim3 grid_gu((unsigned) (L.n_ff >> 5), (unsigned) max_tiles);
    const dim3 grid_dn((unsigned) (L.n_embd >> 6), (unsigned) max_tiles);

    launch_pdl(moe_tc_kq_build_tiles_kernel, dim3(1), dim3(512), 0, s,
               grp_start, n_groups, total_ntiles, tile_desc, (int) cap_groups, max_tiles, min_cnt);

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
