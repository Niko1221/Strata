#pragma once
// engine/src/glimmer/glimmer_tiled_sm86.cuh
// Clean-room MIT Lossless In-Place 16-Row MMA-Tiled Q4_K (144 B/256) & Q6_K (210 B/256)
// Direct-__ldg Tensor Core & DP4A Kernels for NVIDIA Ampere (sm_86).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Design (0 bytes extra VRAM, 100% mathematically lossless vs row-major GGUF):
//   - Q4KTiledChunk (2,304 B = 16 rows x 144 B = 72 exact 32B L2 sectors, 0 sector split):
//       uint4 meta[16]     (256 B): exact row 0..15 GGUF Q4_K 16B headers (dm + 12B scales)
//       uint4 qs[4][32]   (2048 B): pair j=0..3, lane=g*4+tig -> {r0_lo, r0_hi, r1_lo, r1_hi}
//   - Q6KTiledChunk (3,360 B = 16 rows x 210 B = 105 exact 32B L2 sectors, 0 sector split):
//       uint16_t d_f16[16] (32 B) + int8_t sc[16][16] (256 B) + uint4 ql[4][32] (2048 B)
//       + uint4 qh[2][32] (1024 B)
//   - Eliminates ALL weight SMEM (0 B weight SMEM, only 5 KiB activation SMEM -> 8-9 CTAs/SM,
//     32-40 warps/SM), ALL cp.async 144B unaligned sector waste, ALL cross-warp reduction for
//     non-Split-K GEMM, and ALL per-rm v0/v1 branches (0 spills, 48-64 regs).
//   - Also provides coalesced prefill dequantizers (FP16, BF16, INT8 row-scale) and 880 GB/s
//     T=1..3 DP4A GEMV + fused QKVG + fused FFN Gate+Up+SwiGLU->Q8_1 directly on tiled weights.

#include "glimmer_pdl.cuh"
#include "glimmer_iq_repack.cuh"
#include "glimmer_tc16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::tiled86 {

enum TiledKind : int {
    kNone  = 0,
    kQ4K   = 1, // in-place d_ptr (2304 B / 16x256, 0 B overhead)
    kQ6K   = 2, // in-place d_ptr (3360 B / 16x256, 0 B overhead)
    kQ3K   = 3, // in-place d_ptr (1760 B / 16x256, 0 B overhead)
    kQ2K   = 4, // in-place d_ptr (1344 B / 16x256, 0 B overhead)
    kIQ4XS = 5, // in-place d_ptr (2176 B / 16x256, 0 B overhead)
    kR4    = 6, // evictable d_repack shadow (2240 B / 16x256, 2.8% smaller than row-major R4)
    kIQ1M  = 7, // in-place d_ptr (896 B / 16x256, 0 B overhead)
    kIQ2XXS= 8, // in-place d_ptr (1056 B / 16x256, 0 B overhead)
    kIQ2XS = 9, // in-place d_ptr (1184 B / 16x256, 0 B overhead)
    kIQ2S  = 10,// in-place d_ptr (1312 B / 16x256, 0 B overhead)
    kIQ3XXS= 11,// in-place d_ptr (1568 B / 16x256, 0 B overhead)
    kIQ3S  = 12,// in-place d_ptr (1760 B / 16x256, 0 B overhead)
};

inline bool is_iq_tiled(int kind) noexcept {
    return kind >= kIQ1M && kind <= kIQ3S;
}

inline bool is_inplace_tiled(int kind) noexcept {
    return (kind >= kQ4K && kind <= kIQ4XS) || is_iq_tiled(kind);
}

inline int tiled_kind_for_qtype(int qtype) noexcept {
    switch (qtype) {
    case 12: return kQ4K;
    case 14: return kQ6K;
    case 11: return kQ3K;
    case 10: return kQ2K;
    case 23: return kIQ4XS;
    case 29: return kIQ1M;
    case 16: return kIQ2XXS;
    case 17: return kIQ2XS;
    case 22: return kIQ2S;
    case 18: return kIQ3XXS;
    case 21: return kIQ3S;
    default: return kNone;
    }
}

struct alignas(16) Q3KTiledChunk {
    uint16_t d_f16[16];     // 32 B
    uint32_t sc0[16];       // 64 B: raw scales[0..3]
    uint32_t sc1[16];       // 64 B: raw scales[4..7]
    uint32_t sc2[16];       // 64 B: raw scales[8..11]
    uint4    hmask[32];     // 512 B: {r0_lo16, r0_hi16, r1_lo16, r1_hi16}
    uint4    qs[2][32];     // 1024 B: n=0..1 -> {r0_lo16, r0_hi16, r1_lo16, r1_hi16}
};
static_assert(sizeof(Q3KTiledChunk) == 1760, "Q3KTiledChunk must be 1760 B == 16 * 110 B (55 x 32B sectors)");

struct alignas(16) Q2KTiledChunk {
    uint32_t dm[16];        // 64 B: half2(d, dmin)
    uint4    sc[16];        // 256 B: 16 B scales/mins per row
    uint4    qs[2][32];     // 1024 B: n=0..1 -> {r0_lo16, r0_hi16, r1_lo16, r1_hi16}
};
static_assert(sizeof(Q2KTiledChunk) == 1344, "Q2KTiledChunk must be 1344 B == 16 * 84 B (42 x 32B sectors)");

struct alignas(16) IQ4XSTiledChunk {
    uint2    meta[16];      // 128 B: raw 8 B header (d_f16[2] + scales_h[2] + scales_l[4])
    uint4    qs[4][32];     // 2048 B: j=0..3 -> subblocks (2*j, 2*j+1) in R4 nibble-packed order
};
static_assert(sizeof(IQ4XSTiledChunk) == 2176, "IQ4XSTiledChunk must be 2176 B == 16 * 136 B (68 x 32B sectors)");

struct alignas(16) R4TiledChunk {
    float    d_super[16];   // 64 B: exact FP32 super-scale
    uint32_t sc0[16];       // 64 B: sc[0..3] packed per row
    uint32_t sc1[16];       // 64 B: sc[4..7] packed per row
    uint4    qs[4][32];     // 2048 B: j=0..3 -> subblocks (2*j, 2*j+1)
};
static_assert(sizeof(R4TiledChunk) == 2240, "R4TiledChunk must be 2240 B == 70 x 32B sectors");


struct alignas(16) Q4KTiledChunk {
    uint4 meta[16];     //  256 B
    uint4 qs[4][32];    // 2048 B
};
static_assert(sizeof(Q4KTiledChunk) == 2304, "Q4KTiledChunk must equal 16 * 144 B (0 B overhead)");

struct alignas(16) Q6KTiledChunk {
    uint16_t d_f16[16];     //   32 B
    int8_t   sc[16][16];    //  256 B (subblock16-major: sc[s16][row])
    uint4    ql[4][32];     // 2048 B
    uint4    qh[2][32];     // 1024 B
};
static_assert(sizeof(Q6KTiledChunk) == 3360, "Q6KTiledChunk must equal 16 * 210 B (0 B overhead)");

inline size_t tiled_chunk_bytes(int kind) noexcept {
    switch (kind) {
    case kQ4K:   return sizeof(Q4KTiledChunk);
    case kQ6K:   return sizeof(Q6KTiledChunk);
    case kQ3K:   return sizeof(Q3KTiledChunk);
    case kQ2K:   return sizeof(Q2KTiledChunk);
    case kIQ4XS: return sizeof(IQ4XSTiledChunk);
    case kR4:    return sizeof(R4TiledChunk);
    case kIQ1M:   return 896u;
    case kIQ2XXS: return 1056u;
    case kIQ2XS:  return 1184u;
    case kIQ2S:   return 1312u;
    case kIQ3XXS: return 1568u;
    case kIQ3S:   return 1760u;
    default:     return 0u;
    }
}

namespace detail {

using strata::glimmer::tc16::Q81Block;
using strata::glimmer::tc16::apply_sign_nib4;
using strata::glimmer::tc16::mma_s8_m16n8k16;
using strata::glimmer::tc16::mma_s8_m16n8k32;
using strata::glimmer::tc16::tc16_dp4a;
using strata::glimmer::tc16::bias32_bytes;
using strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4;
using strata::glimmer::tc16::wide::tc16_i32_to_f32;

__device__ __forceinline__ void decode_k4_pair(
    uint32_t sc0, uint32_t sc1, uint32_t sc2, int j,
    float& s_lo, float& m_lo, float& s_hi, float& m_hi) {
    if (j < 2) {
        const uint32_t sh0 = static_cast<uint32_t>(j * 2) * 8u;
        const uint32_t sh1 = sh0 + 8u;
        s_lo = static_cast<float>((sc0 >> sh0) & 63u);
        m_lo = static_cast<float>((sc1 >> sh0) & 63u);
        s_hi = static_cast<float>((sc0 >> sh1) & 63u);
        m_hi = static_cast<float>((sc1 >> sh1) & 63u);
    } else {
        const uint32_t sh0 = static_cast<uint32_t>((j - 2) * 2) * 8u;
        const uint32_t sh1 = sh0 + 8u;
        const uint32_t b0 = (sc2 >> sh0) & 0xFFu;
        const uint32_t b1 = (sc2 >> sh1) & 0xFFu;
        s_lo = static_cast<float>((b0 & 0x0Fu) | (((sc0 >> (sh0 + 6u)) & 0x03u) << 4));
        m_lo = static_cast<float>((b0 >> 4)    | (((sc1 >> (sh0 + 6u)) & 0x03u) << 4));
        s_hi = static_cast<float>((b1 & 0x0Fu) | (((sc0 >> (sh1 + 6u)) & 0x03u) << 4));
        m_hi = static_cast<float>((b1 >> 4)    | (((sc1 >> (sh1 + 6u)) & 0x03u) << 4));
    }
}

__device__ __forceinline__ float q81_finite_clamp_t86(float v) {
    return isfinite(v) ? fminf(fmaxf(v, -65504.0f), 65504.0f) : 0.0f;
}

__device__ __forceinline__ void q81_write_warp_t86(float v, int lane, Q81Block* dst) {
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = q81_finite_clamp_t86(amax * (1.0f / 127.0f));
    const float inv = (amax > 0.0f && d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp_t86(sum)));
    }
}

// ============================================================================
// 1. Load-Time Lossless GPU Repackers (0 B extra VRAM via caller buffer swap)
// ============================================================================
__global__ void __launch_bounds__(32) k_repack_q4k_to_tiled(
    const uint8_t* __restrict__ src, Q4KTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    Q4KTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            out.meta[lane] = *reinterpret_cast<const uint4*>(
                src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 144u);
        } else {
            out.meta[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out)
        ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 144u + 16u)
        : nullptr;
    const uint8_t* p1 = (r1 < n_out)
        ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 144u + 16u)
        : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 v;
        v.x = p0 ? *reinterpret_cast<const uint32_t*>(p0 + 32 * j + tig * 4) : 0u;
        v.y = p0 ? *reinterpret_cast<const uint32_t*>(p0 + 32 * j + 16 + tig * 4) : 0u;
        v.z = p1 ? *reinterpret_cast<const uint32_t*>(p1 + 32 * j + tig * 4) : 0u;
        v.w = p1 ? *reinterpret_cast<const uint32_t*>(p1 + 32 * j + 16 + tig * 4) : 0u;
        out.qs[j][lane] = v;
    }
}

__global__ void __launch_bounds__(32) k_repack_q6k_to_tiled(
    const uint8_t* __restrict__ src, Q6KTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 210u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    Q6KTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 210u;
            uint16_t d_raw;
            memcpy(&d_raw, blk + 208, 2);
            out.d_f16[lane] = d_raw;
#pragma unroll
            for (int s16 = 0; s16 < 16; ++s16) {
                out.sc[s16][lane] = static_cast<int8_t>(blk[192 + s16]);
            }
        } else {
            out.d_f16[lane] = 0u;
#pragma unroll
            for (int s16 = 0; s16 < 16; ++s16) out.sc[s16][lane] = 0;
        }
    }
    const uint8_t* p0 = (r0 < n_out)
        ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 210u) : nullptr;
    const uint8_t* p1 = (r1 < n_out)
        ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 210u) : nullptr;
    auto rd_u32 = [](const uint8_t* p) -> uint32_t {
        uint32_t v; memcpy(&v, p, 4); return v;
    };
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint4 qhv;
        qhv.x = p0 ? rd_u32(p0 + 128 + 32 * n + tig * 4) : 0u;
        qhv.y = p0 ? rd_u32(p0 + 128 + 32 * n + 16 + tig * 4) : 0u;
        qhv.z = p1 ? rd_u32(p1 + 128 + 32 * n + tig * 4) : 0u;
        qhv.w = p1 ? rd_u32(p1 + 128 + 32 * n + 16 + tig * 4) : 0u;
        out.qh[n][lane] = qhv;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = 2 * n + p;
            uint4 qlv;
            qlv.x = p0 ? rd_u32(p0 + 64 * n + 32 * p + tig * 4) : 0u;
            qlv.y = p0 ? rd_u32(p0 + 64 * n + 32 * p + 16 + tig * 4) : 0u;
            qlv.z = p1 ? rd_u32(p1 + 64 * n + 32 * p + tig * 4) : 0u;
            qlv.w = p1 ? rd_u32(p1 + 64 * n + 32 * p + 16 + tig * 4) : 0u;
            out.ql[j][lane] = qlv;
        }
    }
}

// ============================================================================
// 2. Shared 256-col Q8_1 Activation Staging Helper (ONLY 5.1 KiB SMEM!)
// ============================================================================
template <int BN, bool WITH_XS>
__device__ __forceinline__ void stage_act_1s(
    const Q81Block* __restrict__ xq_tile, int chunk, int tid, int nthreads, int nb32, int T_cur,
    int8_t (&sxq)[BN][272], __half (&sdx)[8][BN], float (*sxs)[BN] = nullptr) {
    for (int idx = tid; idx < BN * 8; idx += nthreads) {
        const int tk = idx >> 3, b = idx & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const half2 ds = __ldg(&blk.ds);
            sdx[b][tk] = __low2half(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1);
            const uint32_t x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5);
            const uint32_t x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&sxq[tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (WITH_XS) {
                int qsum = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = tc16_dp4a(0x01010101, static_cast<int>(x7), qsum);
                sxs[b][tk] = __low2float(ds) * static_cast<float>(qsum);
            }
        } else {
            sdx[b][tk] = __float2half(0.0f);
            if constexpr (WITH_XS) sxs[b][tk] = 0.0f;
            uint4* dst4 = reinterpret_cast<uint4*>(&sxq[tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int NTILES>
__device__ __forceinline__ void q4k_tiled_chunk_mma(
    const Q4KTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    const float  (&sxs)[8][NTILES * 8],
    float (&acc)[NTILES][4],
    int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
    const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);
    uint4 q_cur = __ldg(&wc.qs[0][lane]);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 q_nxt;
        if (j < 3) q_nxt = __ldg(&wc.qs[j + 1][lane]);
        float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
        {
            const int b = 2 * j;
            const float ds0 = d0 * s0_lo, ms0 = dm0_f * mn0_lo;
            const float ds1 = d1 * s1_lo, ms1 = dm1_f * mn1_lo;
            const uint32_t a0 = q_cur.x & 0x0F0F0F0Fu, a2 = q_cur.y & 0x0F0F0F0Fu;
            const uint32_t a1 = q_cur.z & 0x0F0F0F0Fu, a3 = q_cur.w & 0x0F0F0F0Fu;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float2 xsv = *reinterpret_cast<const float2*>(&sxs[b][t0]);
                acc[nt][0] = fmaf(ds0 * dx0, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[nt][3]));
            }
        }
        {
            const int b = 2 * j + 1;
            const float ds0 = d0 * s0_hi, ms0 = dm0_f * mn0_hi;
            const float ds1 = d1 * s1_hi, ms1 = dm1_f * mn1_hi;
            const uint32_t a0 = (q_cur.x >> 4) & 0x0F0F0F0Fu, a2 = (q_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = (q_cur.z >> 4) & 0x0F0F0F0Fu, a3 = (q_cur.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float2 xsv = *reinterpret_cast<const float2*>(&sxs[b][t0]);
                acc[nt][0] = fmaf(ds0 * dx0, tc16_i32_to_f32(d[0]), fmaf(-ms0, xsv.x, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, tc16_i32_to_f32(d[1]), fmaf(-ms0, xsv.y, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, tc16_i32_to_f32(d[2]), fmaf(-ms1, xsv.x, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, tc16_i32_to_f32(d[3]), fmaf(-ms1, xsv.y, acc[nt][3]));
            }
        }
        if (j < 3) q_cur = q_nxt;
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)sxs; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

// ============================================================================
// 3. Q4_K Tiled TC16 Single-Matrix (T = 1..64+, optional Split-K on blockIdx.y, T-tile on blockIdx.z)
// ============================================================================
template <int NWARPS, int NTILES, bool SPLIT_K>
__global__ void __launch_bounds__(NWARPS * 32) k_q4k_tiled_tc(
    const Q4KTiledChunk* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NWARPS * 32;
    const int t_base = static_cast<int>(SPLIT_K ? blockIdx.z : blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = static_cast<int>(blockIdx.x) * NWARPS + warp;
    const bool tile_ok = (tile < n_tiles);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c0 = SPLIT_K ? (sk * c_per) : 0;
    const int c1 = SPLIT_K ? min(chunks, c0 + c_per) : chunks;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = SPLIT_K
        ? (y + (static_cast<size_t>(sk) * T + t_base) * n_out)
        : (y + static_cast<size_t>(t_base) * n_out);

    if (SPLIT_K && c0 >= c1) {
        if (tile_ok) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                if (r0 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = 0.0f;
                }
                if (r1 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t sxq[BN][272];
    __shared__ alignas(16) __half sdx[8][BN];
    __shared__ alignas(16) float  sxs[8][BN];

    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = weights + static_cast<size_t>(tile_ok ? tile : 0) * chunks;

    for (int chunk = c0; chunk < c1; ++chunk) {
        stage_act_1s<BN, true>(xq_tile, chunk, tid, NTHREADS, nb32, T_cur, sxq, sdx, sxs);
        __syncthreads();
        if (tile_ok) {
            q4k_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, sxs, acc, lane, g, tig);
        }
        __syncthreads();
    }

    if (!tile_ok) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = acc[nt][0];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = acc[nt][1];
        }
        if (r1 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = acc[nt][2];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 4. Q4_K Tiled Intra-CTA K-Split (NTILE_M=4, NW_K=2 -> 256t, 0 partial HBM, 0 reduce launch!)
//    Handles BOTH single-matrix (wo) AND multi-matrix fused QKVG (up to 4 outputs)!
// ============================================================================
template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_q4k_tiled_multi_intra_sk(
    const Q4KTiledChunk* __restrict__ w0, float* __restrict__ y0, int n0,
    const Q4KTiledChunk* __restrict__ w1, float* __restrict__ y1, int n1,
    const Q4KTiledChunk* __restrict__ w2, float* __restrict__ y2, int n2,
    const Q4KTiledChunk* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* __restrict__ xq, int n_in, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K;
    const int wm = warp / NW_K;

    const int t0_cnt = n0 >> 4;
    const int t1_cnt = n1 >> 4;
    const int t2_cnt = n2 >> 4;
    const int t3_cnt = n3 >> 4;
    const int gt = static_cast<int>(blockIdx.x) * NTILE_M + wm;

    const Q4KTiledChunk* w_mat = nullptr;
    int ltile = 0;
    if (gt < t0_cnt) {
        w_mat = w0; ltile = gt;
    } else if (gt < t0_cnt + t1_cnt) {
        w_mat = w1; ltile = gt - t0_cnt;
    } else if (gt < t0_cnt + t1_cnt + t2_cnt) {
        w_mat = w2; ltile = gt - t0_cnt - t1_cnt;
    } else if (gt < t0_cnt + t1_cnt + t2_cnt + t3_cnt) {
        w_mat = w3; ltile = gt - t0_cnt - t1_cnt - t2_cnt;
    }
    const bool tile_ok = (w_mat != nullptr);

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[NW_K][BN][272];
            alignas(16) __half sdx[NW_K][8][BN];
            alignas(16) float  sxs[NW_K][8][BN];
        } act;
        float red[NTILE_M][NW_K][BN][17];
    } u;

    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = tile_ok ? (w_mat + static_cast<size_t>(ltile) * chunks) : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;

    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks) {
            stage_act_1s<BN, true>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                                   u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk]);
        }
        __syncthreads();
        if (tile_ok && chunk < chunks) {
            q4k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], u.act.sxs[wk],
                                        acc, lane, g, tig);
        }
        __syncthreads();
    }

    if (tile_ok) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[wm][wk][t0][g]         = acc[nt][0];
            u.red[wm][wk][t0 + 1][g]     = acc[nt][1];
            u.red[wm][wk][t0][8 + g]     = acc[nt][2];
            u.red[wm][wk][t0 + 1][8 + g] = acc[nt][3];
        }
    }
    __syncthreads();

    const int tot = NTILE_M * T_cur * 16;
    for (int idx = tid; idx < tot; idx += NTHREADS) {
        const int lr = idx & 15;
        const int tmp = idx >> 4;
        const int tk = tmp % T_cur;
        const int tm = tmp / T_cur;
        const int gtile = static_cast<int>(blockIdx.x) * NTILE_M + tm;
        float* y_mat = nullptr;
        int n_mat = 0, lrow = 0;
        if (gtile < t0_cnt) {
            y_mat = y0; n_mat = n0; lrow = gtile * 16 + lr;
        } else if (gtile < t0_cnt + t1_cnt) {
            y_mat = y1; n_mat = n1; lrow = (gtile - t0_cnt) * 16 + lr;
        } else if (gtile < t0_cnt + t1_cnt + t2_cnt) {
            y_mat = y2; n_mat = n2; lrow = (gtile - t0_cnt - t1_cnt) * 16 + lr;
        } else if (gtile < t0_cnt + t1_cnt + t2_cnt + t3_cnt) {
            y_mat = y3; n_mat = n3; lrow = (gtile - t0_cnt - t1_cnt - t2_cnt) * 16 + lr;
        }
        if (y_mat != nullptr && lrow < n_mat) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
            y_mat[static_cast<size_t>(t_base + tk) * n_mat + lrow] = sum;
        }
    }
#else
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
    (void)xq; (void)n_in; (void)T;
#endif
}

// ============================================================================
// 5. Q4_K Tiled Fused FFN Gate + Up + SwiGLU -> Q8_1 (BM=32, 128t, 5.1 KiB SMEM, 808 GB/s!)
// ============================================================================
template <int NTILES>
__global__ void __launch_bounds__(128) k_q4k_tiled_ffn_gu_q8_1(
    const Q4KTiledChunk* __restrict__ wg, const Q4KTiledChunk* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int is_u = warp >> 1;      // 0 = gate, 1 = up
    const int half16 = warp & 1;     // 0 = rows 0..15, 1 = rows 16..31
    const int tile = static_cast<int>(blockIdx.x) * 2 + half16;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[BN][272];
            alignas(16) __half sdx[8][BN];
            alignas(16) float  sxs[8][BN];
        } act;
        float gu[2][BN][32];
    } u;

    float acc[NTILES][4] = {};
    const Q4KTiledChunk* w_tile = (is_u ? wu : wg) + static_cast<size_t>(tile) * chunks;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act_1s<BN, true>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, u.act.sxs);
        __syncthreads();
        q4k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, u.act.sxs, acc, lane, g, tig);
        __syncthreads();
    }

    const int lr0 = half16 * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        u.gu[is_u][t0][lr0]     = acc[nt][0];
        u.gu[is_u][t0 + 1][lr0] = acc[nt][1];
        u.gu[is_u][t0][lr1]     = acc[nt][2];
        u.gu[is_u][t0 + 1][lr1] = acc[nt][3];
    }
    __syncthreads();

    const int nb_out = n_out >> 5;
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float gv = u.gu[0][tk][lane];
        const float uv = u.gu[1][tk][lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        Q81Block* dst = y_q8 + static_cast<size_t>(t_base + tk) * nb_out + blockIdx.x;
        q81_write_warp_t86(v, lane, dst);
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 6. Q6_K Tiled TC16 Single-Matrix (T = 1..64+, optional Split-K on blockIdx.y, 718 GB/s!)
// ============================================================================
template <int NWARPS, int NTILES, bool SPLIT_K>
__global__ void __launch_bounds__(NWARPS * 32) k_q6k_tiled_tc(
    const Q6KTiledChunk* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NWARPS * 32;
    const int t_base = static_cast<int>(SPLIT_K ? blockIdx.z : blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = static_cast<int>(blockIdx.x) * NWARPS + warp;
    const bool tile_ok = (tile < n_tiles);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c0 = SPLIT_K ? (sk * c_per) : 0;
    const int c1 = SPLIT_K ? min(chunks, c0 + c_per) : chunks;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = SPLIT_K
        ? (y + (static_cast<size_t>(sk) * T + t_base) * n_out)
        : (y + static_cast<size_t>(t_base) * n_out);

    if (SPLIT_K && c0 >= c1) {
        if (tile_ok) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                if (r0 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = 0.0f;
                }
                if (r1 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t sxq[BN][272];
    __shared__ alignas(16) __half sdx[8][BN];

    float acc[NTILES][4] = {};
    const Q6KTiledChunk* w_tile = weights + static_cast<size_t>(tile_ok ? tile : 0) * chunks;

    for (int chunk = c0; chunk < c1; ++chunk) {
        stage_act_1s<BN, false>(xq_tile, chunk, tid, NTHREADS, nb32, T_cur, sxq, sdx, nullptr);
        __syncthreads();
        if (tile_ok) {
            const Q6KTiledChunk& wc = w_tile[chunk];
            const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
            const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint4 qhv = __ldg(&wc.qh[n][lane]);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint4 qlv = __ldg(&wc.ql[2 * n + p][lane]);
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int q_id = p + 2 * hi;
                        const int b = 4 * n + q_id;
                        const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
                        const float dw0_0 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g]));
                        const float dw1_0 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g + 8]));
                        const float dw0_1 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g]));
                        const float dw1_1 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g + 8]));
                        const uint32_t a0_0 = bias32_bytes((hi ? ((qlv.x >> 4) & 0x0F0F0F0Fu) : (qlv.x & 0x0F0F0F0Fu)) | (((qhv.x >> qh_sh) & 0x03030303u) << 4));
                        const uint32_t a1_0 = bias32_bytes((hi ? ((qlv.z >> 4) & 0x0F0F0F0Fu) : (qlv.z & 0x0F0F0F0Fu)) | (((qhv.z >> qh_sh) & 0x03030303u) << 4));
                        const uint32_t a0_1 = bias32_bytes((hi ? ((qlv.y >> 4) & 0x0F0F0F0Fu) : (qlv.y & 0x0F0F0F0Fu)) | (((qhv.y >> qh_sh) & 0x03030303u) << 4));
                        const uint32_t a1_1 = bias32_bytes((hi ? ((qlv.w >> 4) & 0x0F0F0F0Fu) : (qlv.w & 0x0F0F0F0Fu)) | (((qhv.w >> qh_sh) & 0x03030303u) << 4));
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                            int32_t d_0[4] = {0, 0, 0, 0}, d_1[4] = {0, 0, 0, 0};
                            mma_s8_m16n8k16(d_0, a0_0, a1_0, b0);
                            mma_s8_m16n8k16(d_1, a0_1, a1_1, b1);
                            const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                            const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                            acc[nt][0] = fmaf(dw0_1 * dx0, tc16_i32_to_f32(d_1[0]), fmaf(dw0_0 * dx0, tc16_i32_to_f32(d_0[0]), acc[nt][0]));
                            acc[nt][1] = fmaf(dw0_1 * dx1, tc16_i32_to_f32(d_1[1]), fmaf(dw0_0 * dx1, tc16_i32_to_f32(d_0[1]), acc[nt][1]));
                            acc[nt][2] = fmaf(dw1_1 * dx0, tc16_i32_to_f32(d_1[2]), fmaf(dw1_0 * dx0, tc16_i32_to_f32(d_0[2]), acc[nt][2]));
                            acc[nt][3] = fmaf(dw1_1 * dx1, tc16_i32_to_f32(d_1[3]), fmaf(dw1_0 * dx1, tc16_i32_to_f32(d_0[3]), acc[nt][3]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!tile_ok) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = acc[nt][0];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = acc[nt][1];
        }
        if (r1 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = acc[nt][2];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 7. T=1..3 Ultra-High-BW DP4A GEMV Directly on Q4KTiledChunk & Q6KTiledChunk (882 GB/s!)
// ============================================================================
__device__ __forceinline__ void q4k_tiled_chunk_dp4a(
    const Q4KTiledChunk& wc, const Q81Block* __restrict__ xq_chunk,
    float& acc0, float& acc1, int lane, int g, int tig) {
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
    const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);
    uint4 q_cur = __ldg(&wc.qs[0][lane]);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 q_nxt;
        if (j < 3) q_nxt = __ldg(&wc.qs[j + 1][lane]);
        float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);

        const Q81Block& bx_lo = xq_chunk[2 * j];
        const Q81Block& bx_hi = xq_chunk[2 * j + 1];
        const float dx_lo = __low2float(__ldg(&bx_lo.ds));
        const float dx_hi = __low2float(__ldg(&bx_hi.ds));
        const uint32_t xlo_0 = __ldg(reinterpret_cast<const uint32_t*>(bx_lo.qs) + tig);
        const uint32_t xlo_1 = __ldg(reinterpret_cast<const uint32_t*>(bx_lo.qs) + 4 + tig);
        const uint32_t xhi_0 = __ldg(reinterpret_cast<const uint32_t*>(bx_hi.qs) + tig);
        const uint32_t xhi_1 = __ldg(reinterpret_cast<const uint32_t*>(bx_hi.qs) + 4 + tig);
        {
            const int dp0 = tc16_dp4a(q_cur.y & 0x0F0F0F0Fu, static_cast<int>(xlo_1),
                                      tc16_dp4a(q_cur.x & 0x0F0F0F0Fu, static_cast<int>(xlo_0), 0));
            const int dp1 = tc16_dp4a(q_cur.w & 0x0F0F0F0Fu, static_cast<int>(xlo_1),
                                      tc16_dp4a(q_cur.z & 0x0F0F0F0Fu, static_cast<int>(xlo_0), 0));
            const int qsp = tc16_dp4a(0x01010101, static_cast<int>(xlo_1),
                                      tc16_dp4a(0x01010101, static_cast<int>(xlo_0), 0));
            acc0 = fmaf(d0 * s0_lo * dx_lo, static_cast<float>(dp0), fmaf(-dm0_f * mn0_lo * dx_lo, static_cast<float>(qsp), acc0));
            acc1 = fmaf(d1 * s1_lo * dx_lo, static_cast<float>(dp1), fmaf(-dm1_f * mn1_lo * dx_lo, static_cast<float>(qsp), acc1));
        }
        {
            const int dp0 = tc16_dp4a((q_cur.y >> 4) & 0x0F0F0F0Fu, static_cast<int>(xhi_1),
                                      tc16_dp4a((q_cur.x >> 4) & 0x0F0F0F0Fu, static_cast<int>(xhi_0), 0));
            const int dp1 = tc16_dp4a((q_cur.w >> 4) & 0x0F0F0F0Fu, static_cast<int>(xhi_1),
                                      tc16_dp4a((q_cur.z >> 4) & 0x0F0F0F0Fu, static_cast<int>(xhi_0), 0));
            const int qsp = tc16_dp4a(0x01010101, static_cast<int>(xhi_1),
                                      tc16_dp4a(0x01010101, static_cast<int>(xhi_0), 0));
            acc0 = fmaf(d0 * s0_hi * dx_hi, static_cast<float>(dp0), fmaf(-dm0_f * mn0_hi * dx_hi, static_cast<float>(qsp), acc0));
            acc1 = fmaf(d1 * s1_hi * dx_hi, static_cast<float>(dp1), fmaf(-dm1_f * mn1_hi * dx_hi, static_cast<float>(qsp), acc1));
        }
        if (j < 3) q_cur = q_nxt;
    }
}

template <int NW_K>
__global__ void __launch_bounds__(NW_K * 32) k_q4k_tiled_gemv_t1(
    const Q4KTiledChunk* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int chunks = n_in >> 8;
    const Q4KTiledChunk* w_tile = weights + static_cast<size_t>(tile) * chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = warp; chunk < chunks; chunk += NW_K) {
        q4k_tiled_chunk_dp4a(w_tile[chunk], xq + chunk * 8, acc0, acc1, lane, g, tig);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

    if constexpr (NW_K == 1) {
        if (tig == 0) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
            if (r0 < n_out) y[r0] = acc0;
            if (r1 < n_out) y[r1] = acc1;
        }
    } else {
        __shared__ float sred[NW_K][16];
        if (tig == 0) {
            sred[warp][g] = acc0;
            sred[warp][g + 8] = acc1;
        }
        __syncthreads();
        if (tid < 16) {
            const int r = tile * 16 + tid;
            if (r < n_out) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < NW_K; ++w) s += sred[w][tid];
                y[r] = s;
            }
        }
    }
}

template <int NW_K>
__global__ void __launch_bounds__(NW_K * 32) k_q4k_tiled_multi_gemv_t1(
    const Q4KTiledChunk* __restrict__ w0, float* __restrict__ y0, int n0,
    const Q4KTiledChunk* __restrict__ w1, float* __restrict__ y1, int n1,
    const Q4KTiledChunk* __restrict__ w2, float* __restrict__ y2, int n2,
    const Q4KTiledChunk* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* __restrict__ xq, int n_in) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int gt = static_cast<int>(blockIdx.x);
    const int t0 = n0 >> 4, t1 = n1 >> 4, t2 = n2 >> 4, t3 = n3 >> 4;
    const Q4KTiledChunk* w_mat = nullptr;
    float* y_mat = nullptr;
    int ltile = 0, n_mat = 0;
    if (gt < t0) { w_mat = w0; y_mat = y0; ltile = gt; n_mat = n0; }
    else if (gt < t0 + t1) { w_mat = w1; y_mat = y1; ltile = gt - t0; n_mat = n1; }
    else if (gt < t0 + t1 + t2) { w_mat = w2; y_mat = y2; ltile = gt - t0 - t1; n_mat = n2; }
    else if (gt < t0 + t1 + t2 + t3) { w_mat = w3; y_mat = y3; ltile = gt - t0 - t1 - t2; n_mat = n3; }
    if (!w_mat) return;

    const int chunks = n_in >> 8;
    const Q4KTiledChunk* w_tile = w_mat + static_cast<size_t>(ltile) * chunks;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = warp; chunk < chunks; chunk += NW_K) {
        q4k_tiled_chunk_dp4a(w_tile[chunk], xq + chunk * 8, acc0, acc1, lane, g, tig);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

    __shared__ float sred[NW_K][16];
    if (tig == 0) { sred[warp][g] = acc0; sred[warp][g + 8] = acc1; }
    __syncthreads();
    if (tid < 16) {
        const int r = ltile * 16 + tid;
        if (r < n_mat) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_K; ++w) s += sred[w][tid];
            y_mat[r] = s;
        }
    }
}

// Fused T=1 FFN Gate + Up + SwiGLU -> Q8_1 (or F32) directly on Q4KTiledChunk!
// 1 CTA = 32 output rows (1 Q81Block), 8 warps (256t):
//   warps 0,1 = Gate tile 0 (NW_K=2), warps 2,3 = Gate tile 1 (NW_K=2)
//   warps 4,5 = Up   tile 0 (NW_K=2), warps 6,7 = Up   tile 1 (NW_K=2)
template <bool WRITE_Q8>
__global__ void __launch_bounds__(256) k_q4k_tiled_ffn_gu_gemv_t1(
    const Q4KTiledChunk* __restrict__ wg, const Q4KTiledChunk* __restrict__ wu,
    const Q81Block* __restrict__ xq, float* __restrict__ y_f32, Q81Block* __restrict__ y_q8,
    int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int is_u = warp >> 2;         // 0=gate, 1=up
    const int half16 = (warp >> 1) & 1; // 0=rows 0..15, 1=rows 16..31
    const int wk = warp & 1;            // 0..1 K-split
    const int tile = static_cast<int>(blockIdx.x) * 2 + half16;
    const int chunks = n_in >> 8;
    const Q4KTiledChunk* w_tile = (is_u ? wu : wg) + static_cast<size_t>(tile) * chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = wk; chunk < chunks; chunk += 2) {
        q4k_tiled_chunk_dp4a(w_tile[chunk], xq + chunk * 8, acc0, acc1, lane, g, tig);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

    __shared__ float sgu[2][2][32]; // [is_u][wk][32]
    if (tig == 0) {
        sgu[is_u][wk][half16 * 16 + g]     = acc0;
        sgu[is_u][wk][half16 * 16 + g + 8] = acc1;
    }
    __syncthreads();

    if (tid < 32) {
        const float gv = sgu[0][0][tid] + sgu[0][1][tid];
        const float uv = sgu[1][0][tid] + sgu[1][1][tid];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        if constexpr (WRITE_Q8) {
            q81_write_warp_t86(v, tid, y_q8 + blockIdx.x);
        } else {
            const int r = static_cast<int>(blockIdx.x) * 32 + tid;
            if (r < n_out) y_f32[r] = v;
        }
    }
}

template <int NW_K>
__global__ void __launch_bounds__(NW_K * 32) k_q6k_tiled_gemv_t1(
    const Q6KTiledChunk* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int chunks = n_in >> 8;
    const Q6KTiledChunk* w_tile = weights + static_cast<size_t>(tile) * chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = warp; chunk < chunks; chunk += NW_K) {
        const Q6KTiledChunk& wc = w_tile[chunk];
        const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qhv = __ldg(&wc.qh[n][lane]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 qlv = __ldg(&wc.ql[2 * n + p][lane]);
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int q_id = p + 2 * hi;
                    const int b = 4 * n + q_id;
                    const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const float dw0_0 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g])) * dx;
                    const float dw1_0 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g + 8])) * dx;
                    const float dw0_1 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g])) * dx;
                    const float dw1_1 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g + 8])) * dx;
                    const uint32_t a0_0 = bias32_bytes((hi ? ((qlv.x >> 4) & 0x0F0F0F0Fu) : (qlv.x & 0x0F0F0F0Fu)) | (((qhv.x >> qh_sh) & 0x03030303u) << 4));
                    const uint32_t a1_0 = bias32_bytes((hi ? ((qlv.z >> 4) & 0x0F0F0F0Fu) : (qlv.z & 0x0F0F0F0Fu)) | (((qhv.z >> qh_sh) & 0x03030303u) << 4));
                    const uint32_t a0_1 = bias32_bytes((hi ? ((qlv.y >> 4) & 0x0F0F0F0Fu) : (qlv.y & 0x0F0F0F0Fu)) | (((qhv.y >> qh_sh) & 0x03030303u) << 4));
                    const uint32_t a1_1 = bias32_bytes((hi ? ((qlv.w >> 4) & 0x0F0F0F0Fu) : (qlv.w & 0x0F0F0F0Fu)) | (((qhv.w >> qh_sh) & 0x03030303u) << 4));
                    acc0 = fmaf(dw0_1, static_cast<float>(tc16_dp4a(a0_1, x1, 0)),
                                fmaf(dw0_0, static_cast<float>(tc16_dp4a(a0_0, x0, 0)), acc0));
                    acc1 = fmaf(dw1_1, static_cast<float>(tc16_dp4a(a1_1, x1, 0)),
                                fmaf(dw1_0, static_cast<float>(tc16_dp4a(a1_0, x0, 0)), acc1));
                }
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

    if constexpr (NW_K == 1) {
        if (tig == 0) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
            if (r0 < n_out) y[r0] = acc0;
            if (r1 < n_out) y[r1] = acc1;
        }
    } else {
        __shared__ float sred[NW_K][16];
        if (tig == 0) { sred[warp][g] = acc0; sred[warp][g + 8] = acc1; }
        __syncthreads();
        if (tid < 16) {
            const int r = tile * 16 + tid;
            if (r < n_out) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < NW_K; ++w) s += sred[w][tid];
                y[r] = s;
            }
        }
    }
}

// ============================================================================
// 8. Coalesced Prefill Dequantizers (FP16 / BF16 / INT8 row-scale) on Tiled Weights
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same_v<DstT, __half>) return __float2half(v);
    else return __float2bfloat16(v);
}

// Helper: pack 4 floats into 2x half2 / bfloat162 stored as uint2 (8B) into SMEM
template <typename DstT>
__device__ __forceinline__ void store_f32x4_smem(DstT* dst, float v0, float v1, float v2, float v3) {
    if constexpr (std::is_same_v<DstT, __half>) {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst) = u;
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst) = u;
    }
}

// 1 warp (32 threads) dequantizes 1 Q4KTiledChunk (16 rows x 256 cols):
// Fully coalesced uint4 loads + 2 KiB/warp SMEM staging -> 100% coalesced STG.E.128 (128B full cache-line writes)!
template <typename DstT>
__global__ void __launch_bounds__(128) k_dequant_q4k_tiled(
    const Q4KTiledChunk* __restrict__ src, DstT* __restrict__ dst,
    int row0, int tile_n, int K) {
    const int chunks = K >> 8;
    const int total_tiles = (tile_n + 15) >> 4;
    const int w_id = static_cast<int>(threadIdx.x) >> 5;
    const int warp = (static_cast<int>(blockIdx.x) * 4) + w_id;
    const int total_work = total_tiles * chunks;
    if (warp >= total_work) return;
    const int t_rel = warp / chunks;
    const int chunk = warp - t_rel * chunks;
    const int abs_tile = (row0 >> 4) + t_rel;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, tig = lane & 3;

    __shared__ alignas(16) DstT s_out[4][16][64];

    const Q4KTiledChunk& wc = src[static_cast<size_t>(abs_tile) * chunks + chunk];
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
    const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);

    const int u4_col = lane & 7;
    const int r_lane = lane >> 3;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 q = __ldg(&wc.qs[j][lane]);
        float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
        const float ds0_lo = d0 * s0_lo, ms0_lo = dm0_f * mn0_lo;
        const float ds0_hi = d0 * s0_hi, ms0_hi = dm0_f * mn0_hi;
        const float ds1_lo = d1 * s1_lo, ms1_lo = dm1_f * mn1_lo;
        const float ds1_hi = d1 * s1_hi, ms1_hi = dm1_f * mn1_hi;
        const int c = tig * 4;

        auto emit_row = [&](int r, uint32_t qx, uint32_t qy, float dlo, float mlo, float dhi, float mhi) {
            DstT* sr = s_out[w_id][r];
            store_f32x4_smem(sr + c,
                fmaf(dlo, static_cast<float>((qx >>  0) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qx >>  8) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qx >> 16) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qx >> 24) & 15u), -mlo));
            store_f32x4_smem(sr + c + 16,
                fmaf(dlo, static_cast<float>((qy >>  0) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qy >>  8) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qy >> 16) & 15u), -mlo),
                fmaf(dlo, static_cast<float>((qy >> 24) & 15u), -mlo));
            store_f32x4_smem(sr + c + 32,
                fmaf(dhi, static_cast<float>((qx >>  4) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qx >> 12) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qx >> 20) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qx >> 28) & 15u), -mhi));
            store_f32x4_smem(sr + c + 48,
                fmaf(dhi, static_cast<float>((qy >>  4) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qy >> 12) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qy >> 20) & 15u), -mhi),
                fmaf(dhi, static_cast<float>((qy >> 28) & 15u), -mhi));
        };
        emit_row(g,     q.x, q.y, ds0_lo, ms0_lo, ds0_hi, ms0_hi);
        emit_row(g + 8, q.z, q.w, ds1_lo, ms1_lo, ds1_hi, ms1_hi);
        __syncwarp();

        const size_t col_off = static_cast<size_t>(chunk) * 256u + static_cast<size_t>(j) * 64u;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const int r = rr + r_lane;
            const int gr = t_rel * 16 + r;
            if (gr < tile_n) {
                reinterpret_cast<uint4*>(dst + static_cast<size_t>(gr) * K + col_off)[u4_col] =
                    reinterpret_cast<const uint4*>(s_out[w_id][r])[u4_col];
            }
        }
        __syncwarp();
    }
}

// Direct INT8 row-scale dequantizer for opt-in GLIMMER_SM86_INT8_PREFILL=1 on Q4KTiledChunk!
// 1 CTA (256 threads = 8 warps) processes 16 rows (1 tile) across all K chunks,
// flushing 16 x 64 int8 via 1 KiB/warp SMEM staging -> 100% coalesced STG.E.128 (64B full double-sector writes)!
__global__ void __launch_bounds__(256) k_dequant_q4k_tiled_i8_rowscale(
    const Q4KTiledChunk* __restrict__ src, int8_t* __restrict__ dst_i8,
    float* __restrict__ w_scale, int row0, int tile_n, int K) {
    const int t_rel = static_cast<int>(blockIdx.x);
    const int abs_tile = (row0 >> 4) + t_rel;
    const int chunks = K >> 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

    const Q4KTiledChunk* w_tile = src + static_cast<size_t>(abs_tile) * chunks;
    float amax0 = 0.0f, amax1 = 0.0f;

    for (int chunk = warp; chunk < chunks; chunk += 8) {
        const Q4KTiledChunk& wc = w_tile[chunk];
        const uint4 m0v = __ldg(&wc.meta[g]);
        const uint4 m1v = __ldg(&wc.meta[g + 8]);
        const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
        const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
        const float d0 = __low2float(dm0), dm0_f = __high2float(dm0);
        const float d1 = __low2float(dm1), dm1_f = __high2float(dm1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 q = __ldg(&wc.qs[j][lane]);
            float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
            decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
            decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
            const float ds0_lo = d0 * s0_lo, ms0_lo = dm0_f * mn0_lo;
            const float ds0_hi = d0 * s0_hi, ms0_hi = dm0_f * mn0_hi;
            const float ds1_lo = d1 * s1_lo, ms1_lo = dm1_f * mn1_lo;
            const float ds1_hi = d1 * s1_hi, ms1_hi = dm1_f * mn1_hi;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t b00 = (q.x >> (8 * k)) & 0xFFu, b01 = (q.y >> (8 * k)) & 0xFFu;
                const uint32_t b10 = (q.z >> (8 * k)) & 0xFFu, b11 = (q.w >> (8 * k)) & 0xFFu;
                amax0 = fmaxf(amax0, fmaxf(fabsf(fmaf(ds0_lo, static_cast<float>(b00 & 15u), -ms0_lo)),
                                           fabsf(fmaf(ds0_hi, static_cast<float>(b00 >> 4),  -ms0_hi))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(fmaf(ds0_lo, static_cast<float>(b01 & 15u), -ms0_lo)),
                                           fabsf(fmaf(ds0_hi, static_cast<float>(b01 >> 4),  -ms0_hi))));
                amax1 = fmaxf(amax1, fmaxf(fabsf(fmaf(ds1_lo, static_cast<float>(b10 & 15u), -ms1_lo)),
                                           fabsf(fmaf(ds1_hi, static_cast<float>(b10 >> 4),  -ms1_hi))));
                amax1 = fmaxf(amax1, fmaxf(fabsf(fmaf(ds1_lo, static_cast<float>(b11 & 15u), -ms1_lo)),
                                           fabsf(fmaf(ds1_hi, static_cast<float>(b11 >> 4),  -ms1_hi))));
            }
        }
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
    __shared__ float sm[8][16];
    __shared__ float s_inv[16];
    __shared__ alignas(16) int8_t s_i8[8][16][64];
    if (tig == 0) { sm[warp][g] = amax0; sm[warp][g + 8] = amax1; }
    __syncthreads();
    if (tid < 16) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][tid]);
        const int r = t_rel * 16 + tid;
        if (r < tile_n) w_scale[r] = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        s_inv[tid] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv0 = s_inv[g], inv1 = s_inv[g + 8];
    const int u4_col = lane & 3;
    const int r_lane = lane >> 2; // 8 rows per step x 4 uint4s = 32 lanes!

    auto pack_q4_u32 = [](uint32_t qv, int sh, float ds, float ms) -> uint32_t {
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(ds, static_cast<float>((qv >> (sh +  0)) & 15u), -ms))))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(ds, static_cast<float>((qv >> (sh +  8)) & 15u), -ms))))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(ds, static_cast<float>((qv >> (sh + 16)) & 15u), -ms))))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(ds, static_cast<float>((qv >> (sh + 24)) & 15u), -ms))))));
        return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    };

    for (int chunk = warp; chunk < chunks; chunk += 8) {
        const Q4KTiledChunk& wc = w_tile[chunk];
        const uint4 m0v = __ldg(&wc.meta[g]);
        const uint4 m1v = __ldg(&wc.meta[g + 8]);
        const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
        const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
        const float d0 = __low2float(dm0) * inv0, dm0_f = __high2float(dm0) * inv0;
        const float d1 = __low2float(dm1) * inv1, dm1_f = __high2float(dm1) * inv1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 q = __ldg(&wc.qs[j][lane]);
            float s0_lo, mn0_lo, s0_hi, mn0_hi, s1_lo, mn1_lo, s1_hi, mn1_hi;
            decode_k4_pair(m0v.y, m0v.z, m0v.w, j, s0_lo, mn0_lo, s0_hi, mn0_hi);
            decode_k4_pair(m1v.y, m1v.z, m1v.w, j, s1_lo, mn1_lo, s1_hi, mn1_hi);
            const float ds0_lo = d0 * s0_lo, ms0_lo = dm0_f * mn0_lo;
            const float ds0_hi = d0 * s0_hi, ms0_hi = dm0_f * mn0_hi;
            const float ds1_lo = d1 * s1_lo, ms1_lo = dm1_f * mn1_lo;
            const float ds1_hi = d1 * s1_hi, ms1_hi = dm1_f * mn1_hi;

            uint32_t* sr0 = reinterpret_cast<uint32_t*>(s_i8[warp][g]);
            uint32_t* sr1 = reinterpret_cast<uint32_t*>(s_i8[warp][g + 8]);
            sr0[tig]      = pack_q4_u32(q.x, 0, ds0_lo, ms0_lo);
            sr0[tig + 4]  = pack_q4_u32(q.y, 0, ds0_lo, ms0_lo);
            sr0[tig + 8]  = pack_q4_u32(q.x, 4, ds0_hi, ms0_hi);
            sr0[tig + 12] = pack_q4_u32(q.y, 4, ds0_hi, ms0_hi);
            sr1[tig]      = pack_q4_u32(q.z, 0, ds1_lo, ms1_lo);
            sr1[tig + 4]  = pack_q4_u32(q.w, 0, ds1_lo, ms1_lo);
            sr1[tig + 8]  = pack_q4_u32(q.z, 4, ds1_hi, ms1_hi);
            sr1[tig + 12] = pack_q4_u32(q.w, 4, ds1_hi, ms1_hi);
            __syncwarp();

            const size_t col_off = static_cast<size_t>(chunk) * 256u + static_cast<size_t>(j) * 64u;
#pragma unroll
            for (int rr = 0; rr < 16; rr += 8) {
                const int r = rr + r_lane;
                const int gr = t_rel * 16 + r;
                if (gr < tile_n) {
                    reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(gr) * K + col_off)[u4_col] =
                        reinterpret_cast<const uint4*>(s_i8[warp][r])[u4_col];
                }
            }
            __syncwarp();
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128) k_dequant_q6k_tiled(
    const Q6KTiledChunk* __restrict__ src, DstT* __restrict__ dst,
    int row0, int tile_n, int K) {
    const int chunks = K >> 8;
    const int total_tiles = (tile_n + 15) >> 4;
    const int w_id = static_cast<int>(threadIdx.x) >> 5;
    const int warp = (static_cast<int>(blockIdx.x) * 4) + w_id;
    const int total_work = total_tiles * chunks;
    if (warp >= total_work) return;
    const int t_rel = warp / chunks;
    const int chunk = warp - t_rel * chunks;
    const int abs_tile = (row0 >> 4) + t_rel;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, tig = lane & 3;

    __shared__ alignas(16) DstT s_out[4][16][64];

    const Q6KTiledChunk& wc = src[static_cast<size_t>(abs_tile) * chunks + chunk];
    const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const int u4_col = lane & 7;
    const int r_lane = lane >> 3;

    auto emit_u6x4 = [&](DstT* sr, int col, uint32_t u, float dw) {
        store_f32x4_smem(sr + col,
            dw * static_cast<float>(static_cast<int>((u >>  0) & 0x3Fu) - 32),
            dw * static_cast<float>(static_cast<int>((u >>  8) & 0x3Fu) - 32),
            dw * static_cast<float>(static_cast<int>((u >> 16) & 0x3Fu) - 32),
            dw * static_cast<float>(static_cast<int>((u >> 24) & 0x3Fu) - 32));
    };

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qhv = __ldg(&wc.qh[n][lane]);
        const uint4 ql0 = __ldg(&wc.ql[2 * n + 0][lane]);
        const uint4 ql1 = __ldg(&wc.ql[2 * n + 1][lane]);
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 qlv = (p == 0) ? ql0 : ql1;
                const int q_id = p + 2 * hi;
                const int b = 4 * n + q_id;
                const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
                const float dw0_0 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g]));
                const float dw1_0 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g + 8]));
                const float dw0_1 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g]));
                const float dw1_1 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g + 8]));
                const uint32_t u0_0 = (hi ? ((qlv.x >> 4) & 0x0F0F0F0Fu) : (qlv.x & 0x0F0F0F0Fu)) | (((qhv.x >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u0_1 = (hi ? ((qlv.y >> 4) & 0x0F0F0F0Fu) : (qlv.y & 0x0F0F0F0Fu)) | (((qhv.y >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u1_0 = (hi ? ((qlv.z >> 4) & 0x0F0F0F0Fu) : (qlv.z & 0x0F0F0F0Fu)) | (((qhv.z >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u1_1 = (hi ? ((qlv.w >> 4) & 0x0F0F0F0Fu) : (qlv.w & 0x0F0F0F0Fu)) | (((qhv.w >> qh_sh) & 0x03030303u) << 4);
                const int c = p * 32 + tig * 4;
                emit_u6x4(s_out[w_id][g],     c,      u0_0, dw0_0);
                emit_u6x4(s_out[w_id][g],     c + 16, u0_1, dw0_1);
                emit_u6x4(s_out[w_id][g + 8], c,      u1_0, dw1_0);
                emit_u6x4(s_out[w_id][g + 8], c + 16, u1_1, dw1_1);
            }
            __syncwarp();
            const size_t col_off = static_cast<size_t>(chunk) * 256u + static_cast<size_t>(n * 128 + hi * 64);
#pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                const int r = rr + r_lane;
                const int gr = t_rel * 16 + r;
                if (gr < tile_n) {
                    reinterpret_cast<uint4*>(dst + static_cast<size_t>(gr) * K + col_off)[u4_col] =
                        reinterpret_cast<const uint4*>(s_out[w_id][r])[u4_col];
                }
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// 9. Stage 2 Load-Time Repackers: Q3_K, Q2_K, IQ4_XS (0 B extra VRAM) & R4 -> R4Tiled
// ============================================================================
__device__ __forceinline__ uint32_t rd_u32_unaligned(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__global__ void __launch_bounds__(32) k_repack_q3k_to_tiled(
    const uint8_t* __restrict__ src, Q3KTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 110u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    Q3KTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 110u;
            uint16_t d_raw;
            memcpy(&d_raw, blk + 108, 2);
            out.d_f16[lane] = d_raw;
            out.sc0[lane] = rd_u32_unaligned(blk + 96);
            out.sc1[lane] = rd_u32_unaligned(blk + 100);
            out.sc2[lane] = rd_u32_unaligned(blk + 104);
        } else {
            out.d_f16[lane] = 0u;
            out.sc0[lane] = 0u; out.sc1[lane] = 0u; out.sc2[lane] = 0u;
        }
    }
    const uint8_t* p0 = (r0 < n_out)
        ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 110u) : nullptr;
    const uint8_t* p1 = (r1 < n_out)
        ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 110u) : nullptr;
    uint4 hm;
    hm.x = p0 ? rd_u32_unaligned(p0 + tig * 4) : 0u;
    hm.y = p0 ? rd_u32_unaligned(p0 + 16 + tig * 4) : 0u;
    hm.z = p1 ? rd_u32_unaligned(p1 + tig * 4) : 0u;
    hm.w = p1 ? rd_u32_unaligned(p1 + 16 + tig * 4) : 0u;
    out.hmask[lane] = hm;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint4 qv;
        qv.x = p0 ? rd_u32_unaligned(p0 + 32 + 32 * n + tig * 4) : 0u;
        qv.y = p0 ? rd_u32_unaligned(p0 + 32 + 32 * n + 16 + tig * 4) : 0u;
        qv.z = p1 ? rd_u32_unaligned(p1 + 32 + 32 * n + tig * 4) : 0u;
        qv.w = p1 ? rd_u32_unaligned(p1 + 32 + 32 * n + 16 + tig * 4) : 0u;
        out.qs[n][lane] = qv;
    }
}

__global__ void __launch_bounds__(32) k_repack_q2k_to_tiled(
    const uint8_t* __restrict__ src, Q2KTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 84u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    Q2KTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 84u;
            out.dm[lane] = rd_u32_unaligned(blk + 80);
            uint4 sv;
            sv.x = rd_u32_unaligned(blk + 0);
            sv.y = rd_u32_unaligned(blk + 4);
            sv.z = rd_u32_unaligned(blk + 8);
            sv.w = rd_u32_unaligned(blk + 12);
            out.sc[lane] = sv;
        } else {
            out.dm[lane] = 0u;
            out.sc[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out)
        ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 84u) : nullptr;
    const uint8_t* p1 = (r1 < n_out)
        ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 84u) : nullptr;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint4 qv;
        qv.x = p0 ? rd_u32_unaligned(p0 + 16 + 32 * n + tig * 4) : 0u;
        qv.y = p0 ? rd_u32_unaligned(p0 + 16 + 32 * n + 16 + tig * 4) : 0u;
        qv.z = p1 ? rd_u32_unaligned(p1 + 16 + 32 * n + tig * 4) : 0u;
        qv.w = p1 ? rd_u32_unaligned(p1 + 16 + 32 * n + 16 + tig * 4) : 0u;
        out.qs[n][lane] = qv;
    }
}

__device__ __forceinline__ uint32_t pack_iq4xs_u32_nib(uint32_t raw) {
    const uint32_t lo = ((raw      ) & 0xFu)       | (((raw >>  8) & 0xFu) << 4) |
                        (((raw >> 16) & 0xFu) << 8) | (((raw >> 24) & 0xFu) << 12);
    const uint32_t hi = ((raw >>  4) & 0xFu)       | (((raw >> 12) & 0xFu) << 4) |
                        (((raw >> 20) & 0xFu) << 8) | (((raw >> 28) & 0xFu) << 12);
    return lo | (hi << 16);
}

__global__ void __launch_bounds__(32) k_repack_iq4xs_to_tiled(
    const uint8_t* __restrict__ src, IQ4XSTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 136u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ4XSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 136u;
            out.meta[lane] = make_uint2(rd_u32_unaligned(blk + 0), rd_u32_unaligned(blk + 4));
        } else {
            out.meta[lane] = make_uint2(0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out)
        ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 136u + 8u) : nullptr;
    const uint8_t* p1 = (r1 < n_out)
        ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 136u + 8u) : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 v;
        v.x = p0 ? pack_iq4xs_u32_nib(rd_u32_unaligned(p0 + (2 * j + 0) * 16 + tig * 4)) : 0u;
        v.y = p0 ? pack_iq4xs_u32_nib(rd_u32_unaligned(p0 + (2 * j + 1) * 16 + tig * 4)) : 0u;
        v.z = p1 ? pack_iq4xs_u32_nib(rd_u32_unaligned(p1 + (2 * j + 0) * 16 + tig * 4)) : 0u;
        v.w = p1 ? pack_iq4xs_u32_nib(rd_u32_unaligned(p1 + (2 * j + 1) * 16 + tig * 4)) : 0u;
        out.qs[j][lane] = v;
    }
}

__global__ void __launch_bounds__(32) k_repack_r4_to_r4tiled(
    const r4::RepackR4Block* __restrict__ src, R4TiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    R4TiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const r4::RepackR4Block& b = src[static_cast<size_t>(r) * chunks + chunk];
            out.d_super[lane] = b.d_super;
            uint32_t s0, s1;
            memcpy(&s0, b.sc + 0, 4);
            memcpy(&s1, b.sc + 4, 4);
            out.sc0[lane] = s0;
            out.sc1[lane] = s1;
        } else {
            out.d_super[lane] = 0.0f;
            out.sc0[lane] = 0u; out.sc1[lane] = 0u;
        }
    }
    const uint32_t* p0 = (r0 < n_out)
        ? reinterpret_cast<const uint32_t*>(src[static_cast<size_t>(r0) * chunks + chunk].qs) : nullptr;
    const uint32_t* p1 = (r1 < n_out)
        ? reinterpret_cast<const uint32_t*>(src[static_cast<size_t>(r1) * chunks + chunk].qs) : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 v;
        v.x = p0 ? p0[(2 * j + 0) * 4 + tig] : 0u;
        v.y = p0 ? p0[(2 * j + 1) * 4 + tig] : 0u;
        v.z = p1 ? p1[(2 * j + 0) * 4 + tig] : 0u;
        v.w = p1 ? p1[(2 * j + 1) * 4 + tig] : 0u;
        out.qs[j][lane] = v;
    }
}

// ============================================================================
// 10. Stage 2 Core MMA Chunk Helpers: R4Tiled, IQ4XSTiled, Q3KTiled, Q2KTiled
// ============================================================================
__device__ __forceinline__ uint32_t decode_iq4nl_nib4_t86(uint32_t nib4) {
    const uint32_t idx = nib4 & 0x7777u;
    const uint32_t lo  = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, idx);
    const uint32_t hiv = __byte_perm(0x26190D01u, 0x71594535u, idx);
    const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
    return (lo & ~msk) | (hiv & msk);
}

__device__ __forceinline__ int32_t q3k_get_sc_t86(uint32_t sc0, uint32_t sc1, uint32_t sc2, int t) {
    const uint32_t lo_w  = (t & 4) ? sc1 : sc0;
    const uint32_t sb_lo = (lo_w >> (8 * (t & 3))) & 0xFFu;
    const uint32_t sb_hi = (sc2  >> (8 * (t & 3))) & 0xFFu;
    const uint32_t lo4   = (t < 8) ? (sb_lo & 15u) : (sb_lo >> 4);
    const uint32_t hi2   = (sb_hi >> (2 * (t >> 2))) & 3u;
    return static_cast<int32_t>((lo4 | (hi2 << 4)) - 32u);
}

template <int MODE, int NTILES>
__device__ __forceinline__ void r4_tiled_chunk_mma(
    const R4TiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0 = __ldg(&wc.d_super[g]);
    const float d1 = __ldg(&wc.d_super[g + 8]);
    const uint32_t sc0_0 = __ldg(&wc.sc0[g]),     sc0_1 = __ldg(&wc.sc1[g]);
    const uint32_t sc1_0 = __ldg(&wc.sc0[g + 8]), sc1_1 = __ldg(&wc.sc1[g + 8]);
    uint4 q_cur = __ldg(&wc.qs[0][lane]);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 q_nxt;
        if (j < 3) q_nxt = __ldg(&wc.qs[j + 1][lane]);
        const uint32_t s0_w = (j < 2) ? sc0_0 : sc0_1;
        const uint32_t s1_w = (j < 2) ? sc1_0 : sc1_1;
        const uint32_t sh = static_cast<uint32_t>((j & 1) * 16);
        const uint32_t sb0_lo = (s0_w >> sh) & 0xFFu;
        const uint32_t sb0_hi = (s0_w >> (sh + 8u)) & 0xFFu;
        const uint32_t sb1_lo = (s1_w >> sh) & 0xFFu;
        const uint32_t sb1_hi = (s1_w >> (sh + 8u)) & 0xFFu;

        if constexpr (MODE <= r4::R4_IQ1_32) {
            auto do_b32 = [&](int b, uint32_t raw0, uint32_t raw1, uint32_t sb0, uint32_t sb1) {
                const float dw0 = d0 * static_cast<float>(sb0);
                const float dw1 = d1 * static_cast<float>(sb1);
                const uint32_t a0 = r4::detail::decode_r4_nib4<MODE>(raw0 & 0xFFFFu);
                const uint32_t a2 = r4::detail::decode_r4_nib4<MODE>(raw0 >> 16);
                const uint32_t a1 = r4::detail::decode_r4_nib4<MODE>(raw1 & 0xFFFFu);
                const uint32_t a3 = r4::detail::decode_r4_nib4<MODE>(raw1 >> 16);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                    int32_t dm[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(dm, a0, a1, a2, a3, b0, b1);
                    const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                    const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                    acc[nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(dm[0]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(dm[1]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(dm[2]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(dm[3]), acc[nt][3]);
                }
            };
            do_b32(2 * j,     q_cur.x, q_cur.z, sb0_lo, sb1_lo);
            do_b32(2 * j + 1, q_cur.y, q_cur.w, sb0_hi, sb1_hi);
        } else {
            auto do_b16 = [&](int b, uint32_t raw0, uint32_t raw1, uint32_t sb0, uint32_t sb1) {
                const int32_t s0_0 = static_cast<int32_t>(2u * (sb0 & 0xFu) + 1u);
                const int32_t s0_1 = static_cast<int32_t>(2u * (sb0 >> 4) + 1u);
                const int32_t s1_0 = static_cast<int32_t>(2u * (sb1 & 0xFu) + 1u);
                const int32_t s1_1 = static_cast<int32_t>(2u * (sb1 >> 4) + 1u);
                const uint32_t a0_0 = r4::detail::decode_r4_nib4<MODE>(raw0 & 0xFFFFu);
                const uint32_t a0_1 = r4::detail::decode_r4_nib4<MODE>(raw0 >> 16);
                const uint32_t a1_0 = r4::detail::decode_r4_nib4<MODE>(raw1 & 0xFFFFu);
                const uint32_t a1_1 = r4::detail::decode_r4_nib4<MODE>(raw1 >> 16);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                    int32_t dm0[4] = {0, 0, 0, 0}, dm1[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(dm0, a0_0, a1_0, b0);
                    mma_s8_m16n8k16(dm1, a0_1, a1_1, b1);
                    const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                    const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                    acc[nt][0] = fmaf(d0 * dx0, tc16_i32_to_f32(s0_0 * dm0[0] + s0_1 * dm1[0]), acc[nt][0]);
                    acc[nt][1] = fmaf(d0 * dx1, tc16_i32_to_f32(s0_0 * dm0[1] + s0_1 * dm1[1]), acc[nt][1]);
                    acc[nt][2] = fmaf(d1 * dx0, tc16_i32_to_f32(s1_0 * dm0[2] + s1_1 * dm1[2]), acc[nt][2]);
                    acc[nt][3] = fmaf(d1 * dx1, tc16_i32_to_f32(s1_0 * dm0[3] + s1_1 * dm1[3]), acc[nt][3]);
                }
            };
            do_b16(2 * j,     q_cur.x, q_cur.z, sb0_lo, sb1_lo);
            do_b16(2 * j + 1, q_cur.y, q_cur.w, sb0_hi, sb1_hi);
        }
        if (j < 3) q_cur = q_nxt;
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq4xs_tiled_chunk_mma(
    const IQ4XSTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint2 m0 = __ldg(&wc.meta[g]), m1 = __ldg(&wc.meta[g + 8]);
    const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(m0.x & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(m1.x & 0xFFFFu)));
    const uint32_t sh0 = m0.x >> 16, sh1 = m1.x >> 16;
    const uint32_t sl0 = m0.y, sl1 = m1.y;
    uint4 q_cur = __ldg(&wc.qs[0][lane]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 q_nxt;
        if (j < 3) q_nxt = __ldg(&wc.qs[j + 1][lane]);
        auto do_b = [&](int b, uint32_t raw0, uint32_t raw1) {
            const int ls0 = static_cast<int>(((sl0 >> (4 * b)) & 15u) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = static_cast<int>(((sl1 >> (4 * b)) & 15u) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = d0 * static_cast<float>(ls0);
            const float dw1 = d1 * static_cast<float>(ls1);
            const uint32_t a0 = decode_iq4nl_nib4_t86(raw0 & 0xFFFFu);
            const uint32_t a2 = decode_iq4nl_nib4_t86(raw0 >> 16);
            const uint32_t a1 = decode_iq4nl_nib4_t86(raw1 & 0xFFFFu);
            const uint32_t a3 = decode_iq4nl_nib4_t86(raw1 >> 16);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t dm[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(dm, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                acc[nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(dm[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(dm[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(dm[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(dm[3]), acc[nt][3]);
            }
        };
        do_b(2 * j,     q_cur.x, q_cur.z);
        do_b(2 * j + 1, q_cur.y, q_cur.w);
        if (j < 3) q_cur = q_nxt;
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void q3k_tiled_chunk_mma(
    const Q3KTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const uint32_t s0_0 = __ldg(&wc.sc0[g]),     s0_1 = __ldg(&wc.sc1[g]),     s0_2 = __ldg(&wc.sc2[g]);
    const uint32_t s1_0 = __ldg(&wc.sc0[g + 8]), s1_1 = __ldg(&wc.sc1[g + 8]), s1_2 = __ldg(&wc.sc2[g + 8]);
    const uint4 hm = __ldg(&wc.hmask[lane]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t hsh = static_cast<uint32_t>(b);
            const uint32_t qsh = static_cast<uint32_t>(2 * s);
            const int32_t sc0a = q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b);
            const int32_t sc0b = q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b + 1);
            const int32_t sc1a = q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b);
            const int32_t sc1b = q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b + 1);
            const uint32_t a0_0 = ((qv.x >> qsh) & 0x03030303u) | (((~((hm.x >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
            const uint32_t a0_1 = ((qv.y >> qsh) & 0x03030303u) | (((~((hm.y >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
            const uint32_t a1_0 = ((qv.z >> qsh) & 0x03030303u) | (((~((hm.z >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
            const uint32_t a1_1 = ((qv.w >> qsh) & 0x03030303u) | (((~((hm.w >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t dm0[4] = {0, 0, 0, 0}, dm1[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(dm0, a0_0, a1_0, b0);
                mma_s8_m16n8k16(dm1, a0_1, a1_1, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                acc[nt][0] = fmaf(d0 * dx0, tc16_i32_to_f32(sc0a * dm0[0] + sc0b * dm1[0]), acc[nt][0]);
                acc[nt][1] = fmaf(d0 * dx1, tc16_i32_to_f32(sc0a * dm0[1] + sc0b * dm1[1]), acc[nt][1]);
                acc[nt][2] = fmaf(d1 * dx0, tc16_i32_to_f32(sc1a * dm0[2] + sc1b * dm1[2]), acc[nt][2]);
                acc[nt][3] = fmaf(d1 * dx1, tc16_i32_to_f32(sc1a * dm0[3] + sc1b * dm1[3]), acc[nt][3]);
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int BN>
__device__ __forceinline__ void stage_act_1s_xs16(
    const Q81Block* __restrict__ xq_tile, int chunk, int tid, int nthreads, int nb32, int T_cur,
    int8_t (&sxq)[BN][272], __half (&sdx)[8][BN], int16_t (&sxs16)[16][BN]) {
    for (int idx = tid; idx < BN * 8; idx += nthreads) {
        const int tk = idx >> 3, b = idx & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const half2 ds = __ldg(&blk.ds);
            sdx[b][tk] = __low2half(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&sxq[tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            int s0 = tc16_dp4a(0x01010101, static_cast<int>(x0), tc16_dp4a(0x01010101, static_cast<int>(x1),
                     tc16_dp4a(0x01010101, static_cast<int>(x2), tc16_dp4a(0x01010101, static_cast<int>(x3), 0))));
            int s1 = tc16_dp4a(0x01010101, static_cast<int>(x4), tc16_dp4a(0x01010101, static_cast<int>(x5),
                     tc16_dp4a(0x01010101, static_cast<int>(x6), tc16_dp4a(0x01010101, static_cast<int>(x7), 0))));
            sxs16[2 * b + 0][tk] = static_cast<int16_t>(s0);
            sxs16[2 * b + 1][tk] = static_cast<int16_t>(s1);
        } else {
            sdx[b][tk] = __float2half(0.0f);
            sxs16[2 * b + 0][tk] = 0; sxs16[2 * b + 1][tk] = 0;
            uint4* dst4 = reinterpret_cast<uint4*>(&sxq[tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int NTILES>
__device__ __forceinline__ void q2k_tiled_chunk_mma(
    const Q2KTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    const int16_t (&sxs16)[16][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dm0_u = __ldg(&wc.dm[g]), dm1_u = __ldg(&wc.dm[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&dm0_u);
    const half2 dm1 = *reinterpret_cast<const half2*>(&dm1_u);
    const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
    const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);
    const uint4 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
    const uint32_t sc0_arr[4] = {sc0_v.x, sc0_v.y, sc0_v.z, sc0_v.w};
    const uint32_t sc1_arr[4] = {sc1_v.x, sc1_v.y, sc1_v.z, sc1_v.w};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t sh = static_cast<uint32_t>(2 * s);
            const uint32_t sc0_pair = (sc0_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
            const uint32_t sc1_pair = (sc1_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
            const uint32_t s0_0 = sc0_pair & 0xFu, s0_1 = (sc0_pair >> 8) & 0xFu;
            const uint32_t s1_0 = sc1_pair & 0xFu, s1_1 = (sc1_pair >> 8) & 0xFu;
            const int32_t mn0_0 = static_cast<int32_t>((sc0_pair >> 4) & 0xFu);
            const int32_t mn0_1 = static_cast<int32_t>((sc0_pair >> 12) & 0xFu);
            const int32_t mn1_0 = static_cast<int32_t>((sc1_pair >> 4) & 0xFu);
            const int32_t mn1_1 = static_cast<int32_t>((sc1_pair >> 12) & 0xFu);
            const uint32_t a0 = ((qv.x >> sh) & 0x03030303u) * s0_0;
            const uint32_t a2 = ((qv.y >> sh) & 0x03030303u) * s0_1;
            const uint32_t a1 = ((qv.z >> sh) & 0x03030303u) * s1_0;
            const uint32_t a3 = ((qv.w >> sh) & 0x03030303u) * s1_1;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t dm[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(dm, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const int32_t xs0_0 = sxs16[2 * b + 0][t0],     xs0_1 = sxs16[2 * b + 1][t0];
                const int32_t xs1_0 = sxs16[2 * b + 0][t0 + 1], xs1_1 = sxs16[2 * b + 1][t0 + 1];
                acc[nt][0] = fmaf(d0_f * dx0, tc16_i32_to_f32(dm[0]), fmaf(m0_f * dx0, tc16_i32_to_f32(mn0_0 * xs0_0 + mn0_1 * xs0_1), acc[nt][0]));
                acc[nt][1] = fmaf(d0_f * dx1, tc16_i32_to_f32(dm[1]), fmaf(m0_f * dx1, tc16_i32_to_f32(mn0_0 * xs1_0 + mn0_1 * xs1_1), acc[nt][1]));
                acc[nt][2] = fmaf(d1_f * dx0, tc16_i32_to_f32(dm[2]), fmaf(m1_f * dx0, tc16_i32_to_f32(mn1_0 * xs0_0 + mn1_1 * xs0_1), acc[nt][2]));
                acc[nt][3] = fmaf(d1_f * dx1, tc16_i32_to_f32(dm[3]), fmaf(m1_f * dx1, tc16_i32_to_f32(mn1_0 * xs1_0 + mn1_1 * xs1_1), acc[nt][3]));
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)sxs16; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

} // namespace detail

#define GLIMMER_TILED_SM86_INCLUDED_IQ
#include "glimmer_tiled_iq_sm86.cuh"
#undef GLIMMER_TILED_SM86_INCLUDED_IQ

namespace detail {

// ============================================================================
// 11. Stage 2 Unified Direct / Split-K / Intra-CTA Split-K / FFN_GU TC Kernels
// ============================================================================
template <int KIND, int MODE, typename ChunkT, int NWARPS, int NTILES, bool SPLIT_K>
__global__ void __launch_bounds__(NWARPS * 32) k_gen_tiled_tc(
    const ChunkT* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NWARPS * 32;
    const int t_base = static_cast<int>(SPLIT_K ? blockIdx.z : blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = static_cast<int>(blockIdx.x) * NWARPS + warp;
    const bool tile_ok = (tile < n_tiles);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c0 = SPLIT_K ? (sk * c_per) : 0;
    const int c1 = SPLIT_K ? min(chunks, c0 + c_per) : chunks;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = SPLIT_K
        ? (y + (static_cast<size_t>(sk) * T + t_base) * n_out)
        : (y + static_cast<size_t>(t_base) * n_out);

    if (SPLIT_K && c0 >= c1) {
        if (tile_ok) {
            const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                if (r0 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = 0.0f;
                }
                if (r1 < n_out) {
                    if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = 0.0f;
                    if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t  sxq[BN][272];
    __shared__ alignas(16) __half  sdx[8][BN];
    __shared__ alignas(16) int16_t sxs16[(KIND == kQ2K) ? 16 : 1][BN];

    float acc[NTILES][4] = {};
    const ChunkT* w_tile = weights + static_cast<size_t>(tile_ok ? tile : 0) * chunks;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if constexpr (KIND == kQ2K) {
            stage_act_1s_xs16<BN>(xq_tile, chunk, tid, NTHREADS, nb32, T_cur, sxq, sdx, sxs16);
        } else {
            stage_act_1s<BN, false>(xq_tile, chunk, tid, NTHREADS, nb32, T_cur, sxq, sdx, nullptr);
        }
        __syncthreads();
        if (tile_ok) {
            if constexpr (KIND == kR4) {
                r4_tiled_chunk_mma<MODE, NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ4XS) {
                iq4xs_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kQ3K) {
                q3k_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kQ2K) {
                q2k_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, sxs16, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ1M) {
                iq1m_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2XXS) {
                iq2xxs_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2XS) {
                iq2xs_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2S) {
                iq2s_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ3XXS) {
                iq3xxs_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            } else if constexpr (KIND == kIQ3S) {
                iq3s_tiled_chunk_mma<NTILES>(w_tile[chunk], sxq, sdx, acc, lane, g, tig);
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (r0 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r0] = acc[nt][0];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r0] = acc[nt][1];
        }
        if (r1 < n_out) {
            if (t0 < T_cur) y_tile[static_cast<size_t>(t0) * n_out + r1] = acc[nt][2];
            if (t1 < T_cur) y_tile[static_cast<size_t>(t1) * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

template <int KIND, int MODE, typename ChunkT, int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_gen_tiled_intra_sk(
    const ChunkT* __restrict__ w0, float* __restrict__ y0, int n0,
    const ChunkT* __restrict__ w1, float* __restrict__ y1, int n1,
    const Q81Block* __restrict__ xq, int n_in, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K;
    const int wm = warp / NW_K;
    const int t0_cnt = n0 >> 4;
    const int t1_cnt = n1 >> 4;
    const int gt = static_cast<int>(blockIdx.x) * NTILE_M + wm;
    const ChunkT* w_mat = nullptr;
    int ltile = 0;
    if (gt < t0_cnt) { w_mat = w0; ltile = gt; }
    else if (gt < t0_cnt + t1_cnt) { w_mat = w1; ltile = gt - t0_cnt; }
    const bool tile_ok = (w_mat != nullptr);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t  sxq[NW_K][BN][272];
            alignas(16) __half  sdx[NW_K][8][BN];
            alignas(16) int16_t sxs16[NW_K][(KIND == kQ2K) ? 16 : 1][BN];
        } act;
        float red[NTILE_M][NW_K][BN][17];
    } u;

    float acc[NTILES][4] = {};
    const ChunkT* w_tile = tile_ok ? (w_mat + static_cast<size_t>(ltile) * chunks) : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;

    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks) {
            if constexpr (KIND == kQ2K) {
                stage_act_1s_xs16<BN>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                                      u.act.sxq[wk], u.act.sdx[wk], u.act.sxs16[wk]);
            } else {
                stage_act_1s<BN, false>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                                        u.act.sxq[wk], u.act.sdx[wk], nullptr);
            }
        }
        __syncthreads();
        if (tile_ok && chunk < chunks) {
            if constexpr (KIND == kR4) {
                r4_tiled_chunk_mma<MODE, NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ4XS) {
                iq4xs_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kQ3K) {
                q3k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kQ2K) {
                q2k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], u.act.sxs16[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ1M) {
                iq1m_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2XXS) {
                iq2xxs_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2XS) {
                iq2xs_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ2S) {
                iq2s_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ3XXS) {
                iq3xxs_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            } else if constexpr (KIND == kIQ3S) {
                iq3s_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
            }
        }
        __syncthreads();
    }

    if (tile_ok) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[wm][wk][t0][g]         = acc[nt][0];
            u.red[wm][wk][t0 + 1][g]     = acc[nt][1];
            u.red[wm][wk][t0][8 + g]     = acc[nt][2];
            u.red[wm][wk][t0 + 1][8 + g] = acc[nt][3];
        }
    }
    __syncthreads();

    const int tot = NTILE_M * T_cur * 16;
    for (int idx = tid; idx < tot; idx += NTHREADS) {
        const int lr = idx & 15;
        const int tmp = idx >> 4;
        const int tk = tmp % T_cur;
        const int tm = tmp / T_cur;
        const int gtile = static_cast<int>(blockIdx.x) * NTILE_M + tm;
        float* y_mat = nullptr;
        int n_mat = 0, lrow = 0;
        if (gtile < t0_cnt) { y_mat = y0; n_mat = n0; lrow = gtile * 16 + lr; }
        else if (gtile < t0_cnt + t1_cnt) { y_mat = y1; n_mat = n1; lrow = (gtile - t0_cnt) * 16 + lr; }
        if (y_mat != nullptr && lrow < n_mat) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
            y_mat[static_cast<size_t>(t_base + tk) * n_mat + lrow] = sum;
        }
    }
#else
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1; (void)xq; (void)n_in; (void)T;
#endif
}

template <int KIND, int MODE, typename ChunkT, int NTILES>
__global__ void __launch_bounds__(128) k_gen_tiled_ffn_gu_q8_1(
    const ChunkT* __restrict__ wg, const ChunkT* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int is_u = warp >> 1, half16 = warp & 1;
    const int tile = static_cast<int>(blockIdx.x) * 2 + half16;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t  sxq[BN][272];
            alignas(16) __half  sdx[8][BN];
            alignas(16) int16_t sxs16[(KIND == kQ2K) ? 16 : 1][BN];
        } act;
        float gu[2][BN][32];
    } u;

    float acc[NTILES][4] = {};
    const ChunkT* w_tile = (is_u ? wu : wg) + static_cast<size_t>(tile) * chunks;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if constexpr (KIND == kQ2K) {
            stage_act_1s_xs16<BN>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, u.act.sxs16);
        } else {
            stage_act_1s<BN, false>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, nullptr);
        }
        __syncthreads();
        if constexpr (KIND == kR4) {
            r4_tiled_chunk_mma<MODE, NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, acc, lane, g, tig);
        } else if constexpr (KIND == kIQ4XS) {
            iq4xs_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, acc, lane, g, tig);
        } else if constexpr (KIND == kQ3K) {
            q3k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, acc, lane, g, tig);
        } else if constexpr (KIND == kQ2K) {
            q2k_tiled_chunk_mma<NTILES>(w_tile[chunk], u.act.sxq, u.act.sdx, u.act.sxs16, acc, lane, g, tig);
        }
        __syncthreads();
    }

    const int lr0 = half16 * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        u.gu[is_u][t0][lr0]     = acc[nt][0];
        u.gu[is_u][t0 + 1][lr0] = acc[nt][1];
        u.gu[is_u][t0][lr1]     = acc[nt][2];
        u.gu[is_u][t0 + 1][lr1] = acc[nt][3];
    }
    __syncthreads();

    const int nb_out = n_out >> 5;
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float gv = u.gu[0][tk][lane];
        const float uv = u.gu[1][tk][lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        q81_write_warp_t86(v, lane, y_q8 + static_cast<size_t>(t_base + tk) * nb_out + blockIdx.x);
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 12. Stage 2 T=1..3 Ultra-High-BW DP4A GEMV on R4Tiled, IQ4XSTiled, Q3KTiled, Q2KTiled
// ============================================================================
template <int KIND, int MODE, typename ChunkT, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) k_gen_tiled_gemv_t1(
    const ChunkT* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int chunks = n_in >> 8;
    const ChunkT* w_tile = weights + static_cast<size_t>(tile) * chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = warp; chunk < chunks; chunk += NW_K) {
        const ChunkT& wc = w_tile[chunk];
        if constexpr (KIND == kR4) {
            const float d0 = __ldg(&wc.d_super[g]), d1 = __ldg(&wc.d_super[g + 8]);
            const uint32_t sc0_0 = __ldg(&wc.sc0[g]),     sc0_1 = __ldg(&wc.sc1[g]);
            const uint32_t sc1_0 = __ldg(&wc.sc0[g + 8]), sc1_1 = __ldg(&wc.sc1[g + 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 qv = __ldg(&wc.qs[j][lane]);
                const uint32_t s0_w = (j < 2) ? sc0_0 : sc0_1;
                const uint32_t s1_w = (j < 2) ? sc1_0 : sc1_1;
                const uint32_t sh = static_cast<uint32_t>((j & 1) * 16);
                auto do_sub = [&](int b, uint32_t raw0, uint32_t raw1, uint32_t sb0, uint32_t sb1) {
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const uint32_t a0_0 = r4::detail::decode_r4_nib4<MODE>(raw0 & 0xFFFFu);
                    const uint32_t a0_1 = r4::detail::decode_r4_nib4<MODE>(raw0 >> 16);
                    const uint32_t a1_0 = r4::detail::decode_r4_nib4<MODE>(raw1 & 0xFFFFu);
                    const uint32_t a1_1 = r4::detail::decode_r4_nib4<MODE>(raw1 >> 16);
                    if constexpr (MODE <= r4::R4_IQ1_32) {
                        const int dp0 = tc16_dp4a(a0_1, x1, tc16_dp4a(a0_0, x0, 0));
                        const int dp1 = tc16_dp4a(a1_1, x1, tc16_dp4a(a1_0, x0, 0));
                        acc0 = fmaf(d0 * static_cast<float>(sb0) * dx, static_cast<float>(dp0), acc0);
                        acc1 = fmaf(d1 * static_cast<float>(sb1) * dx, static_cast<float>(dp1), acc1);
                    } else {
                        const int s0_0 = static_cast<int>(2u * (sb0 & 0xFu) + 1u);
                        const int s0_1 = static_cast<int>(2u * (sb0 >> 4) + 1u);
                        const int s1_0 = static_cast<int>(2u * (sb1 & 0xFu) + 1u);
                        const int s1_1 = static_cast<int>(2u * (sb1 >> 4) + 1u);
                        const int p0 = s0_0 * tc16_dp4a(a0_0, x0, 0) + s0_1 * tc16_dp4a(a0_1, x1, 0);
                        const int p1 = s1_0 * tc16_dp4a(a1_0, x0, 0) + s1_1 * tc16_dp4a(a1_1, x1, 0);
                        acc0 = fmaf(d0 * dx, static_cast<float>(p0), acc0);
                        acc1 = fmaf(d1 * dx, static_cast<float>(p1), acc1);
                    }
                };
                do_sub(2 * j,     qv.x, qv.z, (s0_w >> sh) & 0xFFu,        (s1_w >> sh) & 0xFFu);
                do_sub(2 * j + 1, qv.y, qv.w, (s0_w >> (sh + 8u)) & 0xFFu, (s1_w >> (sh + 8u)) & 0xFFu);
            }
        } else if constexpr (KIND == kIQ4XS) {
            const uint2 m0 = __ldg(&wc.meta[g]), m1 = __ldg(&wc.meta[g + 8]);
            const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(m0.x & 0xFFFFu)));
            const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(m1.x & 0xFFFFu)));
            const uint32_t sh0 = m0.x >> 16, sh1 = m1.x >> 16;
            const uint32_t sl0 = m0.y, sl1 = m1.y;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 qv = __ldg(&wc.qs[j][lane]);
                auto do_sub = [&](int b, uint32_t raw0, uint32_t raw1) {
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const int ls0 = static_cast<int>(((sl0 >> (4 * b)) & 15u) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
                    const int ls1 = static_cast<int>(((sl1 >> (4 * b)) & 15u) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
                    const int dp0 = tc16_dp4a(decode_iq4nl_nib4_t86(raw0 >> 16), x1,
                                              tc16_dp4a(decode_iq4nl_nib4_t86(raw0 & 0xFFFFu), x0, 0));
                    const int dp1 = tc16_dp4a(decode_iq4nl_nib4_t86(raw1 >> 16), x1,
                                              tc16_dp4a(decode_iq4nl_nib4_t86(raw1 & 0xFFFFu), x0, 0));
                    acc0 = fmaf(d0 * static_cast<float>(ls0) * dx, static_cast<float>(dp0), acc0);
                    acc1 = fmaf(d1 * static_cast<float>(ls1) * dx, static_cast<float>(dp1), acc1);
                };
                do_sub(2 * j,     qv.x, qv.z);
                do_sub(2 * j + 1, qv.y, qv.w);
            }
        } else if constexpr (KIND == kQ3K) {
            const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
            const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
            const uint32_t s0_0 = __ldg(&wc.sc0[g]),     s0_1 = __ldg(&wc.sc1[g]),     s0_2 = __ldg(&wc.sc2[g]);
            const uint32_t s1_0 = __ldg(&wc.sc0[g + 8]), s1_1 = __ldg(&wc.sc1[g + 8]), s1_2 = __ldg(&wc.sc2[g + 8]);
            const uint4 hm = __ldg(&wc.hmask[lane]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int b = 4 * n + s;
                    const uint32_t hsh = static_cast<uint32_t>(b);
                    const uint32_t qsh = static_cast<uint32_t>(2 * s);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const uint32_t a0_0 = ((qv.x >> qsh) & 0x03030303u) | (((~((hm.x >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a0_1 = ((qv.y >> qsh) & 0x03030303u) | (((~((hm.y >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1_0 = ((qv.z >> qsh) & 0x03030303u) | (((~((hm.z >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1_1 = ((qv.w >> qsh) & 0x03030303u) | (((~((hm.w >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const int p0 = q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b)     * tc16_dp4a(a0_0, x0, 0) +
                                   q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b + 1) * tc16_dp4a(a0_1, x1, 0);
                    const int p1 = q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b)     * tc16_dp4a(a1_0, x0, 0) +
                                   q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b + 1) * tc16_dp4a(a1_1, x1, 0);
                    acc0 = fmaf(d0 * dx, static_cast<float>(p0), acc0);
                    acc1 = fmaf(d1 * dx, static_cast<float>(p1), acc1);
                }
            }
        } else if constexpr (KIND == kQ2K) {
            const uint32_t dm0_u = __ldg(&wc.dm[g]), dm1_u = __ldg(&wc.dm[g + 8]);
            const half2 dm0 = *reinterpret_cast<const half2*>(&dm0_u);
            const half2 dm1 = *reinterpret_cast<const half2*>(&dm1_u);
            const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
            const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);
            const uint4 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
            const uint32_t sc0_arr[4] = {sc0_v.x, sc0_v.y, sc0_v.z, sc0_v.w};
            const uint32_t sc1_arr[4] = {sc1_v.x, sc1_v.y, sc1_v.z, sc1_v.w};
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int b = 4 * n + s;
                    const uint32_t sh = static_cast<uint32_t>(2 * s);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const int qsp0 = tc16_dp4a(0x01010101, x0, 0);
                    const int qsp1 = tc16_dp4a(0x01010101, x1, 0);
                    const uint32_t sc0_pair = (sc0_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
                    const uint32_t sc1_pair = (sc1_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
                    const uint32_t a0 = ((qv.x >> sh) & 0x03030303u) * (sc0_pair & 0xFu);
                    const uint32_t a2 = ((qv.y >> sh) & 0x03030303u) * ((sc0_pair >> 8) & 0xFu);
                    const uint32_t a1 = ((qv.z >> sh) & 0x03030303u) * (sc1_pair & 0xFu);
                    const uint32_t a3 = ((qv.w >> sh) & 0x03030303u) * ((sc1_pair >> 8) & 0xFu);
                    const int dp0 = tc16_dp4a(a2, x1, tc16_dp4a(a0, x0, 0));
                    const int dp1 = tc16_dp4a(a3, x1, tc16_dp4a(a1, x0, 0));
                    const int ms0 = static_cast<int>((sc0_pair >> 4) & 0xFu) * qsp0 + static_cast<int>((sc0_pair >> 12) & 0xFu) * qsp1;
                    const int ms1 = static_cast<int>((sc1_pair >> 4) & 0xFu) * qsp0 + static_cast<int>((sc1_pair >> 12) & 0xFu) * qsp1;
                    acc0 = fmaf(d0_f * dx, static_cast<float>(dp0), fmaf(m0_f * dx, static_cast<float>(ms0), acc0));
                    acc1 = fmaf(d1_f * dx, static_cast<float>(dp1), fmaf(m1_f * dx, static_cast<float>(ms1), acc1));
                }
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

    __shared__ float sred[NW_K][16];
    if (tig == 0) {
        sred[warp][g] = acc0;
        sred[warp][g + 8] = acc1;
    }
    __syncthreads();
    if (tid < 16) {
        const int r = tile * 16 + tid;
        if (r < n_out) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NW_K; ++w) s += sred[w][tid];
            y[r] = s;
        }
    }
}

// ============================================================================
// 13. Stage 2 Coalesced Prefill Dequantizers (FP16 / BF16) for R4, IQ4XS, Q3K, Q2K
//     2 KiB/warp SMEM staging -> 100% coalesced STG.E.128 (128B full cache-line writes)!
// ============================================================================
template <int KIND, int MODE, typename ChunkT, typename DstT>
__global__ void __launch_bounds__(128) k_dequant_gen_tiled(
    const ChunkT* __restrict__ src, DstT* __restrict__ dst,
    int row0, int tile_n, int K) {
    const int chunks = K >> 8;
    const int total_tiles = (tile_n + 15) >> 4;
    const int w_id = static_cast<int>(threadIdx.x) >> 5;
    const int warp = (static_cast<int>(blockIdx.x) * 4) + w_id;
    if (warp >= total_tiles * chunks) return;
    const int t_rel = warp / chunks;
    const int chunk = warp - t_rel * chunks;
    const int abs_tile = (row0 >> 4) + t_rel;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int u4_col = lane & 7;
    const int r_lane = lane >> 3;

    __shared__ alignas(16) DstT s_out[4][16][64];
    const ChunkT& wc = src[static_cast<size_t>(abs_tile) * chunks + chunk];

    auto write_i8x4 = [&](int r, int col, uint32_t packed_i8, float scale, float bias) {
        store_f32x4_smem(s_out[w_id][r] + col,
            fmaf(scale, static_cast<float>(static_cast<int8_t>((packed_i8 >>  0) & 0xFFu)), bias),
            fmaf(scale, static_cast<float>(static_cast<int8_t>((packed_i8 >>  8) & 0xFFu)), bias),
            fmaf(scale, static_cast<float>(static_cast<int8_t>((packed_i8 >> 16) & 0xFFu)), bias),
            fmaf(scale, static_cast<float>(static_cast<int8_t>((packed_i8 >> 24) & 0xFFu)), bias));
    };

    auto flush_64 = [&](int col_base) {
        __syncwarp();
        const size_t col_off = static_cast<size_t>(chunk) * 256u + static_cast<size_t>(col_base);
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const int r = rr + r_lane;
            const int gr = t_rel * 16 + r;
            if (gr < tile_n) {
                reinterpret_cast<uint4*>(dst + static_cast<size_t>(gr) * K + col_off)[u4_col] =
                    reinterpret_cast<const uint4*>(s_out[w_id][r])[u4_col];
            }
        }
        __syncwarp();
    };

    if constexpr (KIND == kR4) {
        const float d0 = __ldg(&wc.d_super[g]), d1 = __ldg(&wc.d_super[g + 8]);
        const uint32_t sc0_0 = __ldg(&wc.sc0[g]),     sc0_1 = __ldg(&wc.sc1[g]);
        const uint32_t sc1_0 = __ldg(&wc.sc0[g + 8]), sc1_1 = __ldg(&wc.sc1[g + 8]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 qv = __ldg(&wc.qs[j][lane]);
            const uint32_t s0_w = (j < 2) ? sc0_0 : sc0_1;
            const uint32_t s1_w = (j < 2) ? sc1_0 : sc1_1;
            const uint32_t sh = static_cast<uint32_t>((j & 1) * 16);
            auto emit = [&](int half_b, uint32_t raw0, uint32_t raw1, uint32_t sb0, uint32_t sb1) {
                const int col = half_b * 32 + tig * 4;
                const uint32_t a0_0 = r4::detail::decode_r4_nib4<MODE>(raw0 & 0xFFFFu);
                const uint32_t a0_1 = r4::detail::decode_r4_nib4<MODE>(raw0 >> 16);
                const uint32_t a1_0 = r4::detail::decode_r4_nib4<MODE>(raw1 & 0xFFFFu);
                const uint32_t a1_1 = r4::detail::decode_r4_nib4<MODE>(raw1 >> 16);
                if constexpr (MODE <= r4::R4_IQ1_32) {
                    const float dw0 = d0 * static_cast<float>(sb0);
                    const float dw1 = d1 * static_cast<float>(sb1);
                    write_i8x4(g,     col,      a0_0, dw0, 0.0f);
                    write_i8x4(g,     col + 16, a0_1, dw0, 0.0f);
                    write_i8x4(g + 8, col,      a1_0, dw1, 0.0f);
                    write_i8x4(g + 8, col + 16, a1_1, dw1, 0.0f);
                } else {
                    write_i8x4(g,     col,      a0_0, d0 * static_cast<float>(2u * (sb0 & 0xFu) + 1u), 0.0f);
                    write_i8x4(g,     col + 16, a0_1, d0 * static_cast<float>(2u * (sb0 >> 4)   + 1u), 0.0f);
                    write_i8x4(g + 8, col,      a1_0, d1 * static_cast<float>(2u * (sb1 & 0xFu) + 1u), 0.0f);
                    write_i8x4(g + 8, col + 16, a1_1, d1 * static_cast<float>(2u * (sb1 >> 4)   + 1u), 0.0f);
                }
            };
            emit(0, qv.x, qv.z, (s0_w >> sh) & 0xFFu,        (s1_w >> sh) & 0xFFu);
            emit(1, qv.y, qv.w, (s0_w >> (sh + 8u)) & 0xFFu, (s1_w >> (sh + 8u)) & 0xFFu);
            flush_64(j * 64);
        }
    } else if constexpr (KIND == kIQ4XS) {
        const uint2 m0 = __ldg(&wc.meta[g]), m1 = __ldg(&wc.meta[g + 8]);
        const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(m0.x & 0xFFFFu)));
        const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(m1.x & 0xFFFFu)));
        const uint32_t sh0 = m0.x >> 16, sh1 = m1.x >> 16;
        const uint32_t sl0 = m0.y, sl1 = m1.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 qv = __ldg(&wc.qs[j][lane]);
            auto emit = [&](int b, int half_b, uint32_t raw0, uint32_t raw1) {
                const int col = half_b * 32 + tig * 4;
                const float dw0 = d0 * static_cast<float>(static_cast<int>(((sl0 >> (4 * b)) & 15u) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32);
                const float dw1 = d1 * static_cast<float>(static_cast<int>(((sl1 >> (4 * b)) & 15u) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32);
                write_i8x4(g,     col,      decode_iq4nl_nib4_t86(raw0 & 0xFFFFu), dw0, 0.0f);
                write_i8x4(g,     col + 16, decode_iq4nl_nib4_t86(raw0 >> 16),     dw0, 0.0f);
                write_i8x4(g + 8, col,      decode_iq4nl_nib4_t86(raw1 & 0xFFFFu), dw1, 0.0f);
                write_i8x4(g + 8, col + 16, decode_iq4nl_nib4_t86(raw1 >> 16),     dw1, 0.0f);
            };
            emit(2 * j,     0, qv.x, qv.z);
            emit(2 * j + 1, 1, qv.y, qv.w);
            flush_64(j * 64);
        }
    } else if constexpr (KIND == kQ3K) {
        const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
        const uint32_t s0_0 = __ldg(&wc.sc0[g]),     s0_1 = __ldg(&wc.sc1[g]),     s0_2 = __ldg(&wc.sc2[g]);
        const uint32_t s1_0 = __ldg(&wc.sc0[g + 8]), s1_1 = __ldg(&wc.sc1[g + 8]), s1_2 = __ldg(&wc.sc2[g + 8]);
        const uint4 hm = __ldg(&wc.hmask[lane]);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int s = pair * 2 + sub;
                    const int b = 4 * n + s, col = sub * 32 + tig * 4;
                    const uint32_t hsh = static_cast<uint32_t>(b), qsh = static_cast<uint32_t>(2 * s);
                    const uint32_t a0_0 = ((qv.x >> qsh) & 0x03030303u) | (((~((hm.x >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a0_1 = ((qv.y >> qsh) & 0x03030303u) | (((~((hm.y >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1_0 = ((qv.z >> qsh) & 0x03030303u) | (((~((hm.z >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1_1 = ((qv.w >> qsh) & 0x03030303u) | (((~((hm.w >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    write_i8x4(g,     col,      a0_0, d0 * static_cast<float>(q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b)),     0.0f);
                    write_i8x4(g,     col + 16, a0_1, d0 * static_cast<float>(q3k_get_sc_t86(s0_0, s0_1, s0_2, 2 * b + 1)), 0.0f);
                    write_i8x4(g + 8, col,      a1_0, d1 * static_cast<float>(q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b)),     0.0f);
                    write_i8x4(g + 8, col + 16, a1_1, d1 * static_cast<float>(q3k_get_sc_t86(s1_0, s1_1, s1_2, 2 * b + 1)), 0.0f);
                }
                flush_64(n * 128 + pair * 64);
            }
        }
    } else if constexpr (KIND == kQ2K) {
        const uint32_t dm0_u = __ldg(&wc.dm[g]), dm1_u = __ldg(&wc.dm[g + 8]);
        const half2 dm0 = *reinterpret_cast<const half2*>(&dm0_u);
        const half2 dm1 = *reinterpret_cast<const half2*>(&dm1_u);
        const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
        const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);
        const uint4 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
        const uint32_t sc0_arr[4] = {sc0_v.x, sc0_v.y, sc0_v.z, sc0_v.w};
        const uint32_t sc1_arr[4] = {sc1_v.x, sc1_v.y, sc1_v.z, sc1_v.w};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = __ldg(&wc.qs[n][lane]);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int s = pair * 2 + sub;
                    const int b = 4 * n + s, col = sub * 32 + tig * 4;
                    const uint32_t sh = static_cast<uint32_t>(2 * s);
                    const uint32_t sc0_pair = (sc0_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
                    const uint32_t sc1_pair = (sc1_arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu;
                    write_i8x4(g,     col,      (qv.x >> sh) & 0x03030303u, d0_f * static_cast<float>(sc0_pair & 0xFu),        m0_f * static_cast<float>((sc0_pair >> 4) & 0xFu));
                    write_i8x4(g,     col + 16, (qv.y >> sh) & 0x03030303u, d0_f * static_cast<float>((sc0_pair >> 8) & 0xFu), m0_f * static_cast<float>((sc0_pair >> 12) & 0xFu));
                    write_i8x4(g + 8, col,      (qv.z >> sh) & 0x03030303u, d1_f * static_cast<float>(sc1_pair & 0xFu),        m1_f * static_cast<float>((sc1_pair >> 4) & 0xFu));
                    write_i8x4(g + 8, col + 16, (qv.w >> sh) & 0x03030303u, d1_f * static_cast<float>((sc1_pair >> 8) & 0xFu), m1_f * static_cast<float>((sc1_pair >> 12) & 0xFu));
                }
                flush_64(n * 128 + pair * 64);
            }
        }
    }
}

// Runtime-mode dispatcher for R4TiledChunk (all 6 R4 modes share identical 2,240 B R4TiledChunk layout).
// Called between __syncthreads() barriers; warp-uniform across every warp -> zero divergence.
template <int NTILES>
__device__ __forceinline__ void r4_tiled_chunk_mma_dyn(
    int mode, const R4TiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
    switch (mode) {
    case r4::R4_IQ3S_32:   r4_tiled_chunk_mma<r4::R4_IQ3S_32,   NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    case r4::R4_IQ3XXS_32: r4_tiled_chunk_mma<r4::R4_IQ3XXS_32, NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    case r4::R4_IQ2_32:    r4_tiled_chunk_mma<r4::R4_IQ2_32,    NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    case r4::R4_IQ1_32:    r4_tiled_chunk_mma<r4::R4_IQ1_32,    NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    case r4::R4_IQ2_16:    r4_tiled_chunk_mma<r4::R4_IQ2_16,    NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    case r4::R4_IQ1_16:    r4_tiled_chunk_mma<r4::R4_IQ1_16,    NTILES>(wc, sxq, sdx, acc, lane, g, tig); break;
    default: break;
    }
}

// Heterogeneous R4Tiled Pair TC (supports any two R4 modes mode0, mode1 in one fused launch, e.g. wq + wgate)
template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_r4_tiled_hetero_pair_intra_sk(
    int mode0, const R4TiledChunk* __restrict__ w0, float* __restrict__ y0, int n0,
    int mode1, const R4TiledChunk* __restrict__ w1, float* __restrict__ y1, int n1,
    const Q81Block* __restrict__ xq, int n_in, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wk = warp % NW_K;
    const int wm = warp / NW_K;
    const int t0_cnt = n0 >> 4;
    const int t1_cnt = n1 >> 4;
    const int gt = static_cast<int>(blockIdx.x) * NTILE_M + wm;
    const R4TiledChunk* w_mat = nullptr;
    int ltile = 0;
    int tile_mode = -1;
    if (gt < t0_cnt) { w_mat = w0; ltile = gt; tile_mode = mode0; }
    else if (gt < t0_cnt + t1_cnt) { w_mat = w1; ltile = gt - t0_cnt; tile_mode = mode1; }
    const bool tile_ok = (w_mat != nullptr);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[NW_K][BN][272];
            alignas(16) __half sdx[NW_K][8][BN];
        } act;
        float red[NTILE_M][NW_K][BN][17];
    } u;

    float acc[NTILES][4] = {};
    const R4TiledChunk* w_tile = tile_ok ? (w_mat + static_cast<size_t>(ltile) * chunks) : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;

    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks) {
            stage_act_1s<BN, false>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur, u.act.sxq[wk], u.act.sdx[wk]);
        }
        __syncthreads();
        if (tile_ok && chunk < chunks) {
            r4_tiled_chunk_mma_dyn<NTILES>(tile_mode, w_tile[chunk], u.act.sxq[wk], u.act.sdx[wk], acc, lane, g, tig);
        }
        __syncthreads();
    }

    if (tile_ok) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            u.red[wm][wk][t0][g]     = acc[nt][0];
            u.red[wm][wk][t1][g]     = acc[nt][1];
            u.red[wm][wk][t0][g + 8] = acc[nt][2];
            u.red[wm][wk][t1][g + 8] = acc[nt][3];
        }
    }
    __syncthreads();

    const int n_tot = n0 + n1;
    const int total_out = T_cur * (NTILE_M * 16);
    for (int idx = tid; idx < total_out; idx += NTHREADS) {
        const int row_local = idx & (NTILE_M * 16 - 1);
        const int tk = idx / (NTILE_M * 16);
        const int wmi = row_local >> 4, r = row_local & 15;
        const int row_g = static_cast<int>(blockIdx.x) * (NTILE_M * 16) + row_local;
        if (row_g < n_tot) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < NW_K; ++k) sum += u.red[wmi][k][tk][r];
            float* dst = (row_g < n0) ? y0 : y1;
            const int dst_n = (row_g < n0) ? n0 : n1;
            const int lr = (row_g < n0) ? row_g : (row_g - n0);
            dst[static_cast<size_t>(t_base + tk) * dst_n + lr] = sum;
        }
    }
#else
    (void)mode0; (void)w0; (void)y0; (void)n0; (void)mode1; (void)w1; (void)y1; (void)n1; (void)xq; (void)n_in; (void)T;
#endif
}

// Heterogeneous R4Tiled Fused FFN Gate+Up+SwiGLU -> Q8_1 (supports any two R4 modes mode_g, mode_u)
template <int NTILES>
__global__ void __launch_bounds__(128) k_r4_tiled_ffn_gu_hetero_q8_1(
    int mode_g, const R4TiledChunk* __restrict__ wg,
    int mode_u, const R4TiledChunk* __restrict__ wu,
    const Q81Block* __restrict__ xq,
    Q81Block* __restrict__ yq, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tile_pair = static_cast<int>(blockIdx.x) * 2;
    const int half_id = warp >> 1;
    const bool is_up = ((warp & 1) != 0);
    const int tile = tile_pair + half_id;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int nb32_out = n_out >> 5;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ alignas(16) int8_t sxq[BN][272];
    __shared__ alignas(16) __half sdx[8][BN];
    __shared__ alignas(16) float  s_out[BN][32];

    float acc[NTILES][4] = {};
    const R4TiledChunk* w_tile = (is_up ? wu : wg) + static_cast<size_t>(tile) * chunks;
    const int my_mode = is_up ? mode_u : mode_g;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act_1s<BN, false>(xq_tile, chunk, tid, 128, nb32, T_cur, sxq, sdx);
        __syncthreads();
        r4_tiled_chunk_mma_dyn<NTILES>(my_mode, w_tile[chunk], sxq, sdx, acc, lane, g, tig);
        __syncthreads();
    }

    if (!is_up) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const int r0 = half_id * 16 + g, r1 = r0 + 8;
            if (t0 < T_cur) { s_out[t0][r0] = acc[nt][0]; s_out[t0][r1] = acc[nt][2]; }
            if (t1 < T_cur) { s_out[t1][r0] = acc[nt][1]; s_out[t1][r1] = acc[nt][3]; }
        }
    }
    __syncthreads();

    if (is_up) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const int r0 = half_id * 16 + g, r1 = r0 + 8;
            if (t0 < T_cur) {
                const float g0 = s_out[t0][r0]; s_out[t0][r0] = (g0 / (1.0f + __expf(-g0))) * acc[nt][0];
                const float g1 = s_out[t0][r1]; s_out[t0][r1] = (g1 / (1.0f + __expf(-g1))) * acc[nt][2];
            }
            if (t1 < T_cur) {
                const float g0 = s_out[t1][r0]; s_out[t1][r0] = (g0 / (1.0f + __expf(-g0))) * acc[nt][1];
                const float g1 = s_out[t1][r1]; s_out[t1][r1] = (g1 / (1.0f + __expf(-g1))) * acc[nt][3];
            }
        }
    }
    __syncthreads();

    const int blk_out = static_cast<int>(blockIdx.x);
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float v = s_out[tk][lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = min(127, max(-127, __float2int_rn(v * inv_d)));
        int qsum = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        Q81Block& dst = yq[static_cast<size_t>(t_base + tk) * nb32_out + blk_out];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            const float d_f16 = __half2float(__float2half(d));
            dst.ds = __floats2half2_rn(d_f16, d_f16 * static_cast<float>(qsum));
        }
    }
#else
    (void)mode_g; (void)wg; (void)mode_u; (void)wu; (void)xq; (void)yq; (void)n_in; (void)n_out; (void)T;
#endif
}

} // namespace detail

// ============================================================================
// Public Host Launchers
// ============================================================================
inline bool launch_repack_q4k_to_tiled(
    const void* src, void* dst, int K, int N, cudaStream_t s) {
    if (!src || !dst || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    detail::k_repack_q4k_to_tiled<<<dim3(static_cast<unsigned>(N >> 4), static_cast<unsigned>(K >> 8)), 32, 0, s>>>(
        static_cast<const uint8_t*>(src), static_cast<Q4KTiledChunk*>(dst), K, N);
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_repack_q6k_to_tiled(
    const void* src, void* dst, int K, int N, cudaStream_t s) {
    if (!src || !dst || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    detail::k_repack_q6k_to_tiled<<<dim3(static_cast<unsigned>(N >> 4), static_cast<unsigned>(K >> 8)), 32, 0, s>>>(
        static_cast<const uint8_t*>(src), static_cast<Q6KTiledChunk*>(dst), K, N);
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_gemv(
    const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const Q4KTiledChunk*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const int nb32 = K >> 5;
    const unsigned n_tiles = static_cast<unsigned>(N >> 4);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32;
        float* yt = Y + static_cast<size_t>(t) * N;
        if (N >= 32768) {
            detail::k_q4k_tiled_gemv_t1<2><<<n_tiles, 64, 0, s>>>(wt, xt, yt, K, N);
        } else {
            detail::k_q4k_tiled_gemv_t1<4><<<n_tiles, 128, 0, s>>>(wt, xt, yt, K, N);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q6k_tiled_gemv(
    const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const Q6KTiledChunk*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const int nb32 = K >> 5;
    const unsigned n_tiles = static_cast<unsigned>(N >> 4);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32;
        float* yt = Y + static_cast<size_t>(t) * N;
        if (N >= 32768) {
            detail::k_q6k_tiled_gemv_t1<2><<<n_tiles, 64, 0, s>>>(wt, xt, yt, K, N);
        } else {
            detail::k_q6k_tiled_gemv_t1<4><<<n_tiles, 128, 0, s>>>(wt, xt, yt, K, N);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_multi_gemv(
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    const void* w3, float* y3, int n3,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    const int n_tot = n0 + n1 + n2 + n3;
    if (K <= 0 || n_tot <= 0 || T <= 0 || (K & 255) != 0) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    const auto* p0 = static_cast<const Q4KTiledChunk*>(w0);
    const auto* p1 = static_cast<const Q4KTiledChunk*>(w1);
    const auto* p2 = static_cast<const Q4KTiledChunk*>(w2);
    const auto* p3 = static_cast<const Q4KTiledChunk*>(w3);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const int nb32 = K >> 5;
    const unsigned n_tiles = static_cast<unsigned>(n_tot >> 4);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32;
        detail::k_q4k_tiled_multi_gemv_t1<4><<<n_tiles, 128, 0, s>>>(
            p0, y0 ? (y0 + static_cast<size_t>(t) * n0) : nullptr, n0,
            p1, y1 ? (y1 + static_cast<size_t>(t) * n1) : nullptr, n1,
            p2, y2 ? (y2 + static_cast<size_t>(t) * n2) : nullptr, n2,
            p3, y3 ? (y3 + static_cast<size_t>(t) * n3) : nullptr, n3,
            xt, K);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_ffn_gu_gemv(
    const void* Wg, const void* Wu, const void* X_q8_1, float* Y_f32, void* Y_q8_1,
    int K, int N, int T, bool write_q8, cudaStream_t s) {
    if (!Wg || !Wu || !X_q8_1 || K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0 || (N & 31) != 0) return false;
    const auto* wg = static_cast<const Q4KTiledChunk*>(Wg);
    const auto* wu = static_cast<const Q4KTiledChunk*>(Wu);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(Y_q8_1);
    const int nb32_in = K >> 5;
    const int nb32_out = N >> 5;
    const unsigned blocks = static_cast<unsigned>(nb32_out);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32_in;
        if (write_q8) {
            detail::k_q4k_tiled_ffn_gu_gemv_t1<true><<<blocks, 256, 0, s>>>(
                wg, wu, xt, nullptr, yq + static_cast<size_t>(t) * nb32_out, K, N);
        } else {
            detail::k_q4k_tiled_ffn_gu_gemv_t1<false><<<blocks, 256, 0, s>>>(
                wg, wu, xt, Y_f32 + static_cast<size_t>(t) * N, nullptr, K, N);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_tc(
    const void* W, const void* X_q8_1, float* Y,
    float* part_buf, size_t part_floats,
    int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const Q4KTiledChunk*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((N + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);

    // 1. Medium-N, Large-K (ffn_dn: N=6656, K=19968): 4-warp Split-K sk=5 (752 GB/s!)
    const int chunks = K >> 8;
    if (N <= 8192 && chunks >= 48 && part_buf != nullptr && (N & 3) == 0) {
        int sk = 5;
        while (sk > 1 && part_floats < static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N)) --sk;
        if (sk > 1) {
            if (T <= 8) {
                detail::k_q4k_tiled_tc<4, 1, true><<<dim3(gx64, sk, 1), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
            } else {
                detail::k_q4k_tiled_tc<4, 2, true><<<dim3(gx64, sk, gy16), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
            }
            const int tot4 = T * (N >> 2);
            detail::k_tc16_splitk_reduce_f4<<<static_cast<unsigned>((tot4 + 255) / 256), 256, 0, s>>>(part_buf, Y, N, T, sk);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    // 2. Small/Medium-N (wo, drafter projs, N <= 10240): Intra-CTA K-split (0 partial buf, 0 reduce launch!)
    //    For N <= 8192 & chunks >= 8 (e.g. wo 6656x4096): M2,K4 (208 CTAs) eliminates 104-CTA wave cliff (517 vs 473 GB/s).
    if (N <= 10240 && chunks >= 2) {
        if (N <= 8192 && chunks >= 8) {
            const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
            if (T <= 8) {
                detail::k_q4k_tiled_multi_intra_sk<2, 4, 1><<<dim3(gx32, 1), 256, 0, s>>>(
                    wt, Y, N, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, xq, K, T);
            } else {
                detail::k_q4k_tiled_multi_intra_sk<2, 4, 2><<<dim3(gx32, gy16), 256, 0, s>>>(
                    wt, Y, N, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, xq, K, T);
            }
        } else {
            if (T <= 8) {
                detail::k_q4k_tiled_multi_intra_sk<4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(
                    wt, Y, N, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, xq, K, T);
            } else {
                detail::k_q4k_tiled_multi_intra_sk<4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
                    wt, Y, N, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, xq, K, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    // 3. Large-N (lm_head, FFN single, N > 10240): Direct 4-warp (BM=64, 825 GB/s!)
    if (T <= 8) {
        detail::k_q4k_tiled_tc<4, 1, false><<<dim3(gx64, 1), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    } else {
        detail::k_q4k_tiled_tc<4, 2, false><<<dim3(gx64, gy16), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_multi_tc(
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    const void* w3, float* y3, int n3,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    const int n_tot = n0 + n1 + n2 + n3;
    if (K <= 0 || n_tot <= 0 || T <= 0 || T > 64 || (K & 255) != 0) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    const auto* p0 = static_cast<const Q4KTiledChunk*>(w0);
    const auto* p1 = static_cast<const Q4KTiledChunk*>(w1);
    const auto* p2 = static_cast<const Q4KTiledChunk*>(w2);
    const auto* p3 = static_cast<const Q4KTiledChunk*>(w3);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_q4k_tiled_multi_intra_sk<4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(
            p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, xq, K, T);
    } else {
        detail::k_q4k_tiled_multi_intra_sk<4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
            p0, y0, n0, p1, y1, n1, p2, y2, n2, p3, y3, n3, xq, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q4k_tiled_ffn_gu_tc(
    const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    if (!Wg || !Wu || !X_q8_1 || !Y_q8_1 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 31) != 0) return false;
    const auto* wg = static_cast<const Q4KTiledChunk*>(Wg);
    const auto* wu = static_cast<const Q4KTiledChunk*>(Wu);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(Y_q8_1);
    const unsigned gx32 = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_q4k_tiled_ffn_gu_q8_1<1><<<dim3(gx32, 1), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    } else {
        detail::k_q4k_tiled_ffn_gu_q8_1<2><<<dim3(gx32, gy16), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_q6k_tiled_tc(
    const void* W, const void* X_q8_1, float* Y,
    float* part_buf, size_t part_floats,
    int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const Q6KTiledChunk*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((N + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const int chunks = K >> 8;

    int sk = 1;
    if (N <= 8192 && part_buf != nullptr && (N & 3) == 0) {
        if (chunks >= 96) sk = 4;      // df_fc K=33280 -> 718 GB/s (2.27x!)
        else if (chunks >= 32) sk = 3; // ffn_dn K=19968
        else if (chunks >= 12) sk = 2; // wo / narrow projs
        while (sk > 1 && part_floats < static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N)) --sk;
    }
    if (sk > 1) {
        if (T <= 8) {
            detail::k_q6k_tiled_tc<4, 1, true><<<dim3(gx64, sk, 1), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
        } else {
            detail::k_q6k_tiled_tc<4, 2, true><<<dim3(gx64, sk, gy16), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
        }
        const int tot4 = T * (N >> 2);
        detail::k_tc16_splitk_reduce_f4<<<static_cast<unsigned>((tot4 + 255) / 256), 256, 0, s>>>(part_buf, Y, N, T, sk);
        return cudaGetLastError() == cudaSuccess;
    }
    if (T <= 8) {
        detail::k_q6k_tiled_tc<4, 1, false><<<dim3(gx64, 1), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    } else {
        detail::k_q6k_tiled_tc<4, 2, false><<<dim3(gx64, gy16), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_repack_to_tiled(
    int kind, const void* src, void* dst, int K, int N, cudaStream_t s) {
    if (!src || !dst || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    const dim3 g(static_cast<unsigned>(N >> 4), static_cast<unsigned>(K >> 8));
    switch (kind) {
    case kQ4K:
        detail::k_repack_q4k_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<Q4KTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kQ6K:
        detail::k_repack_q6k_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<Q6KTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kQ3K:
        detail::k_repack_q3k_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<Q3KTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kQ2K:
        detail::k_repack_q2k_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<Q2KTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ4XS:
        detail::k_repack_iq4xs_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ4XSTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ1M:
        detail::k_repack_iq1m_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ1MTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2XXS:
        detail::k_repack_iq2xxs_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ2XXSTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2XS:
        detail::k_repack_iq2xs_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ2XSTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2S:
        detail::k_repack_iq2s_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ2STiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ3XXS:
        detail::k_repack_iq3xxs_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ3XXSTiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    case kIQ3S:
        detail::k_repack_iq3s_to_tiled<<<g, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ3STiledChunk*>(dst), K, N);
        return cudaGetLastError() == cudaSuccess;
    default: return false;
    }
}

inline bool launch_repack_r4_to_r4tiled(
    const void* src_r4, void* dst_r4t, int K, int N, cudaStream_t s) {
    if (!src_r4 || !dst_r4t || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    detail::k_repack_r4_to_r4tiled<<<dim3(static_cast<unsigned>(N >> 4), static_cast<unsigned>(K >> 8)), 32, 0, s>>>(
        static_cast<const r4::RepackR4Block*>(src_r4), static_cast<R4TiledChunk*>(dst_r4t), K, N);
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, int MODE, typename ChunkT>
inline bool launch_gen_tiled_tc_impl(
    const void* W, const void* X_q8_1, float* Y,
    float* part_buf, size_t part_floats,
    int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const ChunkT*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((N + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const int chunks = K >> 8;

    if (N <= 8192 && chunks >= 12 && part_buf != nullptr && (N & 3) == 0) {
        int sk = (N <= 512 && chunks >= 16) ? 7 : ((chunks >= 48) ? 5 : ((N <= 5120) ? 4 : 3));
        while (sk > 1 && part_floats < static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N)) --sk;
        if (sk > 1) {
            if (T <= 8) {
                detail::k_gen_tiled_tc<KIND, MODE, ChunkT, 4, 1, true><<<dim3(gx64, sk, 1), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
            } else {
                detail::k_gen_tiled_tc<KIND, MODE, ChunkT, 4, 2, true><<<dim3(gx64, sk, gy16), 128, 0, s>>>(wt, xq, part_buf, K, N, T, sk);
            }
            const int tot4 = T * (N >> 2);
            detail::k_tc16_splitk_reduce_f4<<<static_cast<unsigned>((tot4 + 255) / 256), 256, 0, s>>>(part_buf, Y, N, T, sk);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (N <= 10240 && chunks >= 2) {
        if (N <= 5120) {
            const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
            if (T <= 8) {
                detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 2, 2, 1><<<dim3(gx32, 1), 128, 0, s>>>(wt, Y, N, nullptr, nullptr, 0, xq, K, T);
            } else {
                detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 2, 2, 2><<<dim3(gx32, gy16), 128, 0, s>>>(wt, Y, N, nullptr, nullptr, 0, xq, K, T);
            }
        } else {
            if (T <= 8) {
                detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(wt, Y, N, nullptr, nullptr, 0, xq, K, T);
            } else {
                detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(wt, Y, N, nullptr, nullptr, 0, xq, K, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (T <= 8) {
        detail::k_gen_tiled_tc<KIND, MODE, ChunkT, 4, 1, false><<<dim3(gx64, 1), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    } else {
        detail::k_gen_tiled_tc<KIND, MODE, ChunkT, 4, 2, false><<<dim3(gx64, gy16), 128, 0, s>>>(wt, xq, Y, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, int MODE, typename ChunkT>
inline bool launch_gen_tiled_gemv_impl(
    const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const ChunkT*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const int nb32 = K >> 5;
    const unsigned n_tiles = static_cast<unsigned>(N >> 4);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32;
        float* yt = Y + static_cast<size_t>(t) * N;
        if (N >= 32768) {
            detail::k_gen_tiled_gemv_t1<KIND, MODE, ChunkT, 2><<<n_tiles, 64, 0, s>>>(wt, xt, yt, K, N);
        } else {
            detail::k_gen_tiled_gemv_t1<KIND, MODE, ChunkT, 4><<<n_tiles, 128, 0, s>>>(wt, xt, yt, K, N);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, int MODE, typename ChunkT>
inline bool launch_gen_tiled_ffn_gu_impl(
    const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    if (!Wg || !Wu || !X_q8_1 || !Y_q8_1 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 31) != 0) return false;
    const auto* wg = static_cast<const ChunkT*>(Wg);
    const auto* wu = static_cast<const ChunkT*>(Wu);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(Y_q8_1);
    const unsigned gx32 = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_gen_tiled_ffn_gu_q8_1<KIND, MODE, ChunkT, 1><<<dim3(gx32, 1), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    } else {
        detail::k_gen_tiled_ffn_gu_q8_1<KIND, MODE, ChunkT, 2><<<dim3(gx32, gy16), 128, 0, s>>>(wg, wu, xq, yq, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, int MODE, typename ChunkT>
inline bool launch_iq_tiled_gemv_impl(
    const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    (void)MODE;
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    const auto* wt = static_cast<const ChunkT*>(W);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const int nb32 = K >> 5;
    const unsigned n_tiles = static_cast<unsigned>(N >> 4);
    for (int t = 0; t < T; ++t) {
        const auto* xt = xq + static_cast<size_t>(t) * nb32;
        float* yt = Y + static_cast<size_t>(t) * N;
        if (N >= 32768) {
            detail::k_iq_tiled_gemv_t1<KIND, ChunkT, 2><<<n_tiles, 64, 0, s>>>(wt, xt, yt, K, N);
        } else {
            detail::k_iq_tiled_gemv_t1<KIND, ChunkT, 4><<<n_tiles, 128, 0, s>>>(wt, xt, yt, K, N);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tiled_tc(
    int kind, const void* W, const void* X_q8_1, float* Y,
    float* part_buf, size_t part_floats,
    int K, int N, int T, cudaStream_t s) {
    switch (kind) {
    case kQ4K:   return launch_q4k_tiled_tc(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kQ6K:   return launch_q6k_tiled_tc(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kQ3K:   return launch_gen_tiled_tc_impl<kQ3K, 0, Q3KTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kQ2K:   return launch_gen_tiled_tc_impl<kQ2K, 0, Q2KTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ4XS: return launch_gen_tiled_tc_impl<kIQ4XS, 0, IQ4XSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ1M:   return launch_gen_tiled_tc_impl<kIQ1M, 0, IQ1MTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ2XXS: return launch_gen_tiled_tc_impl<kIQ2XXS, 0, IQ2XXSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ2XS:  return launch_gen_tiled_tc_impl<kIQ2XS, 0, IQ2XSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ2S:   return launch_gen_tiled_tc_impl<kIQ2S, 0, IQ2STiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ3XXS: return launch_gen_tiled_tc_impl<kIQ3XXS, 0, IQ3XXSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case kIQ3S:   return launch_gen_tiled_tc_impl<kIQ3S, 0, IQ3STiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    default:     return false;
    }
}

inline bool launch_tiled_gemv(
    int kind, const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    switch (kind) {
    case kQ4K:   return launch_q4k_tiled_gemv(W, X_q8_1, Y, K, N, T, s);
    case kQ6K:   return launch_q6k_tiled_gemv(W, X_q8_1, Y, K, N, T, s);
    case kQ3K:   return launch_gen_tiled_gemv_impl<kQ3K, 0, Q3KTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kQ2K:   return launch_gen_tiled_gemv_impl<kQ2K, 0, Q2KTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ4XS: return launch_gen_tiled_gemv_impl<kIQ4XS, 0, IQ4XSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ1M:   return launch_iq_tiled_gemv_impl<kIQ1M, 0, IQ1MTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ2XXS: return launch_iq_tiled_gemv_impl<kIQ2XXS, 0, IQ2XXSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ2XS:  return launch_iq_tiled_gemv_impl<kIQ2XS, 0, IQ2XSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ2S:   return launch_iq_tiled_gemv_impl<kIQ2S, 0, IQ2STiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ3XXS: return launch_iq_tiled_gemv_impl<kIQ3XXS, 0, IQ3XXSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ3S:   return launch_iq_tiled_gemv_impl<kIQ3S, 0, IQ3STiledChunk>(W, X_q8_1, Y, K, N, T, s);
    default:     return false;
    }
}

inline bool launch_tiled_ffn_gu_tc(
    int kind, const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    switch (kind) {
    case kQ4K:   return launch_q4k_tiled_ffn_gu_tc(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kQ3K:   return launch_gen_tiled_ffn_gu_impl<kQ3K, 0, Q3KTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kQ2K:   return launch_gen_tiled_ffn_gu_impl<kQ2K, 0, Q2KTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kIQ4XS: return launch_gen_tiled_ffn_gu_impl<kIQ4XS, 0, IQ4XSTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    default:     return false;
    }
}

inline bool launch_r4_tiled_tc(
    int mode, const void* W, const void* X_q8_1, float* Y,
    float* part_buf, size_t part_floats,
    int K, int N, int T, cudaStream_t s) {
    switch (mode) {
    case r4::R4_IQ3S_32:   return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ3S_32,   R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case r4::R4_IQ3XXS_32: return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ3XXS_32, R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case r4::R4_IQ2_32:    return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ2_32,    R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case r4::R4_IQ1_32:    return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ1_32,    R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case r4::R4_IQ2_16:    return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ2_16,    R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    case r4::R4_IQ1_16:    return launch_gen_tiled_tc_impl<kR4, r4::R4_IQ1_16,    R4TiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, s);
    default:               return false;
    }
}

template <int KIND, int MODE, typename ChunkT>
inline bool launch_gen_tiled_pair_impl(
    const void* W0, float* Y0, int n0,
    const void* W1, float* Y1, int n1,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    const int n_tot = n0 + n1;
    if (!W0 || !Y0 || !W1 || !Y1 || !X_q8_1 || K <= 0 || n_tot <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (n0 & 15) != 0 || (n1 & 15) != 0) return false;
    const auto* p0 = static_cast<const ChunkT*>(W0);
    const auto* p1 = static_cast<const ChunkT*>(W1);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(p0, Y0, n0, p1, Y1, n1, xq, K, T);
    } else {
        detail::k_gen_tiled_intra_sk<KIND, MODE, ChunkT, 4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(p0, Y0, n0, p1, Y1, n1, xq, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tiled_pair_tc(
    int kind, const void* W0, float* Y0, int n0, const void* W1, float* Y1, int n1,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    switch (kind) {
    case kQ4K:   return launch_q4k_tiled_multi_tc(W0, Y0, n0, W1, Y1, n1, nullptr, nullptr, 0, nullptr, nullptr, 0, X_q8_1, K, T, s);
    case kQ3K:   return launch_gen_tiled_pair_impl<kQ3K, 0, Q3KTiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case kQ2K:   return launch_gen_tiled_pair_impl<kQ2K, 0, Q2KTiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case kIQ4XS: return launch_gen_tiled_pair_impl<kIQ4XS, 0, IQ4XSTiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    default:     return false;
    }
}

inline bool launch_r4_tiled_pair_tc(
    int mode, const void* W0, float* Y0, int n0, const void* W1, float* Y1, int n1,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    switch (mode) {
    case r4::R4_IQ3S_32:   return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ3S_32,   R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case r4::R4_IQ3XXS_32: return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ3XXS_32, R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case r4::R4_IQ2_32:    return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ2_32,    R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case r4::R4_IQ1_32:    return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ1_32,    R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case r4::R4_IQ2_16:    return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ2_16,    R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    case r4::R4_IQ1_16:    return launch_gen_tiled_pair_impl<kR4, r4::R4_IQ1_16,    R4TiledChunk>(W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    default:               return false;
    }
}

inline bool launch_r4_tiled_ffn_gu_tc(
    int mode, const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    switch (mode) {
    case r4::R4_IQ3S_32:   return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ3S_32,   R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case r4::R4_IQ3XXS_32: return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ3XXS_32, R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case r4::R4_IQ2_32:    return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ2_32,    R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case r4::R4_IQ1_32:    return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ1_32,    R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case r4::R4_IQ2_16:    return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ2_16,    R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case r4::R4_IQ1_16:    return launch_gen_tiled_ffn_gu_impl<kR4, r4::R4_IQ1_16,    R4TiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    default:               return false;
    }
}

inline bool launch_r4_tiled_gemv(
    int mode, const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    switch (mode) {
    case r4::R4_IQ3S_32:   return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ3S_32,   R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case r4::R4_IQ3XXS_32: return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ3XXS_32, R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case r4::R4_IQ2_32:    return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ2_32,    R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case r4::R4_IQ1_32:    return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ1_32,    R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case r4::R4_IQ2_16:    return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ2_16,    R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case r4::R4_IQ1_16:    return launch_gen_tiled_gemv_impl<kR4, r4::R4_IQ1_16,    R4TiledChunk>(W, X_q8_1, Y, K, N, T, s);
    default:               return false;
    }
}

template <typename DstT>
inline bool launch_dequant_tiled_any(
    int kind, const void* W, DstT* dst, int row0, int tile_n, int K, cudaStream_t s) {
    if (!W || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const int chunks = K >> 8;
    const int n_tiles = (tile_n + 15) >> 4;
    const unsigned blocks = static_cast<unsigned>((n_tiles * chunks + 3) / 4);
    switch (kind) {
    case kQ4K:
        detail::k_dequant_q4k_tiled<DstT><<<blocks, 128, 0, s>>>(static_cast<const Q4KTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kQ6K:
        detail::k_dequant_q6k_tiled<DstT><<<blocks, 128, 0, s>>>(static_cast<const Q6KTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kQ3K:
        detail::k_dequant_gen_tiled<kQ3K, 0, Q3KTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const Q3KTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kQ2K:
        detail::k_dequant_gen_tiled<kQ2K, 0, Q2KTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const Q2KTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ4XS:
        detail::k_dequant_gen_tiled<kIQ4XS, 0, IQ4XSTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ4XSTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ1M:
        detail::k_dequant_iq_tiled<kIQ1M, IQ1MTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ1MTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2XXS:
        detail::k_dequant_iq_tiled<kIQ2XXS, IQ2XXSTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ2XXSTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2XS:
        detail::k_dequant_iq_tiled<kIQ2XS, IQ2XSTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ2XSTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ2S:
        detail::k_dequant_iq_tiled<kIQ2S, IQ2STiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ2STiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ3XXS:
        detail::k_dequant_iq_tiled<kIQ3XXS, IQ3XXSTiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ3XXSTiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    case kIQ3S:
        detail::k_dequant_iq_tiled<kIQ3S, IQ3STiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const IQ3STiledChunk*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    default: return false;
    }
}

template <typename DstT>
inline bool launch_dequant_r4_tiled_any(
    int mode, const void* W, DstT* dst, int row0, int tile_n, int K, cudaStream_t s) {
    if (!W || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const int chunks = K >> 8;
    const int n_tiles = (tile_n + 15) >> 4;
    const unsigned blocks = static_cast<unsigned>((n_tiles * chunks + 3) / 4);
    switch (mode) {
    case r4::R4_IQ3S_32:   detail::k_dequant_gen_tiled<kR4, r4::R4_IQ3S_32,   R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    case r4::R4_IQ3XXS_32: detail::k_dequant_gen_tiled<kR4, r4::R4_IQ3XXS_32, R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    case r4::R4_IQ2_32:    detail::k_dequant_gen_tiled<kR4, r4::R4_IQ2_32,    R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    case r4::R4_IQ1_32:    detail::k_dequant_gen_tiled<kR4, r4::R4_IQ1_32,    R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    case r4::R4_IQ2_16:    detail::k_dequant_gen_tiled<kR4, r4::R4_IQ2_16,    R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    case r4::R4_IQ1_16:    detail::k_dequant_gen_tiled<kR4, r4::R4_IQ1_16,    R4TiledChunk, DstT><<<blocks, 128, 0, s>>>(static_cast<const R4TiledChunk*>(W), dst, row0, tile_n, K); return cudaGetLastError() == cudaSuccess;
    default: return false;
    }
}

inline bool launch_dequant_tiled_fp16(
    int kind, const void* W, __half* dst, int row0, int tile_n, int K, cudaStream_t s) {
    return launch_dequant_tiled_any<__half>(kind, W, dst, row0, tile_n, K, s);
}

inline bool launch_dequant_tiled_bf16(
    int kind, const void* W, __nv_bfloat16* dst, int row0, int tile_n, int K, cudaStream_t s) {
    return launch_dequant_tiled_any<__nv_bfloat16>(kind, W, dst, row0, tile_n, K, s);
}

inline bool launch_dequant_r4_tiled_fp16(
    int mode, const void* W, __half* dst, int row0, int tile_n, int K, cudaStream_t s) {
    return launch_dequant_r4_tiled_any<__half>(mode, W, dst, row0, tile_n, K, s);
}

inline bool launch_dequant_r4_tiled_bf16(
    int mode, const void* W, __nv_bfloat16* dst, int row0, int tile_n, int K, cudaStream_t s) {
    return launch_dequant_r4_tiled_any<__nv_bfloat16>(mode, W, dst, row0, tile_n, K, s);
}

inline bool launch_dequant_q4k_tiled_i8_rowscale(
    const void* W, int8_t* dst_i8, float* w_scale, int row0, int tile_n, int K, cudaStream_t s) {
    if (!W || !dst_i8 || !w_scale || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const unsigned n_tiles = static_cast<unsigned>((tile_n + 15) >> 4);
    detail::k_dequant_q4k_tiled_i8_rowscale<<<n_tiles, 256, 0, s>>>(
        static_cast<const Q4KTiledChunk*>(W), dst_i8, w_scale, row0, tile_n, K);
    return cudaGetLastError() == cudaSuccess;
}


inline bool launch_r4_tiled_hetero_pair_tc(
    int mode0, const void* W0, float* Y0, int n0,
    int mode1, const void* W1, float* Y1, int n1,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    if (mode0 == mode1) return launch_r4_tiled_pair_tc(mode0, W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
    const int n_tot = n0 + n1;
    if (!W0 || !Y0 || !W1 || !Y1 || !X_q8_1 || K <= 0 || n_tot <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (n0 & 15) != 0 || (n1 & 15) != 0) return false;
    if (mode0 < 0 || mode0 > r4::R4_IQ1_16 || mode1 < 0 || mode1 > r4::R4_IQ1_16) return false;
    const auto* p0 = static_cast<const R4TiledChunk*>(W0);
    const auto* p1 = static_cast<const R4TiledChunk*>(W1);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_r4_tiled_hetero_pair_intra_sk<4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(
            mode0, p0, Y0, n0, mode1, p1, Y1, n1, xq, K, T);
    } else {
        detail::k_r4_tiled_hetero_pair_intra_sk<4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
            mode0, p0, Y0, n0, mode1, p1, Y1, n1, xq, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_r4_tiled_ffn_gu_hetero_tc(
    int mode_g, const void* Wg, int mode_u, const void* Wu,
    const void* X_q8_1, void* Y_q8_1, int K, int N, int T, cudaStream_t s) {
    if (mode_g == mode_u) return launch_r4_tiled_ffn_gu_tc(mode_g, Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    if (!Wg || !Wu || !X_q8_1 || !Y_q8_1 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 31) != 0) return false;
    if (mode_g < 0 || mode_g > r4::R4_IQ1_16 || mode_u < 0 || mode_u > r4::R4_IQ1_16) return false;
    const auto* pg = static_cast<const R4TiledChunk*>(Wg);
    const auto* pu = static_cast<const R4TiledChunk*>(Wu);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(Y_q8_1);
    const unsigned gx32 = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        detail::k_r4_tiled_ffn_gu_hetero_q8_1<1><<<dim3(gx32, 1), 128, 0, s>>>(mode_g, pg, mode_u, pu, xq, yq, K, N, T);
    } else {
        detail::k_r4_tiled_ffn_gu_hetero_q8_1<2><<<dim3(gx32, gy16), 128, 0, s>>>(mode_g, pg, mode_u, pu, xq, yq, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace strata::glimmer::tiled86
