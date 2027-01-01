#pragma once
// engine/src/glimmer/glimmer_tiled_iq_sm86.cuh
// Clean-room MIT Zero-Overhead (+0.0 MiB VRAM) In-Place 16-Row MMA-Tiled
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S Kernels for NVIDIA Ampere (sm_86).
//
// Included INSIDE namespace strata::glimmer::tiled86 from glimmer_tiled_sm86.cuh
// after core structs (Q81Block, mma_s8_m16n8k16, mma_s8_m16n8k32, rd_u32_unaligned,
// stage_act_1s, store_f32x4_smem, etc.) are defined.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors

#ifndef GLIMMER_TILED_SM86_INCLUDED_IQ
#error "Include glimmer_tiled_sm86.cuh instead of glimmer_tiled_iq_sm86.cuh directly"
#endif

// ============================================================================
// 1. Exact +0.0 MiB 16-Row MMA-Tiled Structs (all 32B L2 sector multiples)
// ============================================================================
struct alignas(16) IQ1MTiledChunk {
    uint16_t d_f16[16];     //  32 B: pre-unpacked super-scale FP16 per row
    uint32_t sc_lo[16];     //  64 B: bits 0..31 of packed 48-bit 8x6b subblock scales
    uint16_t sc_hi[16];     //  32 B: bits 32..47 of packed 48-bit 8x6b subblock scales
    uint4    qs[32];        // 512 B: lane g*4+j -> {r0_qs[2j], r0_qs[2j+1], r1_qs[2j], r1_qs[2j+1]}
    uint2    qh[32];        // 256 B: lane g*4+j -> {r0_qh[2j,2j+1], r1_qh[2j,2j+1]}
};
static_assert(sizeof(IQ1MTiledChunk) == 896, "IQ1MTiledChunk must be 896 B == 16 * 56 B");

struct alignas(16) IQ2XXSTiledChunk {
    uint16_t d_f16[16];     //   32 B: raw FP16 d per row
    uint4    qs[2][32];     // 1024 B: half=0..1, lane g*4+k -> {r0_aux0, r0_aux1, r1_aux0, r1_aux1}
};
static_assert(sizeof(IQ2XXSTiledChunk) == 1056, "IQ2XXSTiledChunk must be 1056 B == 16 * 66 B");

struct alignas(16) IQ2XSTiledChunk {
    uint16_t d_f16[16];     //   32 B: raw FP16 d per row
    uint2    sc[16];        //  128 B: raw scales[0..7] per row
    uint4    qs[2][32];     // 1024 B: half=0..1, lane g*4+k -> {r0_q01, r0_q23, r1_q01, r1_q23}
};
static_assert(sizeof(IQ2XSTiledChunk) == 1184, "IQ2XSTiledChunk must be 1184 B == 16 * 74 B");

struct alignas(16) IQ2STiledChunk {
    uint16_t d_f16[16];     //   32 B: raw FP16 d per row
    uint2    qh[16];        //  128 B: raw qh[0..7] per row
    uint2    sc[16];        //  128 B: raw scales[0..7] per row
    uint4    qs[2][32];     // 1024 B: half=0..1, lane g*4+k -> {r0_qs4, r0_signs4, r1_qs4, r1_signs4}
};
static_assert(sizeof(IQ2STiledChunk) == 1312, "IQ2STiledChunk must be 1312 B == 16 * 82 B");

struct alignas(16) IQ3XXSTiledChunk {
    uint16_t d_f16[16];     //   32 B: raw FP16 d per row
    uint4    aux[2][16];    //  512 B: aux[half][r] = subblocks 4*half + 0..3
    uint4    qs[2][32];     // 1024 B: ZERO-SHUFFLE per-lane packed 4-subblock grid indices
};
static_assert(sizeof(IQ3XXSTiledChunk) == 1568, "IQ3XXSTiledChunk must be 1568 B == 16 * 98 B");

struct alignas(16) IQ3STiledChunk {
    uint16_t d_f16[16];     //   32 B: raw FP16 d per row
    uint32_t sc[16];        //   64 B: raw scales[0..3] per row
    uint2    qh[16];        //  128 B: raw qh[0..7] per row
    uint4    signs[2][16];  //  512 B: signs[half][r] = subblocks 4*half + 0..3
    uint4    qs[2][32];     // 1024 B: ZERO-SHUFFLE per-lane packed 4-subblock grid indices
};
static_assert(sizeof(IQ3STiledChunk) == 1760, "IQ3STiledChunk must be 1760 B == 16 * 110 B");

namespace detail {

// Zero-LUT parity sign helper (exact match to ksigns_iq2xs[0..127] in strata-quant-common.h).
__device__ __forceinline__ uint32_t ksigns_iq2xs_fast(uint32_t idx7) {
    const uint32_t v = idx7 & 127u;
    return v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
}

// L1-cached codebook lookups (all tables are static const __device__, NOT __constant__).
__device__ __forceinline__ uint32_t iq2xxs_grid_u32(uint32_t idx, int half_w) {
    return __ldg(reinterpret_cast<const uint32_t*>(&strata::nemochonk::iq::c_iq2xxs_grid[idx]) + half_w);
}

__device__ __forceinline__ uint32_t iq2xs_grid_u32(uint32_t idx, int half_w) {
    return __ldg(reinterpret_cast<const uint32_t*>(&strata::nemochonk::iq::c_iq2xs_grid[idx]) + half_w);
}

__device__ __forceinline__ uint32_t iq2s_grid_u32(uint32_t idx, int half_w) {
    return __ldg(reinterpret_cast<const uint32_t*>(&strata::nemochonk::iq::c_iq2s_grid[idx]) + half_w);
}

__device__ __forceinline__ uint32_t iq3xxs_grid_u32(uint32_t idx) {
    return __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[idx]);
}

__device__ __forceinline__ uint32_t iq3s_grid_u32(uint32_t idx) {
    return __ldg(&strata::nemochonk::iq::c_iq3s_grid[idx]);
}

__device__ __forceinline__ uint32_t iq1m_delta_x8_u32(uint32_t idx, int half_w, bool neg_delta) {
    const uint32_t g = __ldg(&strata::nemochonk::iq::dev::iq1s_grid_gpu[idx]);
    const uint32_t u = (half_w ? (g >> 4) : g) & 0x0F0F0F0Fu;
    // Value is (u - 1) * 8 + (neg ? -1 : +1) = u * 8 - (neg ? 9 : 7) in {-9,-7,-1,+1,+7,+9}.
    // Safe byte shift: u in {0, 1, 2} -> (u << 3) in {0, 8, 16} with zero cross-byte overflow.
    return __vsub4(u << 3, neg_delta ? 0x09090909u : 0x07070707u);
}

__device__ __forceinline__ uint16_t rd_u16_unaligned_iq(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// ============================================================================
// 2. Load-Time Lossless GPU Repackers (1 warp = 1 tile of 16 rows x 256 cols)
// ============================================================================
__global__ void __launch_bounds__(32) k_repack_iq1m_to_tiled(
    const uint8_t* __restrict__ src, IQ1MTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 56u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, j = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ1MTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 56u;
            const uint16_t k0 = rd_u16_unaligned_iq(blk + 48);
            const uint16_t k1 = rd_u16_unaligned_iq(blk + 50);
            const uint16_t k2 = rd_u16_unaligned_iq(blk + 52);
            const uint16_t k3 = rd_u16_unaligned_iq(blk + 54);
            const uint16_t su16 = static_cast<uint16_t>((k0 >> 12) | ((k1 >> 8) & 0x00F0u) |
                                                        ((k2 >> 4) & 0x0F00u) | (k3 & 0xF000u));
            const uint32_t s0 = k0 & 0x0FFFu, s1 = k1 & 0x0FFFu, s2 = k2 & 0x0FFFu, s3 = k3 & 0x0FFFu;
            out.d_f16[lane] = su16;
            out.sc_lo[lane] = s0 | (s1 << 12) | ((s2 & 0xFFu) << 24);
            out.sc_hi[lane] = static_cast<uint16_t>((s2 >> 8) | (s3 << 4));
        } else {
            out.d_f16[lane] = 0u;
            out.sc_lo[lane] = 0u;
            out.sc_hi[lane] = 0u;
        }
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 56u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 56u) : nullptr;
    uint4 qv;
    qv.x = p0 ? rd_u32_unaligned(p0 + 8 * j) : 0u;
    qv.y = p0 ? rd_u32_unaligned(p0 + 8 * j + 4) : 0u;
    qv.z = p1 ? rd_u32_unaligned(p1 + 8 * j) : 0u;
    qv.w = p1 ? rd_u32_unaligned(p1 + 8 * j + 4) : 0u;
    out.qs[lane] = qv;
    uint2 qhv;
    qhv.x = p0 ? rd_u32_unaligned(p0 + 32 + 4 * j) : 0u;
    qhv.y = p1 ? rd_u32_unaligned(p1 + 32 + 4 * j) : 0u;
    out.qh[lane] = qhv;
}

__global__ void __launch_bounds__(32) k_repack_iq2xxs_to_tiled(
    const uint8_t* __restrict__ src, IQ2XXSTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 66u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, k = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ2XXSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        out.d_f16[lane] = (r < n_out)
            ? rd_u16_unaligned_iq(src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 66u)
            : 0u;
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 66u + 2u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 66u + 2u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int b = half * 4 + k;
        uint4 v;
        v.x = p0 ? rd_u32_unaligned(p0 + b * 8) : 0u;
        v.y = p0 ? rd_u32_unaligned(p0 + b * 8 + 4) : 0u;
        v.z = p1 ? rd_u32_unaligned(p1 + b * 8) : 0u;
        v.w = p1 ? rd_u32_unaligned(p1 + b * 8 + 4) : 0u;
        out.qs[half][lane] = v;
    }
}

__global__ void __launch_bounds__(32) k_repack_iq2xs_to_tiled(
    const uint8_t* __restrict__ src, IQ2XSTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 74u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, k = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ2XSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 74u;
            out.d_f16[lane] = rd_u16_unaligned_iq(blk);
            out.sc[lane] = make_uint2(rd_u32_unaligned(blk + 66), rd_u32_unaligned(blk + 70));
        } else {
            out.d_f16[lane] = 0u;
            out.sc[lane] = make_uint2(0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 74u + 2u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 74u + 2u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int b = half * 4 + k;
        uint4 v;
        v.x = p0 ? rd_u32_unaligned(p0 + b * 8) : 0u;
        v.y = p0 ? rd_u32_unaligned(p0 + b * 8 + 4) : 0u;
        v.z = p1 ? rd_u32_unaligned(p1 + b * 8) : 0u;
        v.w = p1 ? rd_u32_unaligned(p1 + b * 8 + 4) : 0u;
        out.qs[half][lane] = v;
    }
}

__global__ void __launch_bounds__(32) k_repack_iq2s_to_tiled(
    const uint8_t* __restrict__ src, IQ2STiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 82u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, k = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ2STiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 82u;
            out.d_f16[lane] = rd_u16_unaligned_iq(blk);
            out.qh[lane] = make_uint2(rd_u32_unaligned(blk + 66), rd_u32_unaligned(blk + 70));
            out.sc[lane] = make_uint2(rd_u32_unaligned(blk + 74), rd_u32_unaligned(blk + 78));
        } else {
            out.d_f16[lane] = 0u;
            out.qh[lane] = make_uint2(0u, 0u);
            out.sc[lane] = make_uint2(0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 82u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 82u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int b = half * 4 + k;
        uint4 v;
        v.x = p0 ? rd_u32_unaligned(p0 + 2 + b * 4) : 0u;
        v.y = p0 ? rd_u32_unaligned(p0 + 34 + b * 4) : 0u;
        v.z = p1 ? rd_u32_unaligned(p1 + 2 + b * 4) : 0u;
        v.w = p1 ? rd_u32_unaligned(p1 + 34 + b * 4) : 0u;
        out.qs[half][lane] = v;
    }
}

__device__ __forceinline__ uint32_t pack4_iq3_qs(const uint8_t* p, int b0, int col_off) {
    if (!p) return 0u;
    return static_cast<uint32_t>(p[8 * (b0 + 0) + col_off]) |
           (static_cast<uint32_t>(p[8 * (b0 + 1) + col_off]) << 8) |
           (static_cast<uint32_t>(p[8 * (b0 + 2) + col_off]) << 16) |
           (static_cast<uint32_t>(p[8 * (b0 + 3) + col_off]) << 24);
}

__global__ void __launch_bounds__(32) k_repack_iq3xxs_to_tiled(
    const uint8_t* __restrict__ src, IQ3XXSTiledChunk* __restrict__ dst,
    int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const size_t rbytes = static_cast<size_t>(chunks) * 98u;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles || chunk >= chunks) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;

    IQ3XXSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 98u;
            out.d_f16[lane] = rd_u16_unaligned_iq(blk);
            out.aux[0][lane] = make_uint4(rd_u32_unaligned(blk + 66), rd_u32_unaligned(blk + 70),
                                          rd_u32_unaligned(blk + 74), rd_u32_unaligned(blk + 78));
            out.aux[1][lane] = make_uint4(rd_u32_unaligned(blk + 82), rd_u32_unaligned(blk + 86),
                                          rd_u32_unaligned(blk + 90), rd_u32_unaligned(blk + 94));
        } else {
            out.d_f16[lane] = 0u;
            out.aux[0][lane] = make_uint4(0u, 0u, 0u, 0u);
            out.aux[1][lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 98u + 2u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 98u + 2u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int b0 = 4 * half;
        uint4 v;
        v.x = pack4_iq3_qs(p0, b0, tig);
        v.y = pack4_iq3_qs(p0, b0, 4 + tig);
        v.z = pack4_iq3_qs(p1, b0, tig);
        v.w = pack4_iq3_qs(p1, b0, 4 + tig);
        out.qs[half][lane] = v;
    }
}

__global__ void __launch_bounds__(32) k_repack_iq3s_to_tiled(
    const uint8_t* __restrict__ src, IQ3STiledChunk* __restrict__ dst,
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

    IQ3STiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];
    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* blk = src + static_cast<size_t>(r) * rbytes + static_cast<size_t>(chunk) * 110u;
            out.d_f16[lane] = rd_u16_unaligned_iq(blk);
            out.sc[lane] = rd_u32_unaligned(blk + 106);
            out.qh[lane] = make_uint2(rd_u32_unaligned(blk + 66), rd_u32_unaligned(blk + 70));
            out.signs[0][lane] = make_uint4(rd_u32_unaligned(blk + 74), rd_u32_unaligned(blk + 78),
                                            rd_u32_unaligned(blk + 82), rd_u32_unaligned(blk + 86));
            out.signs[1][lane] = make_uint4(rd_u32_unaligned(blk + 90), rd_u32_unaligned(blk + 94),
                                            rd_u32_unaligned(blk + 98), rd_u32_unaligned(blk + 102));
        } else {
            out.d_f16[lane] = 0u;
            out.sc[lane] = 0u;
            out.qh[lane] = make_uint2(0u, 0u);
            out.signs[0][lane] = make_uint4(0u, 0u, 0u, 0u);
            out.signs[1][lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint8_t* p0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * rbytes + static_cast<size_t>(chunk) * 110u + 2u) : nullptr;
    const uint8_t* p1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * rbytes + static_cast<size_t>(chunk) * 110u + 2u) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int b0 = 4 * half;
        uint4 v;
        v.x = pack4_iq3_qs(p0, b0, tig);
        v.y = pack4_iq3_qs(p0, b0, 4 + tig);
        v.z = pack4_iq3_qs(p1, b0, tig);
        v.w = pack4_iq3_qs(p1, b0, 4 + tig);
        out.qs[half][lane] = v;
    }
}

// ============================================================================
// 3. Stage 2 Core MMA Chunk Helpers (0 B weight SMEM, 0 B codebook SMEM)
// ============================================================================
template <int NTILES>
__device__ __forceinline__ void iq1m_tiled_chunk_mma(
    const IQ1MTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
    const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
    const uint64_t sc0 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g])) << 32);
    const uint64_t sc1 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g + 8])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g + 8])) << 32);
    const uint4 q_my = __ldg(&wc.qs[lane]);
    const uint2 qh_my = __ldg(&wc.qh[lane]);
    const int l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t dmask = l_lo ? 0x80u : 0x08u;
    const uint32_t qh_sh = (l_lo & 1) ? 4u : 8u;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int src_l = (g << 2) | j;
        const uint32_t q0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
        const uint32_t q0_1 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
        const uint32_t q1_0 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
        const uint32_t q1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
        const uint32_t h0_pair = __shfl_sync(0xFFFFFFFFu, qh_my.x, src_l);
        const uint32_t h1_pair = __shfl_sync(0xFFFFFFFFu, qh_my.y, src_l);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b = 2 * j + s;
            const uint32_t q0 = s ? q0_1 : q0_0;
            const uint32_t q1 = s ? q1_1 : q1_0;
            const uint32_t h0 = (s ? (h0_pair >> 16) : h0_pair) & 0xFFFFu;
            const uint32_t h1 = (s ? (h1_pair >> 16) : h1_pair) & 0xFFFFu;
            const uint32_t v0 = static_cast<uint32_t>((sc0 >> (6 * b)) & 63u);
            const uint32_t v1 = static_cast<uint32_t>((sc1 >> (6 * b)) & 63u);
            const int32_t s0_0 = static_cast<int32_t>(2u * (v0 & 7u) + 1u);
            const int32_t s0_1 = static_cast<int32_t>(2u * ((v0 >> 3) & 7u) + 1u);
            const int32_t s1_0 = static_cast<int32_t>(2u * (v1 & 7u) + 1u);
            const int32_t s1_1 = static_cast<int32_t>(2u * ((v1 >> 3) & 7u) + 1u);

            const uint32_t qhb0_0 = h0 & 0xFFu, qhb0_1 = h0 >> 8;
            const uint32_t qhb1_0 = h1 & 0xFFu, qhb1_1 = h1 >> 8;
            const uint32_t a0_0 = iq1m_delta_x8_u32(((q0 >> (8 * l_lo)) & 0xFFu) | ((qhb0_0 << qh_sh) & 0x700u),
                                                    half_w, (qhb0_0 & dmask) != 0u);
            const uint32_t a1_0 = iq1m_delta_x8_u32(((q1 >> (8 * l_lo)) & 0xFFu) | ((qhb1_0 << qh_sh) & 0x700u),
                                                    half_w, (qhb1_0 & dmask) != 0u);
            const uint32_t a0_1 = iq1m_delta_x8_u32(((q0 >> (8 * l_hi)) & 0xFFu) | ((qhb0_1 << qh_sh) & 0x700u),
                                                    half_w, (qhb0_1 & dmask) != 0u);
            const uint32_t a1_1 = iq1m_delta_x8_u32(((q1 >> (8 * l_hi)) & 0xFFu) | ((qhb1_1 << qh_sh) & 0x700u),
                                                    half_w, (qhb1_1 & dmask) != 0u);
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
                acc[nt][0] = fmaf(d0_s * dx0, tc16_i32_to_f32(s0_0 * dm0[0] + s0_1 * dm1[0]), acc[nt][0]);
                acc[nt][1] = fmaf(d0_s * dx1, tc16_i32_to_f32(s0_0 * dm0[1] + s0_1 * dm1[1]), acc[nt][1]);
                acc[nt][2] = fmaf(d1_s * dx0, tc16_i32_to_f32(s1_0 * dm0[2] + s1_1 * dm1[2]), acc[nt][2]);
                acc[nt][3] = fmaf(d1_s * dx1, tc16_i32_to_f32(s1_0 * dm0[3] + s1_1 * dm1[3]), acc[nt][3]);
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq2xxs_tiled_chunk_mma(
    const IQ2XXSTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
    const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
    const int l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 q_my = __ldg(&wc.qs[half][lane]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = half * 4 + k;
            const int src_l = (g << 2) | k;
            const uint32_t aux0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
            const uint32_t aux1_0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
            const uint32_t aux0_1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
            const uint32_t aux1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
            const float dw0 = d0_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_0 >> 28)));
            const float dw1 = d1_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_1 >> 28)));
            const uint32_t s0l = ksigns_iq2xs_fast(aux1_0 >> (7 * l_lo));
            const uint32_t a0 = apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_lo)) & 0xFFu, half_w),
                                                half_w ? (s0l >> 4) : (s0l & 0xFu));
            const uint32_t s0h = ksigns_iq2xs_fast(aux1_0 >> (7 * l_hi));
            const uint32_t a2 = apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_hi)) & 0xFFu, half_w),
                                                half_w ? (s0h >> 4) : (s0h & 0xFu));
            const uint32_t s1l = ksigns_iq2xs_fast(aux1_1 >> (7 * l_lo));
            const uint32_t a1 = apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_lo)) & 0xFFu, half_w),
                                                half_w ? (s1l >> 4) : (s1l & 0xFu));
            const uint32_t s1h = ksigns_iq2xs_fast(aux1_1 >> (7 * l_hi));
            const uint32_t a3 = apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_hi)) & 0xFFu, half_w),
                                                half_w ? (s1h >> 4) : (s1h & 0xFu));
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
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq2xs_tiled_chunk_mma(
    const IQ2XSTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
    const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
    const int l_lo = tig >> 1, half_w = tig & 1;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 q_my = __ldg(&wc.qs[half][lane]);
        const uint32_t sc0_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.sc[g]) + half);
        const uint32_t sc1_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.sc[g + 8]) + half);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = half * 4 + k;
            const int src_l = (g << 2) | k;
            const uint32_t q0_01 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
            const uint32_t q0_23 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
            const uint32_t q1_01 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
            const uint32_t q1_23 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
            const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu;
            const uint32_t scb1 = (sc1_w >> (8 * k)) & 0xFFu;
            const uint32_t q0_0 = (l_lo ? (q0_01 >> 16) : q0_01) & 0xFFFFu;
            const uint32_t q1_0 = (l_lo ? (q1_01 >> 16) : q1_01) & 0xFFFFu;
            const uint32_t q0_1 = (l_lo ? (q0_23 >> 16) : q0_23) & 0xFFFFu;
            const uint32_t q1_1 = (l_lo ? (q1_23 >> 16) : q1_23) & 0xFFFFu;
            const int32_t s0_0 = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
            const int32_t s0_1 = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
            const int32_t s1_0 = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
            const int32_t s1_1 = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);

            const uint32_t sg0_0 = ksigns_iq2xs_fast(q0_0 >> 9);
            const uint32_t sg1_0 = ksigns_iq2xs_fast(q1_0 >> 9);
            const uint32_t sg0_1 = ksigns_iq2xs_fast(q0_1 >> 9);
            const uint32_t sg1_1 = ksigns_iq2xs_fast(q1_1 >> 9);
            const uint32_t a0_0 = apply_sign_nib4(iq2xs_grid_u32(q0_0 & 511u, half_w), half_w ? (sg0_0 >> 4) : (sg0_0 & 0xFu));
            const uint32_t a1_0 = apply_sign_nib4(iq2xs_grid_u32(q1_0 & 511u, half_w), half_w ? (sg1_0 >> 4) : (sg1_0 & 0xFu));
            const uint32_t a0_1 = apply_sign_nib4(iq2xs_grid_u32(q0_1 & 511u, half_w), half_w ? (sg0_1 >> 4) : (sg0_1 & 0xFu));
            const uint32_t a1_1 = apply_sign_nib4(iq2xs_grid_u32(q1_1 & 511u, half_w), half_w ? (sg1_1 >> 4) : (sg1_1 & 0xFu));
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
                acc[nt][0] = fmaf(d0_s * dx0, tc16_i32_to_f32(s0_0 * dm0[0] + s0_1 * dm1[0]), acc[nt][0]);
                acc[nt][1] = fmaf(d0_s * dx1, tc16_i32_to_f32(s0_0 * dm0[1] + s0_1 * dm1[1]), acc[nt][1]);
                acc[nt][2] = fmaf(d1_s * dx0, tc16_i32_to_f32(s1_0 * dm0[2] + s1_1 * dm1[2]), acc[nt][2]);
                acc[nt][3] = fmaf(d1_s * dx1, tc16_i32_to_f32(s1_0 * dm0[3] + s1_1 * dm1[3]), acc[nt][3]);
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq2s_tiled_chunk_mma(
    const IQ2STiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
    const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
    const int l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 q_my = __ldg(&wc.qs[half][lane]);
        const uint32_t qh0_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.qh[g]) + half);
        const uint32_t qh1_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.qh[g + 8]) + half);
        const uint32_t sc0_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.sc[g]) + half);
        const uint32_t sc1_w = __ldg(reinterpret_cast<const uint32_t*>(&wc.sc[g + 8]) + half);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = half * 4 + k;
            const int src_l = (g << 2) | k;
            const uint32_t qs0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
            const uint32_t sg0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
            const uint32_t qs1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
            const uint32_t sg1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
            const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu;
            const uint32_t qh1 = (qh1_w >> (8 * k)) & 0xFFu;
            const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu;
            const uint32_t scb1 = (sc1_w >> (8 * k)) & 0xFFu;
            const int32_t s0_0 = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
            const int32_t s0_1 = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
            const int32_t s1_0 = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
            const int32_t s1_1 = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);

            const uint32_t i0_0 = ((qs0 >> (8 * l_lo)) & 0xFFu) | (((qh0 >> (2 * l_lo)) & 3u) << 8);
            const uint32_t i1_0 = ((qs1 >> (8 * l_lo)) & 0xFFu) | (((qh1 >> (2 * l_lo)) & 3u) << 8);
            const uint32_t sb0_0 = (sg0 >> (8 * l_lo)) & 0xFFu;
            const uint32_t sb1_0 = (sg1 >> (8 * l_lo)) & 0xFFu;
            const uint32_t a0_0 = apply_sign_nib4(iq2s_grid_u32(i0_0, half_w), half_w ? (sb0_0 >> 4) : (sb0_0 & 0xFu));
            const uint32_t a1_0 = apply_sign_nib4(iq2s_grid_u32(i1_0, half_w), half_w ? (sb1_0 >> 4) : (sb1_0 & 0xFu));

            const uint32_t i0_1 = ((qs0 >> (8 * l_hi)) & 0xFFu) | (((qh0 >> (2 * l_hi)) & 3u) << 8);
            const uint32_t i1_1 = ((qs1 >> (8 * l_hi)) & 0xFFu) | (((qh1 >> (2 * l_hi)) & 3u) << 8);
            const uint32_t sb0_1 = (sg0 >> (8 * l_hi)) & 0xFFu;
            const uint32_t sb1_1 = (sg1 >> (8 * l_hi)) & 0xFFu;
            const uint32_t a0_1 = apply_sign_nib4(iq2s_grid_u32(i0_1, half_w), half_w ? (sb0_1 >> 4) : (sb0_1 & 0xFu));
            const uint32_t a1_1 = apply_sign_nib4(iq2s_grid_u32(i1_1, half_w), half_w ? (sb1_1 >> 4) : (sb1_1 & 0xFu));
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
                acc[nt][0] = fmaf(d0_s * dx0, tc16_i32_to_f32(s0_0 * dm0[0] + s0_1 * dm1[0]), acc[nt][0]);
                acc[nt][1] = fmaf(d0_s * dx1, tc16_i32_to_f32(s0_0 * dm0[1] + s0_1 * dm1[1]), acc[nt][1]);
                acc[nt][2] = fmaf(d1_s * dx0, tc16_i32_to_f32(s1_0 * dm0[2] + s1_1 * dm1[2]), acc[nt][2]);
                acc[nt][3] = fmaf(d1_s * dx1, tc16_i32_to_f32(s1_0 * dm0[3] + s1_1 * dm1[3]), acc[nt][3]);
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

// ZERO-SHUFFLE IQ3_XXS MMA chunk helper
template <int NTILES>
__device__ __forceinline__ void iq3xxs_tiled_chunk_mma(
    const IQ3XXSTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
    const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
    const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 qv = __ldg(&wc.qs[half][lane]);
        const uint4 a0v = __ldg(&wc.aux[half][g]);
        const uint4 a1v = __ldg(&wc.aux[half][g + 8]);
        const uint32_t aux0_arr[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
        const uint32_t aux1_arr[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = half * 4 + k;
            const uint32_t aux0 = aux0_arr[k], aux1 = aux1_arr[k];
            const float dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux0 >> 28) + 1u));
            const float dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux1 >> 28) + 1u));
            const uint32_t sh = static_cast<uint32_t>(8 * k);
            const uint32_t a0 = apply_sign_nib4(iq3xxs_grid_u32((qv.x >> sh) & 0xFFu),
                                                ksigns_iq2xs_fast(aux0 >> (7 * p_lo)) >> s_sh);
            const uint32_t a2 = apply_sign_nib4(iq3xxs_grid_u32((qv.y >> sh) & 0xFFu),
                                                ksigns_iq2xs_fast(aux0 >> (7 * (2 + p_lo))) >> s_sh);
            const uint32_t a1 = apply_sign_nib4(iq3xxs_grid_u32((qv.z >> sh) & 0xFFu),
                                                ksigns_iq2xs_fast(aux1 >> (7 * p_lo)) >> s_sh);
            const uint32_t a3 = apply_sign_nib4(iq3xxs_grid_u32((qv.w >> sh) & 0xFFu),
                                                ksigns_iq2xs_fast(aux1 >> (7 * (2 + p_lo))) >> s_sh);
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
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

// ZERO-SHUFFLE IQ3_S MMA chunk helper
template <int NTILES>
__device__ __forceinline__ void iq3s_tiled_chunk_mma(
    const IQ3STiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const uint32_t sc0_w = __ldg(&wc.sc[g]), sc1_w = __ldg(&wc.sc[g + 8]);
    const uint2 qh0_v = __ldg(&wc.qh[g]), qh1_v = __ldg(&wc.qh[g + 8]);
    const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 qv = __ldg(&wc.qs[half][lane]);
        const uint4 sg0_v = __ldg(&wc.signs[half][g]);
        const uint4 sg1_v = __ldg(&wc.signs[half][g + 8]);
        const uint32_t sg0_arr[4] = {sg0_v.x, sg0_v.y, sg0_v.z, sg0_v.w};
        const uint32_t sg1_arr[4] = {sg1_v.x, sg1_v.y, sg1_v.z, sg1_v.w};
        const uint32_t qh0_w = half ? qh0_v.y : qh0_v.x;
        const uint32_t qh1_w = half ? qh1_v.y : qh1_v.x;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = half * 4 + k;
            const float dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(1u + 2u * ((sc0_w >> (4 * b)) & 0xFu)));
            const float dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(1u + 2u * ((sc1_w >> (4 * b)) & 0xFu)));
            const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu;
            const uint32_t qh1 = (qh1_w >> (8 * k)) & 0xFFu;
            const uint32_t s0 = sg0_arr[k], s1 = sg1_arr[k];
            const uint32_t sh = static_cast<uint32_t>(8 * k);
            const uint32_t a0 = apply_sign_nib4(iq3s_grid_u32(((qv.x >> sh) & 0xFFu) | (((qh0 >> tig) & 1u) << 8)),
                                                (s0 >> (8 * p_lo + s_sh)) & 0xFu);
            const uint32_t a2 = apply_sign_nib4(iq3s_grid_u32(((qv.y >> sh) & 0xFFu) | (((qh0 >> (4 + tig)) & 1u) << 8)),
                                                (s0 >> (8 * (2 + p_lo) + s_sh)) & 0xFu);
            const uint32_t a1 = apply_sign_nib4(iq3s_grid_u32(((qv.z >> sh) & 0xFFu) | (((qh1 >> tig) & 1u) << 8)),
                                                (s1 >> (8 * p_lo + s_sh)) & 0xFu);
            const uint32_t a3 = apply_sign_nib4(iq3s_grid_u32(((qv.w >> sh) & 0xFFu) | (((qh1 >> (4 + tig)) & 1u) << 8)),
                                                (s1 >> (8 * (2 + p_lo) + s_sh)) & 0xFu);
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
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

// Compile-time specialized helper for zero-overhead IQ* MMA chunks.
template <int KIND, int NTILES>
__device__ __forceinline__ void iq_tiled_chunk_mma_static(
    const void* w_ptr,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int chunk, int lane, int g, int tig) {
    if constexpr (KIND == kIQ1M) {
        iq1m_tiled_chunk_mma<NTILES>(static_cast<const IQ1MTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ2XXS) {
        iq2xxs_tiled_chunk_mma<NTILES>(static_cast<const IQ2XXSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ2XS) {
        iq2xs_tiled_chunk_mma<NTILES>(static_cast<const IQ2XSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ2S) {
        iq2s_tiled_chunk_mma<NTILES>(static_cast<const IQ2STiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ3XXS) {
        iq3xxs_tiled_chunk_mma<NTILES>(static_cast<const IQ3XXSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ3S) {
        iq3s_tiled_chunk_mma<NTILES>(static_cast<const IQ3STiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
    }
}

// Warp-uniform runtime dispatcher for heterogeneous fused IQ* kernels (0 divergence within warp).
template <int NTILES>
__device__ __forceinline__ void iq_tiled_chunk_mma_dyn(
    int kind, const void* w_ptr,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int chunk, int lane, int g, int tig) {
    switch (kind) {
    case kIQ1M:
        iq1m_tiled_chunk_mma<NTILES>(static_cast<const IQ1MTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    case kIQ2XXS:
        iq2xxs_tiled_chunk_mma<NTILES>(static_cast<const IQ2XXSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    case kIQ2XS:
        iq2xs_tiled_chunk_mma<NTILES>(static_cast<const IQ2XSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    case kIQ2S:
        iq2s_tiled_chunk_mma<NTILES>(static_cast<const IQ2STiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    case kIQ3XXS:
        iq3xxs_tiled_chunk_mma<NTILES>(static_cast<const IQ3XXSTiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    case kIQ3S:
        iq3s_tiled_chunk_mma<NTILES>(static_cast<const IQ3STiledChunk*>(w_ptr)[chunk], sxq, sdx, acc, lane, g, tig);
        break;
    default:
        break;
    }
}

// ============================================================================
// 4. T=1..3 DP4A GEMV on all 6 IQ* Zero-Overhead Tiled Formats
// ============================================================================
template <int KIND, typename ChunkT, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) k_iq_tiled_gemv_t1(
    const ChunkT* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int chunks = n_in >> 8;
    const ChunkT* w_tile = weights + static_cast<size_t>(tile) * chunks;
    const int l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = warp; chunk < chunks; chunk += NW_K) {
        const ChunkT& wc = w_tile[chunk];
        if constexpr (KIND == kIQ1M) {
            const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
            const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
            const uint64_t sc0 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g])) << 32);
            const uint64_t sc1 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g + 8])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g + 8])) << 32);
            const uint4 q_my = __ldg(&wc.qs[lane]);
            const uint2 qh_my = __ldg(&wc.qh[lane]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int src_l = (g << 2) | j;
                const uint32_t q0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                const uint32_t q0_1 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                const uint32_t q1_0 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                const uint32_t q1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                const uint32_t h0_pair = __shfl_sync(0xFFFFFFFFu, qh_my.x, src_l);
                const uint32_t h1_pair = __shfl_sync(0xFFFFFFFFu, qh_my.y, src_l);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int b = 2 * j + s;
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));

                    const uint32_t q0 = s ? q0_1 : q0_0, q1 = s ? q1_1 : q1_0;
                    const uint32_t h0 = (s ? (h0_pair >> 16) : h0_pair) & 0xFFFFu;
                    const uint32_t h1 = (s ? (h1_pair >> 16) : h1_pair) & 0xFFFFu;
                    const uint32_t v0 = static_cast<uint32_t>((sc0 >> (6 * b)) & 63u);
                    const uint32_t v1 = static_cast<uint32_t>((sc1 >> (6 * b)) & 63u);
                    const uint32_t s0_0 = 2u * (v0 & 7u) + 1u, s0_1 = 2u * ((v0 >> 3) & 7u) + 1u;
                    const uint32_t s1_0 = 2u * (v1 & 7u) + 1u, s1_1 = 2u * ((v1 >> 3) & 7u) + 1u;
                    const uint32_t qhb0_0 = h0 & 0xFFu, qhb0_1 = h0 >> 8;
                    const uint32_t qhb1_0 = h1 & 0xFFu, qhb1_1 = h1 >> 8;
                    const uint32_t dmask = l_lo ? 0x80u : 0x08u;
                    const uint32_t qh_sh = (l_lo & 1) ? 4u : 8u;
                    const uint32_t i0_0 = ((q0 >> (8 * l_lo)) & 0xFFu) | ((qhb0_0 << qh_sh) & 0x700u);
                    const uint32_t i1_0 = ((q1 >> (8 * l_lo)) & 0xFFu) | ((qhb1_0 << qh_sh) & 0x700u);
                    const uint32_t i0_1 = ((q0 >> (8 * l_hi)) & 0xFFu) | ((qhb0_1 << qh_sh) & 0x700u);
                    const uint32_t i1_1 = ((q1 >> (8 * l_hi)) & 0xFFu) | ((qhb1_1 << qh_sh) & 0x700u);
                    const uint32_t a0 = iq1m_delta_x8_u32(i0_0, half_w, (qhb0_0 & dmask) != 0u);
                    const uint32_t a1 = iq1m_delta_x8_u32(i1_0, half_w, (qhb1_0 & dmask) != 0u);
                    const uint32_t a2 = iq1m_delta_x8_u32(i0_1, half_w, (qhb0_1 & dmask) != 0u);
                    const uint32_t a3 = iq1m_delta_x8_u32(i1_1, half_w, (qhb1_1 & dmask) != 0u);
                    const int dp0 = static_cast<int>(s0_0) * tc16_dp4a(static_cast<int>(a0), x0, 0) +
                                    static_cast<int>(s0_1) * tc16_dp4a(static_cast<int>(a2), x1, 0);
                    const int dp1 = static_cast<int>(s1_0) * tc16_dp4a(static_cast<int>(a1), x0, 0) +
                                    static_cast<int>(s1_1) * tc16_dp4a(static_cast<int>(a3), x1, 0);
                    acc0 = fmaf(d0_s * dx, static_cast<float>(dp0), acc0);
                    acc1 = fmaf(d1_s * dx, static_cast<float>(dp1), acc1);
                }
            }
        } else if constexpr (KIND == kIQ2XXS) {
            const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
            const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 q_my = __ldg(&wc.qs[half][lane]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = half * 4 + k, src_l = (g << 2) | k;
                    const uint32_t aux0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t aux1_0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t aux0_1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t aux1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const float dw0 = d0_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_0 >> 28)));
                    const float dw1 = d1_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_1 >> 28)));
                    const uint32_t s0l = ksigns_iq2xs_fast(aux1_0 >> (7 * l_lo)), s0h = ksigns_iq2xs_fast(aux1_0 >> (7 * l_hi));
                    const uint32_t s1l = ksigns_iq2xs_fast(aux1_1 >> (7 * l_lo)), s1h = ksigns_iq2xs_fast(aux1_1 >> (7 * l_hi));
                    const uint32_t a0 = apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_lo)) & 0xFFu, half_w), half_w ? (s0l >> 4) : (s0l & 0xFu));
                    const uint32_t a2 = apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_hi)) & 0xFFu, half_w), half_w ? (s0h >> 4) : (s0h & 0xFu));
                    const uint32_t a1 = apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_lo)) & 0xFFu, half_w), half_w ? (s1l >> 4) : (s1l & 0xFu));
                    const uint32_t a3 = apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_hi)) & 0xFFu, half_w), half_w ? (s1h >> 4) : (s1h & 0xFu));
                    acc0 = fmaf(dw0 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a2), x1, tc16_dp4a(static_cast<int>(a0), x0, 0))), acc0);
                    acc1 = fmaf(dw1 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a3), x1, tc16_dp4a(static_cast<int>(a1), x0, 0))), acc1);
                }
            }
        } else if constexpr (KIND == kIQ2XS) {
            const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
            const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
            const uint2 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 q_my = __ldg(&wc.qs[half][lane]);
                const uint32_t sc0_w = half ? sc0_v.y : sc0_v.x, sc1_w = half ? sc1_v.y : sc1_v.x;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = half * 4 + k, src_l = (g << 2) | k;
                    const uint32_t q0_01 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t q0_23 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t q1_01 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t q1_23 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const uint32_t q0_0 = (l_lo ? (q0_01 >> 16) : q0_01) & 0xFFFFu;
                    const uint32_t q1_0 = (l_lo ? (q1_01 >> 16) : q1_01) & 0xFFFFu;
                    const uint32_t q0_1 = (l_lo ? (q0_23 >> 16) : q0_23) & 0xFFFFu;
                    const uint32_t q1_1 = (l_lo ? (q1_23 >> 16) : q1_23) & 0xFFFFu;
                    const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu, scb1 = (sc1_w >> (8 * k)) & 0xFFu;
                    const int s0_0 = static_cast<int>(2u * (scb0 & 0xFu) + 1u), s0_1 = static_cast<int>(2u * (scb0 >> 4) + 1u);
                    const int s1_0 = static_cast<int>(2u * (scb1 & 0xFu) + 1u), s1_1 = static_cast<int>(2u * (scb1 >> 4) + 1u);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const uint32_t sg0_0 = ksigns_iq2xs_fast(q0_0 >> 9), sg1_0 = ksigns_iq2xs_fast(q1_0 >> 9);
                    const uint32_t sg0_1 = ksigns_iq2xs_fast(q0_1 >> 9), sg1_1 = ksigns_iq2xs_fast(q1_1 >> 9);
                    const uint32_t a0_0 = apply_sign_nib4(iq2xs_grid_u32(q0_0 & 511u, half_w), half_w ? (sg0_0 >> 4) : (sg0_0 & 0xFu));
                    const uint32_t a1_0 = apply_sign_nib4(iq2xs_grid_u32(q1_0 & 511u, half_w), half_w ? (sg1_0 >> 4) : (sg1_0 & 0xFu));
                    const uint32_t a0_1 = apply_sign_nib4(iq2xs_grid_u32(q0_1 & 511u, half_w), half_w ? (sg0_1 >> 4) : (sg0_1 & 0xFu));
                    const uint32_t a1_1 = apply_sign_nib4(iq2xs_grid_u32(q1_1 & 511u, half_w), half_w ? (sg1_1 >> 4) : (sg1_1 & 0xFu));
                    acc0 = fmaf(d0_s * dx, static_cast<float>(s0_0 * tc16_dp4a(static_cast<int>(a0_0), x0, 0) + s0_1 * tc16_dp4a(static_cast<int>(a0_1), x1, 0)), acc0);
                    acc1 = fmaf(d1_s * dx, static_cast<float>(s1_0 * tc16_dp4a(static_cast<int>(a1_0), x0, 0) + s1_1 * tc16_dp4a(static_cast<int>(a1_1), x1, 0)), acc1);
                }
            }
        } else if constexpr (KIND == kIQ2S) {
            const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
            const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
            const uint2 qh0_v = __ldg(&wc.qh[g]), qh1_v = __ldg(&wc.qh[g + 8]);
            const uint2 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 q_my = __ldg(&wc.qs[half][lane]);
                const uint32_t qh0_w = half ? qh0_v.y : qh0_v.x, qh1_w = half ? qh1_v.y : qh1_v.x;
                const uint32_t sc0_w = half ? sc0_v.y : sc0_v.x, sc1_w = half ? sc1_v.y : sc1_v.x;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = half * 4 + k, src_l = (g << 2) | k;
                    const uint32_t qs0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t sg0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t qs1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t sg1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu, qh1 = (qh1_w >> (8 * k)) & 0xFFu;
                    const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu, scb1 = (sc1_w >> (8 * k)) & 0xFFu;
                    const int s0_0 = static_cast<int>(2u * (scb0 & 0xFu) + 1u), s0_1 = static_cast<int>(2u * (scb0 >> 4) + 1u);
                    const int s1_0 = static_cast<int>(2u * (scb1 & 0xFu) + 1u), s1_1 = static_cast<int>(2u * (scb1 >> 4) + 1u);
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const uint32_t i0_0 = ((qs0 >> (8 * l_lo)) & 0xFFu) | (((qh0 >> (2 * l_lo)) & 3u) << 8);
                    const uint32_t i1_0 = ((qs1 >> (8 * l_lo)) & 0xFFu) | (((qh1 >> (2 * l_lo)) & 3u) << 8);
                    const uint32_t i0_1 = ((qs0 >> (8 * l_hi)) & 0xFFu) | (((qh0 >> (2 * l_hi)) & 3u) << 8);
                    const uint32_t i1_1 = ((qs1 >> (8 * l_hi)) & 0xFFu) | (((qh1 >> (2 * l_hi)) & 3u) << 8);
                    const uint32_t sb0_0 = (sg0 >> (8 * l_lo)) & 0xFFu, sb1_0 = (sg1 >> (8 * l_lo)) & 0xFFu;
                    const uint32_t sb0_1 = (sg0 >> (8 * l_hi)) & 0xFFu, sb1_1 = (sg1 >> (8 * l_hi)) & 0xFFu;
                    const uint32_t a0_0 = apply_sign_nib4(iq2s_grid_u32(i0_0, half_w), half_w ? (sb0_0 >> 4) : (sb0_0 & 0xFu));
                    const uint32_t a1_0 = apply_sign_nib4(iq2s_grid_u32(i1_0, half_w), half_w ? (sb1_0 >> 4) : (sb1_0 & 0xFu));
                    const uint32_t a0_1 = apply_sign_nib4(iq2s_grid_u32(i0_1, half_w), half_w ? (sb0_1 >> 4) : (sb0_1 & 0xFu));
                    const uint32_t a1_1 = apply_sign_nib4(iq2s_grid_u32(i1_1, half_w), half_w ? (sb1_1 >> 4) : (sb1_1 & 0xFu));
                    acc0 = fmaf(d0_s * dx, static_cast<float>(s0_0 * tc16_dp4a(static_cast<int>(a0_0), x0, 0) + s0_1 * tc16_dp4a(static_cast<int>(a0_1), x1, 0)), acc0);
                    acc1 = fmaf(d1_s * dx, static_cast<float>(s1_0 * tc16_dp4a(static_cast<int>(a1_0), x0, 0) + s1_1 * tc16_dp4a(static_cast<int>(a1_1), x1, 0)), acc1);
                }
            }
        } else if constexpr (KIND == kIQ3XXS) {
            const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
            const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
            const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 qv = __ldg(&wc.qs[half][lane]);
                const uint4 a0v = __ldg(&wc.aux[half][g]), a1v = __ldg(&wc.aux[half][g + 8]);
                const uint32_t aux0_arr[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
                const uint32_t aux1_arr[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = half * 4 + k;
                    const uint32_t aux0 = aux0_arr[k], aux1 = aux1_arr[k];
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const float dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux0 >> 28) + 1u));
                    const float dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux1 >> 28) + 1u));
                    const uint32_t sh = static_cast<uint32_t>(8 * k);
                    const uint32_t a0 = apply_sign_nib4(iq3xxs_grid_u32((qv.x >> sh) & 0xFFu), ksigns_iq2xs_fast(aux0 >> (7 * p_lo)) >> s_sh);
                    const uint32_t a2 = apply_sign_nib4(iq3xxs_grid_u32((qv.y >> sh) & 0xFFu), ksigns_iq2xs_fast(aux0 >> (7 * (2 + p_lo))) >> s_sh);
                    const uint32_t a1 = apply_sign_nib4(iq3xxs_grid_u32((qv.z >> sh) & 0xFFu), ksigns_iq2xs_fast(aux1 >> (7 * p_lo)) >> s_sh);
                    const uint32_t a3 = apply_sign_nib4(iq3xxs_grid_u32((qv.w >> sh) & 0xFFu), ksigns_iq2xs_fast(aux1 >> (7 * (2 + p_lo))) >> s_sh);
                    acc0 = fmaf(dw0 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a2), x1, tc16_dp4a(static_cast<int>(a0), x0, 0))), acc0);
                    acc1 = fmaf(dw1 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a3), x1, tc16_dp4a(static_cast<int>(a1), x0, 0))), acc1);
                }
            }
        } else if constexpr (KIND == kIQ3S) {
            const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
            const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
            const uint32_t sc0_w = __ldg(&wc.sc[g]), sc1_w = __ldg(&wc.sc[g + 8]);
            const uint2 qh0_v = __ldg(&wc.qh[g]), qh1_v = __ldg(&wc.qh[g + 8]);
            const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 qv = __ldg(&wc.qs[half][lane]);
                const uint4 sg0_v = __ldg(&wc.signs[half][g]), sg1_v = __ldg(&wc.signs[half][g + 8]);
                const uint32_t sg0_arr[4] = {sg0_v.x, sg0_v.y, sg0_v.z, sg0_v.w};
                const uint32_t sg1_arr[4] = {sg1_v.x, sg1_v.y, sg1_v.z, sg1_v.w};
                const uint32_t qh0_w = half ? qh0_v.y : qh0_v.x, qh1_w = half ? qh1_v.y : qh1_v.x;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = half * 4 + k;
                    const Q81Block& bx = xq[chunk * 8 + b];
                    const float dx = __low2float(__ldg(&bx.ds));
                    const int x0 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + tig));
                    const int x1 = static_cast<int>(__ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + tig));
                    const float dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(1u + 2u * ((sc0_w >> (4 * b)) & 0xFu)));
                    const float dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(1u + 2u * ((sc1_w >> (4 * b)) & 0xFu)));
                    const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu, qh1 = (qh1_w >> (8 * k)) & 0xFFu;
                    const uint32_t s0 = sg0_arr[k], s1 = sg1_arr[k], sh = static_cast<uint32_t>(8 * k);
                    const uint32_t a0 = apply_sign_nib4(iq3s_grid_u32(((qv.x >> sh) & 0xFFu) | (((qh0 >> tig) & 1u) << 8)), (s0 >> (8 * p_lo + s_sh)) & 0xFu);
                    const uint32_t a2 = apply_sign_nib4(iq3s_grid_u32(((qv.y >> sh) & 0xFFu) | (((qh0 >> (4 + tig)) & 1u) << 8)), (s0 >> (8 * (2 + p_lo) + s_sh)) & 0xFu);
                    const uint32_t a1 = apply_sign_nib4(iq3s_grid_u32(((qv.z >> sh) & 0xFFu) | (((qh1 >> tig) & 1u) << 8)), (s1 >> (8 * p_lo + s_sh)) & 0xFu);
                    const uint32_t a3 = apply_sign_nib4(iq3s_grid_u32(((qv.w >> sh) & 0xFFu) | (((qh1 >> (4 + tig)) & 1u) << 8)), (s1 >> (8 * (2 + p_lo) + s_sh)) & 0xFu);
                    acc0 = fmaf(dw0 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a2), x1, tc16_dp4a(static_cast<int>(a0), x0, 0))), acc0);
                    acc1 = fmaf(dw1 * dx, static_cast<float>(tc16_dp4a(static_cast<int>(a3), x1, tc16_dp4a(static_cast<int>(a1), x0, 0))), acc1);
                }
            }
        }
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);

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
// 5. Coalesced Prefill Dequantizers (FP16 / BF16) for all 6 IQ* Tiled Formats
// ============================================================================
template <int KIND, typename ChunkT, typename DstT>
__global__ void __launch_bounds__(128) k_dequant_iq_tiled(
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
    const int l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const int u4_col = lane & 7;
    const int r_lane = lane >> 3;

    __shared__ alignas(16) DstT s_out[4][16][64];
    const ChunkT& wc = src[static_cast<size_t>(abs_tile) * chunks + chunk];

    auto write_i8x4 = [&](int r, int col, uint32_t packed_i8, float scale) {
        store_f32x4_smem(s_out[w_id][r] + col,
            scale * static_cast<float>(static_cast<int8_t>((packed_i8 >>  0) & 0xFFu)),
            scale * static_cast<float>(static_cast<int8_t>((packed_i8 >>  8) & 0xFFu)),
            scale * static_cast<float>(static_cast<int8_t>((packed_i8 >> 16) & 0xFFu)),
            scale * static_cast<float>(static_cast<int8_t>((packed_i8 >> 24) & 0xFFu)));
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

    if constexpr (KIND == kIQ1M) {
        const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
        const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
        const uint64_t sc0 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g])) << 32);
        const uint64_t sc1 = static_cast<uint64_t>(__ldg(&wc.sc_lo[g + 8])) | (static_cast<uint64_t>(__ldg(&wc.sc_hi[g + 8])) << 32);
        const uint4 q_my = __ldg(&wc.qs[lane]);
        const uint2 qh_my = __ldg(&wc.qh[lane]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src_l = (g << 2) | j;
            const uint32_t q0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
            const uint32_t q0_1 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
            const uint32_t q1_0 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
            const uint32_t q1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
            const uint32_t h0_pair = __shfl_sync(0xFFFFFFFFu, qh_my.x, src_l);
            const uint32_t h1_pair = __shfl_sync(0xFFFFFFFFu, qh_my.y, src_l);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int b = 2 * j + s, col = s * 32 + tig * 4;
                const uint32_t q0 = s ? q0_1 : q0_0, q1 = s ? q1_1 : q1_0;
                const uint32_t h0 = (s ? (h0_pair >> 16) : h0_pair) & 0xFFFFu;
                const uint32_t h1 = (s ? (h1_pair >> 16) : h1_pair) & 0xFFFFu;
                const uint32_t v0 = static_cast<uint32_t>((sc0 >> (6 * b)) & 63u);
                const uint32_t v1 = static_cast<uint32_t>((sc1 >> (6 * b)) & 63u);
                const float dl0_0 = d0_s * static_cast<float>(2u * (v0 & 7u) + 1u);
                const float dl0_1 = d0_s * static_cast<float>(2u * ((v0 >> 3) & 7u) + 1u);
                const float dl1_0 = d1_s * static_cast<float>(2u * (v1 & 7u) + 1u);
                const float dl1_1 = d1_s * static_cast<float>(2u * ((v1 >> 3) & 7u) + 1u);
                const uint32_t qhb0_0 = h0 & 0xFFu, qhb0_1 = h0 >> 8;
                const uint32_t qhb1_0 = h1 & 0xFFu, qhb1_1 = h1 >> 8;
                const uint32_t i0_0 = ((q0 >> (8 * l_lo)) & 0xFFu) | ((qhb0_0 << ((l_lo & 1) ? 4 : 8)) & 0x700u);
                const uint32_t i1_0 = ((q1 >> (8 * l_lo)) & 0xFFu) | ((qhb1_0 << ((l_lo & 1) ? 4 : 8)) & 0x700u);
                const uint32_t i0_1 = ((q0 >> (8 * l_hi)) & 0xFFu) | ((qhb0_1 << ((l_hi & 1) ? 4 : 8)) & 0x700u);
                const uint32_t i1_1 = ((q1 >> (8 * l_hi)) & 0xFFu) | ((qhb1_1 << ((l_hi & 1) ? 4 : 8)) & 0x700u);
                write_i8x4(g,     col,      iq1m_delta_x8_u32(i0_0, half_w, (qhb0_0 & (l_lo ? 0x80u : 0x08u)) != 0u), dl0_0);
                write_i8x4(g,     col + 16, iq1m_delta_x8_u32(i0_1, half_w, (qhb0_1 & (l_lo ? 0x80u : 0x08u)) != 0u), dl0_1);
                write_i8x4(g + 8, col,      iq1m_delta_x8_u32(i1_0, half_w, (qhb1_0 & (l_lo ? 0x80u : 0x08u)) != 0u), dl1_0);
                write_i8x4(g + 8, col + 16, iq1m_delta_x8_u32(i1_1, half_w, (qhb1_1 & (l_lo ? 0x80u : 0x08u)) != 0u), dl1_1);
            }
            flush_64(j * 64);
        }
    } else if constexpr (KIND == kIQ2XXS) {
        const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
        const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 q_my = __ldg(&wc.qs[half][lane]);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int k = pair * 2 + s, src_l = (g << 2) | k, col = s * 32 + tig * 4;
                    const uint32_t aux0_0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t aux1_0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t aux0_1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t aux1_1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const float dw0 = d0_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_0 >> 28)));
                    const float dw1 = d1_all * (0.5f + tc16_i32_to_f32(static_cast<int32_t>(aux1_1 >> 28)));
                    const uint32_t s0l = ksigns_iq2xs_fast(aux1_0 >> (7 * l_lo)), s0h = ksigns_iq2xs_fast(aux1_0 >> (7 * l_hi));
                    const uint32_t s1l = ksigns_iq2xs_fast(aux1_1 >> (7 * l_lo)), s1h = ksigns_iq2xs_fast(aux1_1 >> (7 * l_hi));
                    write_i8x4(g,     col,      apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_lo)) & 0xFFu, half_w), half_w ? (s0l >> 4) : (s0l & 0xFu)), dw0);
                    write_i8x4(g,     col + 16, apply_sign_nib4(iq2xxs_grid_u32((aux0_0 >> (8 * l_hi)) & 0xFFu, half_w), half_w ? (s0h >> 4) : (s0h & 0xFu)), dw0);
                    write_i8x4(g + 8, col,      apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_lo)) & 0xFFu, half_w), half_w ? (s1l >> 4) : (s1l & 0xFu)), dw1);
                    write_i8x4(g + 8, col + 16, apply_sign_nib4(iq2xxs_grid_u32((aux0_1 >> (8 * l_hi)) & 0xFFu, half_w), half_w ? (s1h >> 4) : (s1h & 0xFu)), dw1);
                }
                flush_64(half * 128 + pair * 64);
            }
        }
    } else if constexpr (KIND == kIQ2XS) {
        const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
        const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
        const uint2 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 q_my = __ldg(&wc.qs[half][lane]);
            const uint32_t sc0_w = half ? sc0_v.y : sc0_v.x, sc1_w = half ? sc1_v.y : sc1_v.x;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int k = pair * 2 + s, src_l = (g << 2) | k, col = s * 32 + tig * 4;
                    const uint32_t q0_01 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t q0_23 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t q1_01 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t q1_23 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const uint32_t q0_0 = (l_lo ? (q0_01 >> 16) : q0_01) & 0xFFFFu;
                    const uint32_t q1_0 = (l_lo ? (q1_01 >> 16) : q1_01) & 0xFFFFu;
                    const uint32_t q0_1 = (l_lo ? (q0_23 >> 16) : q0_23) & 0xFFFFu;
                    const uint32_t q1_1 = (l_lo ? (q1_23 >> 16) : q1_23) & 0xFFFFu;
                    const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu, scb1 = (sc1_w >> (8 * k)) & 0xFFu;
                    const float dl0_0 = d0_s * static_cast<float>(2u * (scb0 & 0xFu) + 1u);
                    const float dl0_1 = d0_s * static_cast<float>(2u * (scb0 >> 4) + 1u);
                    const float dl1_0 = d1_s * static_cast<float>(2u * (scb1 & 0xFu) + 1u);
                    const float dl1_1 = d1_s * static_cast<float>(2u * (scb1 >> 4) + 1u);
                    const uint32_t sg0_0 = ksigns_iq2xs_fast(q0_0 >> 9), sg1_0 = ksigns_iq2xs_fast(q1_0 >> 9);
                    const uint32_t sg0_1 = ksigns_iq2xs_fast(q0_1 >> 9), sg1_1 = ksigns_iq2xs_fast(q1_1 >> 9);
                    write_i8x4(g,     col,      apply_sign_nib4(iq2xs_grid_u32(q0_0 & 511u, half_w), half_w ? (sg0_0 >> 4) : (sg0_0 & 0xFu)), dl0_0);
                    write_i8x4(g,     col + 16, apply_sign_nib4(iq2xs_grid_u32(q0_1 & 511u, half_w), half_w ? (sg0_1 >> 4) : (sg0_1 & 0xFu)), dl0_1);
                    write_i8x4(g + 8, col,      apply_sign_nib4(iq2xs_grid_u32(q1_0 & 511u, half_w), half_w ? (sg1_0 >> 4) : (sg1_0 & 0xFu)), dl1_0);
                    write_i8x4(g + 8, col + 16, apply_sign_nib4(iq2xs_grid_u32(q1_1 & 511u, half_w), half_w ? (sg1_1 >> 4) : (sg1_1 & 0xFu)), dl1_1);
                }
                flush_64(half * 128 + pair * 64);
            }
        }
    } else if constexpr (KIND == kIQ2S) {
        const float d0_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.125f;
        const float d1_s = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.125f;
        const uint2 qh0_v = __ldg(&wc.qh[g]), qh1_v = __ldg(&wc.qh[g + 8]);
        const uint2 sc0_v = __ldg(&wc.sc[g]), sc1_v = __ldg(&wc.sc[g + 8]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 q_my = __ldg(&wc.qs[half][lane]);
            const uint32_t qh0_w = half ? qh0_v.y : qh0_v.x, qh1_w = half ? qh1_v.y : qh1_v.x;
            const uint32_t sc0_w = half ? sc0_v.y : sc0_v.x, sc1_w = half ? sc1_v.y : sc1_v.x;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int k = pair * 2 + s, src_l = (g << 2) | k, col = s * 32 + tig * 4;
                    const uint32_t qs0 = __shfl_sync(0xFFFFFFFFu, q_my.x, src_l);
                    const uint32_t sg0 = __shfl_sync(0xFFFFFFFFu, q_my.y, src_l);
                    const uint32_t qs1 = __shfl_sync(0xFFFFFFFFu, q_my.z, src_l);
                    const uint32_t sg1 = __shfl_sync(0xFFFFFFFFu, q_my.w, src_l);
                    const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu, qh1 = (qh1_w >> (8 * k)) & 0xFFu;
                    const uint32_t scb0 = (sc0_w >> (8 * k)) & 0xFFu, scb1 = (sc1_w >> (8 * k)) & 0xFFu;
                    const float dl0_0 = d0_s * static_cast<float>(2u * (scb0 & 0xFu) + 1u);
                    const float dl0_1 = d0_s * static_cast<float>(2u * (scb0 >> 4) + 1u);
                    const float dl1_0 = d1_s * static_cast<float>(2u * (scb1 & 0xFu) + 1u);
                    const float dl1_1 = d1_s * static_cast<float>(2u * (scb1 >> 4) + 1u);
                    const uint32_t i0_0 = ((qs0 >> (8 * l_lo)) & 0xFFu) | (((qh0 >> (2 * l_lo)) & 3u) << 8);
                    const uint32_t i1_0 = ((qs1 >> (8 * l_lo)) & 0xFFu) | (((qh1 >> (2 * l_lo)) & 3u) << 8);
                    const uint32_t i0_1 = ((qs0 >> (8 * l_hi)) & 0xFFu) | (((qh0 >> (2 * l_hi)) & 3u) << 8);
                    const uint32_t i1_1 = ((qs1 >> (8 * l_hi)) & 0xFFu) | (((qh1 >> (2 * l_hi)) & 3u) << 8);
                    const uint32_t sb0_0 = (sg0 >> (8 * l_lo)) & 0xFFu, sb1_0 = (sg1 >> (8 * l_lo)) & 0xFFu;
                    const uint32_t sb0_1 = (sg0 >> (8 * l_hi)) & 0xFFu, sb1_1 = (sg1 >> (8 * l_hi)) & 0xFFu;
                    write_i8x4(g,     col,      apply_sign_nib4(iq2s_grid_u32(i0_0, half_w), half_w ? (sb0_0 >> 4) : (sb0_0 & 0xFu)), dl0_0);
                    write_i8x4(g,     col + 16, apply_sign_nib4(iq2s_grid_u32(i0_1, half_w), half_w ? (sb0_1 >> 4) : (sb0_1 & 0xFu)), dl0_1);
                    write_i8x4(g + 8, col,      apply_sign_nib4(iq2s_grid_u32(i1_0, half_w), half_w ? (sb1_0 >> 4) : (sb1_0 & 0xFu)), dl1_0);
                    write_i8x4(g + 8, col + 16, apply_sign_nib4(iq2s_grid_u32(i1_1, half_w), half_w ? (sb1_1 >> 4) : (sb1_1 & 0xFu)), dl1_1);
                }
                flush_64(half * 128 + pair * 64);
            }
        }
    } else if constexpr (KIND == kIQ3XXS) {
        const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g]))) * 0.25f;
        const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8]))) * 0.25f;
        const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 qv = __ldg(&wc.qs[half][lane]);
            const uint4 a0v = __ldg(&wc.aux[half][g]), a1v = __ldg(&wc.aux[half][g + 8]);
            const uint32_t aux0_arr[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
            const uint32_t aux1_arr[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int k = pair * 2 + s, col = s * 32 + tig * 4;
                    const uint32_t aux0 = aux0_arr[k], aux1 = aux1_arr[k], sh = static_cast<uint32_t>(8 * k);
                    const float dw0 = d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u);
                    const float dw1 = d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u);
                    write_i8x4(g,     col,      apply_sign_nib4(iq3xxs_grid_u32((qv.x >> sh) & 0xFFu), ksigns_iq2xs_fast(aux0 >> (7 * p_lo)) >> s_sh), dw0);
                    write_i8x4(g,     col + 16, apply_sign_nib4(iq3xxs_grid_u32((qv.y >> sh) & 0xFFu), ksigns_iq2xs_fast(aux0 >> (7 * (2 + p_lo))) >> s_sh), dw0);
                    write_i8x4(g + 8, col,      apply_sign_nib4(iq3xxs_grid_u32((qv.z >> sh) & 0xFFu), ksigns_iq2xs_fast(aux1 >> (7 * p_lo)) >> s_sh), dw1);
                    write_i8x4(g + 8, col + 16, apply_sign_nib4(iq3xxs_grid_u32((qv.w >> sh) & 0xFFu), ksigns_iq2xs_fast(aux1 >> (7 * (2 + p_lo))) >> s_sh), dw1);
                }
                flush_64(half * 128 + pair * 64);
            }
        }
    } else if constexpr (KIND == kIQ3S) {
        const float d0_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1_all = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
        const uint32_t sc0_w = __ldg(&wc.sc[g]), sc1_w = __ldg(&wc.sc[g + 8]);
        const uint2 qh0_v = __ldg(&wc.qh[g]), qh1_v = __ldg(&wc.qh[g + 8]);
        const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 qv = __ldg(&wc.qs[half][lane]);
            const uint4 sg0_v = __ldg(&wc.signs[half][g]), sg1_v = __ldg(&wc.signs[half][g + 8]);
            const uint32_t sg0_arr[4] = {sg0_v.x, sg0_v.y, sg0_v.z, sg0_v.w};
            const uint32_t sg1_arr[4] = {sg1_v.x, sg1_v.y, sg1_v.z, sg1_v.w};
            const uint32_t qh0_w = half ? qh0_v.y : qh0_v.x, qh1_w = half ? qh1_v.y : qh1_v.x;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int k = pair * 2 + s, b = half * 4 + k, col = s * 32 + tig * 4;
                    const float dw0 = d0_all * static_cast<float>(1u + 2u * ((sc0_w >> (4 * b)) & 0xFu));
                    const float dw1 = d1_all * static_cast<float>(1u + 2u * ((sc1_w >> (4 * b)) & 0xFu));
                    const uint32_t qh0 = (qh0_w >> (8 * k)) & 0xFFu, qh1 = (qh1_w >> (8 * k)) & 0xFFu;
                    const uint32_t s0 = sg0_arr[k], s1 = sg1_arr[k], sh = static_cast<uint32_t>(8 * k);
                    write_i8x4(g,     col,      apply_sign_nib4(iq3s_grid_u32(((qv.x >> sh) & 0xFFu) | (((qh0 >> tig) & 1u) << 8)), (s0 >> (8 * p_lo + s_sh)) & 0xFu), dw0);
                    write_i8x4(g,     col + 16, apply_sign_nib4(iq3s_grid_u32(((qv.y >> sh) & 0xFFu) | (((qh0 >> (4 + tig)) & 1u) << 8)), (s0 >> (8 * (2 + p_lo) + s_sh)) & 0xFu), dw0);
                    write_i8x4(g + 8, col,      apply_sign_nib4(iq3s_grid_u32(((qv.z >> sh) & 0xFFu) | (((qh1 >> tig) & 1u) << 8)), (s1 >> (8 * p_lo + s_sh)) & 0xFu), dw1);
                    write_i8x4(g + 8, col + 16, apply_sign_nib4(iq3s_grid_u32(((qv.w >> sh) & 0xFFu) | (((qh1 >> (4 + tig)) & 1u) << 8)), (s1 >> (8 * (2 + p_lo) + s_sh)) & 0xFu), dw1);
                }
                flush_64(half * 128 + pair * 64);
            }
        }
    }
}

// ============================================================================
// 6. Heterogeneous Fused Pair (Q+Gate) & FFN Gate+Up+SwiGLU -> Q8_1 (T=4..64)
//    Compile-time specialized hot pairs + SMEM union + dynamic fallbacks.
// ============================================================================
template <int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_iq_tiled_hetero_pair_intra_sk(
    int kind0, const uint8_t* __restrict__ w0, size_t cbytes0, float* __restrict__ y0, int n0,
    int kind1, const uint8_t* __restrict__ w1, size_t cbytes1, float* __restrict__ y1, int n1,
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
    const uint8_t* w_mat = nullptr;
    size_t my_cb = 0u;
    int ltile = 0;
    int tile_kind = -1;
    if (gt < t0_cnt) { w_mat = w0; my_cb = cbytes0; ltile = gt; tile_kind = kind0; }
    else if (gt < t0_cnt + t1_cnt) { w_mat = w1; my_cb = cbytes1; ltile = gt - t0_cnt; tile_kind = kind1; }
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
    const uint8_t* w_tile = tile_ok ? (w_mat + static_cast<size_t>(ltile) * static_cast<size_t>(chunks) * my_cb) : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;

    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks) {
            stage_act_1s<BN, false>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                                    u.act.sxq[wk], u.act.sdx[wk], nullptr);
        }
        __syncthreads();
        if (tile_ok && chunk < chunks) {
            iq_tiled_chunk_mma_dyn<NTILES>(tile_kind, w_tile, u.act.sxq[wk], u.act.sdx[wk],
                                           acc, chunk, lane, g, tig);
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
    (void)kind0; (void)w0; (void)cbytes0; (void)y0; (void)n0;
    (void)kind1; (void)w1; (void)cbytes1; (void)y1; (void)n1;
    (void)xq; (void)n_in; (void)T;
#endif
}

template <int KIND0, int KIND1, int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_iq_tiled_hetero_pair_spec(
    const uint8_t* __restrict__ w0, size_t cbytes0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, size_t cbytes1, float* __restrict__ y1, int n1,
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
    const uint8_t* w_mat = nullptr;
    size_t my_cb = 0u;
    int ltile = 0;
    const bool is_m1 = (gt >= t0_cnt);
    if (!is_m1) { w_mat = w0; my_cb = cbytes0; ltile = gt; }
    else if (gt < t0_cnt + t1_cnt) { w_mat = w1; my_cb = cbytes1; ltile = gt - t0_cnt; }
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
    const uint8_t* w_tile = tile_ok ? (w_mat + static_cast<size_t>(ltile) * static_cast<size_t>(chunks) * my_cb) : nullptr;
    const int grp_tid = wm * 32 + lane;
    constexpr int GRP_T = NTILE_M * 32;

    for (int chunk_base = 0; chunk_base < chunks; chunk_base += NW_K) {
        const int chunk = chunk_base + wk;
        if (chunk < chunks) {
            stage_act_1s<BN, false>(xq_tile, chunk, grp_tid, GRP_T, nb32, T_cur,
                                    u.act.sxq[wk], u.act.sdx[wk], nullptr);
        }
        __syncthreads();
        if (tile_ok && chunk < chunks) {
            if constexpr (KIND0 == KIND1) {
                iq_tiled_chunk_mma_static<KIND0, NTILES>(w_tile, u.act.sxq[wk], u.act.sdx[wk], acc, chunk, lane, g, tig);
            } else {
                if (is_m1) iq_tiled_chunk_mma_static<KIND1, NTILES>(w_tile, u.act.sxq[wk], u.act.sdx[wk], acc, chunk, lane, g, tig);
                else       iq_tiled_chunk_mma_static<KIND0, NTILES>(w_tile, u.act.sxq[wk], u.act.sdx[wk], acc, chunk, lane, g, tig);
            }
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
    (void)w0; (void)cbytes0; (void)y0; (void)n0;
    (void)w1; (void)cbytes1; (void)y1; (void)n1;
    (void)xq; (void)n_in; (void)T;
#endif
}

template <int NTILES>
__global__ void __launch_bounds__(128) k_iq_tiled_ffn_gu_hetero_q8_1(
    int kind_g, const uint8_t* __restrict__ wg, size_t cbytes_g,
    int kind_u, const uint8_t* __restrict__ wu, size_t cbytes_u,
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

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[BN][272];
            alignas(16) __half sdx[8][BN];
        } act;
        float gu[2][BN][32];
    } u;

    float acc[NTILES][4] = {};
    const size_t my_cb = is_up ? cbytes_u : cbytes_g;
    const uint8_t* w_tile = (is_up ? wu : wg) + static_cast<size_t>(tile) * static_cast<size_t>(chunks) * my_cb;
    const int my_kind = is_up ? kind_u : kind_g;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act_1s<BN, false>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, nullptr);
        __syncthreads();
        iq_tiled_chunk_mma_dyn<NTILES>(my_kind, w_tile, u.act.sxq, u.act.sdx, acc, chunk, lane, g, tig);
        __syncthreads();
    }

    const int u_idx = is_up ? 1 : 0;
    const int r0 = half_id * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (t0 < T_cur) { u.gu[u_idx][t0][r0] = acc[nt][0]; u.gu[u_idx][t0][r1] = acc[nt][2]; }
        if (t1 < T_cur) { u.gu[u_idx][t1][r0] = acc[nt][1]; u.gu[u_idx][t1][r1] = acc[nt][3]; }
    }
    __syncthreads();

    const int blk_out = static_cast<int>(blockIdx.x);
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float gv = u.gu[0][tk][lane];
        const float uv = u.gu[1][tk][lane];
        const float v = (gv / (1.0f + __expf(-gv))) * uv;
        q81_write_warp_t86(v, lane, yq + static_cast<size_t>(t_base + tk) * nb32_out + blk_out);
    }
#else
    (void)kind_g; (void)wg; (void)cbytes_g; (void)kind_u; (void)wu; (void)cbytes_u;
    (void)xq; (void)yq; (void)n_in; (void)n_out; (void)T;
#endif
}

template <int KIND_G, int KIND_U, int NTILES>
__global__ void __launch_bounds__(128) k_iq_tiled_ffn_gu_spec(
    const uint8_t* __restrict__ wg, size_t cbytes_g,
    const uint8_t* __restrict__ wu, size_t cbytes_u,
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

    __shared__ union {
        struct {
            alignas(16) int8_t sxq[BN][272];
            alignas(16) __half sdx[8][BN];
        } act;
        float gu[2][BN][32];
    } u;

    float acc[NTILES][4] = {};
    const size_t my_cb = is_up ? cbytes_u : cbytes_g;
    const uint8_t* w_tile = (is_up ? wu : wg) + static_cast<size_t>(tile) * static_cast<size_t>(chunks) * my_cb;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act_1s<BN, false>(xq_tile, chunk, tid, 128, nb32, T_cur, u.act.sxq, u.act.sdx, nullptr);
        __syncthreads();
        if constexpr (KIND_G == KIND_U) {
            iq_tiled_chunk_mma_static<KIND_G, NTILES>(w_tile, u.act.sxq, u.act.sdx, acc, chunk, lane, g, tig);
        } else {
            if (is_up) iq_tiled_chunk_mma_static<KIND_U, NTILES>(w_tile, u.act.sxq, u.act.sdx, acc, chunk, lane, g, tig);
            else       iq_tiled_chunk_mma_static<KIND_G, NTILES>(w_tile, u.act.sxq, u.act.sdx, acc, chunk, lane, g, tig);
        }
        __syncthreads();
    }

    const int u_idx = is_up ? 1 : 0;
    const int r0 = half_id * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
        if (t0 < T_cur) { u.gu[u_idx][t0][r0] = acc[nt][0]; u.gu[u_idx][t0][r1] = acc[nt][2]; }
        if (t1 < T_cur) { u.gu[u_idx][t1][r0] = acc[nt][1]; u.gu[u_idx][t1][r1] = acc[nt][3]; }
    }
    __syncthreads();

    const int blk_out = static_cast<int>(blockIdx.x);
    for (int tk = warp; tk < T_cur; tk += 4) {
        const float gv = u.gu[0][tk][lane];
        const float uv = u.gu[1][tk][lane];
        const float v = (gv / (1.0f + __expf(-gv))) * uv;
        q81_write_warp_t86(v, lane, yq + static_cast<size_t>(t_base + tk) * nb32_out + blk_out);
    }
#else
    (void)wg; (void)cbytes_g; (void)wu; (void)cbytes_u;
    (void)xq; (void)yq; (void)n_in; (void)n_out; (void)T;
#endif
}

} // namespace detail

// ============================================================================
// Public Host Launchers for Zero-Overhead IQ* Heterogeneous Fusion
// ============================================================================
inline bool launch_iq_tiled_hetero_pair_tc(
    int kind0, const void* W0, float* Y0, int n0,
    int kind1, const void* W1, float* Y1, int n1,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    if (!is_iq_tiled(kind0) || !is_iq_tiled(kind1)) return false;
    const int n_tot = n0 + n1;
    if (!W0 || !Y0 || !W1 || !Y1 || !X_q8_1 || K <= 0 || n_tot <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (n0 & 15) != 0 || (n1 & 15) != 0) return false;
    const auto* p0 = static_cast<const uint8_t*>(W0);
    const auto* p1 = static_cast<const uint8_t*>(W1);
    const size_t cb0 = tiled_chunk_bytes(kind0);
    const size_t cb1 = tiled_chunk_bytes(kind1);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const int pair_key = (kind0 << 8) | kind1;

#define STRATA_SPEC_PAIR(K0, K1) \
    case (((K0) << 8) | (K1)): \
        if (T <= 8) detail::k_iq_tiled_hetero_pair_spec<K0, K1, 4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(p0, cb0, Y0, n0, p1, cb1, Y1, n1, xq, K, T); \
        else        detail::k_iq_tiled_hetero_pair_spec<K0, K1, 4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(p0, cb0, Y0, n0, p1, cb1, Y1, n1, xq, K, T); \
        return cudaGetLastError() == cudaSuccess

    switch (pair_key) {
    // Top Ora 2.5bpw Q+Gate pairs (46/52 = 88.5% of layers)
    STRATA_SPEC_PAIR(kIQ2XXS, kIQ1M);
    STRATA_SPEC_PAIR(kIQ1M,   kIQ1M);
    STRATA_SPEC_PAIR(kIQ3XXS, kIQ2XS);
    STRATA_SPEC_PAIR(kIQ2S,   kIQ2XXS);
    STRATA_SPEC_PAIR(kIQ2XS,  kIQ2XXS);
    // Remaining homogeneous IQ* pairs
    STRATA_SPEC_PAIR(kIQ2XXS, kIQ2XXS);
    STRATA_SPEC_PAIR(kIQ2XS,  kIQ2XS);
    STRATA_SPEC_PAIR(kIQ2S,   kIQ2S);
    STRATA_SPEC_PAIR(kIQ3XXS, kIQ3XXS);
    STRATA_SPEC_PAIR(kIQ3S,   kIQ3S);
    default:
        break;
    }
#undef STRATA_SPEC_PAIR

    if (T <= 8) {
        detail::k_iq_tiled_hetero_pair_intra_sk<4, 2, 1><<<dim3(gx64, 1), 256, 0, s>>>(
            kind0, p0, cb0, Y0, n0, kind1, p1, cb1, Y1, n1, xq, K, T);
    } else {
        detail::k_iq_tiled_hetero_pair_intra_sk<4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
            kind0, p0, cb0, Y0, n0, kind1, p1, cb1, Y1, n1, xq, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_iq_tiled_ffn_gu_hetero_tc(
    int kind_g, const void* Wg, int kind_u, const void* Wu,
    const void* X_q8_1, void* Y_q8_1, int K, int N, int T, cudaStream_t s) {
    if (!is_iq_tiled(kind_g) || !is_iq_tiled(kind_u)) return false;
    if (!Wg || !Wu || !X_q8_1 || !Y_q8_1 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    if ((K & 255) != 0 || (N & 31) != 0) return false;
    const auto* pg = static_cast<const uint8_t*>(Wg);
    const auto* pu = static_cast<const uint8_t*>(Wu);
    const size_t cbg = tiled_chunk_bytes(kind_g);
    const size_t cbu = tiled_chunk_bytes(kind_u);
    const auto* xq = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* yq = static_cast<detail::Q81Block*>(Y_q8_1);
    const unsigned gx32 = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const int gu_key = (kind_g << 8) | kind_u;

#define STRATA_SPEC_GU(KG, KU) \
    case (((KG) << 8) | (KU)): \
        if (T <= 8) detail::k_iq_tiled_ffn_gu_spec<KG, KU, 1><<<dim3(gx32, 1), 128, 0, s>>>(pg, cbg, pu, cbu, xq, yq, K, N, T); \
        else        detail::k_iq_tiled_ffn_gu_spec<KG, KU, 2><<<dim3(gx32, gy16), 128, 0, s>>>(pg, cbg, pu, cbu, xq, yq, K, N, T); \
        return cudaGetLastError() == cudaSuccess

    switch (gu_key) {
    // All 6 Ora 2.5bpw FFN Gate+Up pairs (52/52 layers)
    STRATA_SPEC_GU(kIQ1M,   kIQ2XXS);
    STRATA_SPEC_GU(kIQ2S,   kIQ3XXS);
    STRATA_SPEC_GU(kIQ2S,   kIQ3S);
    STRATA_SPEC_GU(kIQ2XS,  kIQ2S);
    STRATA_SPEC_GU(kIQ2XXS, kIQ2XS);
    STRATA_SPEC_GU(kIQ1M,   kIQ1M);
    // Remaining homogeneous IQ* pairs
    STRATA_SPEC_GU(kIQ2XXS, kIQ2XXS);
    STRATA_SPEC_GU(kIQ2XS,  kIQ2XS);
    STRATA_SPEC_GU(kIQ2S,   kIQ2S);
    STRATA_SPEC_GU(kIQ3XXS, kIQ3XXS);
    STRATA_SPEC_GU(kIQ3S,   kIQ3S);
    default:
        break;
    }
#undef STRATA_SPEC_GU

    if (T <= 8) {
        detail::k_iq_tiled_ffn_gu_hetero_q8_1<1><<<dim3(gx32, 1), 128, 0, s>>>(
            kind_g, pg, cbg, kind_u, pu, cbu, xq, yq, K, N, T);
    } else {
        detail::k_iq_tiled_ffn_gu_hetero_q8_1<2><<<dim3(gx32, gy16), 128, 0, s>>>(
            kind_g, pg, cbg, kind_u, pu, cbu, xq, yq, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}
