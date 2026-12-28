#pragma once
// engine/src/glimmer/glimmer_iq_repack.cuh - Cleanroom Lossless VRAM-Headroom IQ* -> Fast Native R4 TC-Tile Repacker
//
// Every IQ* GGUF quant (IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) encodes each
// weight as an exact small signed integer multiplied by a per-16 or per-32 subblock scale.
// Repacking slow ALU/LUT-bound IQ* matrices into a 16-byte-aligned 144 B / 256-weight R4 tile
// (RepackR4Block) eliminates ALL codebook LUT lookups, unaligned loads, sign-bit extraction,
// and bit-packed scale decoding while remaining 100% mathematically lossless (zero requantization
// error, exact FP32 super-scale + exact integer subblock scales).
//
// Modes (all share the exact 144-byte RepackR4Block layout):
//   0: R4_IQ3S_32   (IQ3_S,   qtype=21) -> 8x32 subblocks, 16 vals +-{1,3,5,7,9,11,13,15}, d_super = d
//   1: R4_IQ3XXS_32 (IQ3_XXS, qtype=18) -> 8x32 subblocks, 16 vals +-{2,6,10,14,18,22,26,31}, d_super = d * 0.5f
//   2: R4_IQ2_32    (IQ2_XXS, qtype=16) -> 8x32 subblocks,  6 vals {-43,-25,-8,+8,+25,+43}, d_super = d * 0.125f
//   3: R4_IQ1_32    (IQ1_S,   qtype=19) -> 8x32 subblocks,  6 vals {-9,-7,-1,+1,+7,+9},     d_super = d * 0.125f
//   4: R4_IQ2_16    (IQ2_XS/S,qtype=17/22)->16x16 subblocks,6 vals {-43,-25,-8,+8,+25,+43}, d_super = d * 0.125f
//   5: R4_IQ1_16    (IQ1_M,   qtype=29) -> 16x16 subblocks, 6 vals {-9,-7,-1,+1,+7,+9},     d_super = d * 0.125f
//
// Packing order inside qs[128] (8 subblocks x 16 bytes = 4 uint32_t per 32-weight subblock):
//   For subblock b (0..7) and word j (0..3), the uint32_t at qs + b*16 + j*4 holds:
//     low  16 bits: 4 nibbles for elements [b*32 + j*4 + 0..3]
//     high 16 bits: 4 nibbles for elements [b*32 + 16 + j*4 + 0..3]
//   This allows a SINGLE LDS.32 load per row in mma.m16n8k32 / mma.m16n8k16 AND a single 1-cycle
//   __byte_perm(T0, T1, raw) / __byte_perm(T0, T1, raw >> 16) decode of 8 weights!

#include "glimmer_pdl.cuh"
#include "glimmer_tc16.cuh"
#include "nc_iq_tables.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace strata::glimmer::r4 {

enum RepackR4Mode : int {
    R4_NONE      = -1,
    R4_IQ3S_32   = 0,
    R4_IQ3XXS_32 = 1,
    R4_IQ2_32    = 2,
    R4_IQ1_32    = 3,
    R4_IQ2_16    = 4,
    R4_IQ1_16    = 5,
};

struct alignas(16) RepackR4Block {
    float    d_super;   // Exact FP32 super-scale (zero FP16 underflow/overflow)
    uint8_t  sc[8];     // 32-val modes: sc[b] = odd int scale (1..31); 16-val modes: lo/hi nib = s0/s1 (scale = 2*s+1)
    uint32_t reserved;  // 0 (keeps 16B header alignment)
    uint8_t  qs[128];   // 256 x 4-bit codes packed for 1-load MMA + 1-cycle prmt decode
};
static_assert(sizeof(RepackR4Block) == 144, "RepackR4Block must be 144 bytes (16B aligned)");

inline int repack_mode_for_qtype(int qtype) noexcept {
    switch (qtype) {
    case 21: return R4_IQ3S_32;
    case 18: return R4_IQ3XXS_32;
    case 16: return R4_IQ2_32;
    case 19: return R4_IQ1_32;
    case 17: return R4_IQ2_16;
    case 22: return R4_IQ2_16;
    case 29: return R4_IQ1_16;
    default: return R4_NONE;
    }
}

// Higher priority = larger wall-clock speedup per byte of VRAM headroom (slowest IQ* first).
inline int repack_priority_for_qtype(int qtype) noexcept {
    switch (qtype) {
    case 29: return 600; // IQ1_M  (slowest ALU/LUT)
    case 19: return 550; // IQ1_S
    case 16: return 500; // IQ2_XXS
    case 17: return 450; // IQ2_XS
    case 22: return 400; // IQ2_S
    case 18: return 350; // IQ3_XXS
    case 21: return 300; // IQ3_S
    default: return 0;
    }
}

inline size_t repack_r4_bytes(int n_in, int n_out) noexcept {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return 0;
    return static_cast<size_t>(n_out) * static_cast<size_t>(n_in >> 8) * sizeof(RepackR4Block);
}

namespace detail {

using strata::glimmer::tc16::Q81Block;
using strata::glimmer::tc16::mma_s8_m16n8k16;
using strata::glimmer::tc16::mma_s8_m16n8k32;
using strata::glimmer::tc16::tc16_cp_async_wait;
using strata::glimmer::tc16::tc16_dp4a;
using strata::glimmer::tc16::wide::cp_async_exact_wide;
using strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4;
using strata::glimmer::tc16::wide::reduce_and_store_wide;
using strata::glimmer::tc16::wide::stage_act_k256;

__device__ __forceinline__ float tc16_i32_to_f32(int32_t v) {
    return static_cast<float>(v);
}

__device__ __forceinline__ uint32_t smem_u32_a4(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint16_t rd_u16_ua(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t rd_u32_ua(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float rd_fp16_ua(const uint8_t* p) {
    const uint16_t bits = rd_u16_ua(p);
    return __half2float(__ushort_as_half(bits));
}

// Encode IQ2 magnitude {8, 25, 43} + sign -> 0..5 for {-43, -25, -8, +8, +25, +43}.
__device__ __forceinline__ uint32_t encode_iq2_val(uint8_t mag, bool neg) {
    // mag is in {8, 25, 43}: (mag >> 4) maps {8->0, 25->1, 43->2}!
    const uint32_t m = static_cast<uint32_t>(mag >> 4);
    return neg ? (2u - m) : (3u + m);
}

// Encode IQ1 value (gv in {-1, 0, +1}, neg_delta -> delta = -0.125 else +0.125)
// into 0..5 for {-9, -7, -1, +1, +7, +9}.
__device__ __forceinline__ uint32_t encode_iq1_val(int8_t gv, bool neg_delta) {
    // gv + 1 in {0, 1, 2}; idx = (gv + 1) * 2 + (neg_delta ? 0 : 1) in 0..5!
    return static_cast<uint32_t>((static_cast<int>(gv) + 1) * 2 + (neg_delta ? 0 : 1));
}

// Pack 32 4-bit codes q[0..31] into 4 uint32_t words at dst[0..3]:
//   word j holds lo16 = q[4*j..4*j+3], hi16 = q[16+4*j..16+4*j+3].
__device__ __forceinline__ void pack_subblock32(uint32_t* dst32, const uint8_t q[32]) {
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

// ============================================================================
// 1. Load-Time GPU Repack Kernel (1 thread per 32-weight subblock = 8 threads/block)
// ============================================================================
template <int QTYPE>
__global__ void __launch_bounds__(256) k_repack_iq_to_r4(
    const uint8_t* __restrict__ src, RepackR4Block* __restrict__ dst, int64_t total_blocks) {
    const int64_t sub_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t b_idx = sub_idx >> 3;
    if (b_idx >= total_blocks) return;
    const int ib = static_cast<int>(sub_idx & 7);

    RepackR4Block& out = dst[b_idx];
    uint8_t q[32];

    if constexpr (QTYPE == 21) { // IQ3_S (110 B) -> Mode 0 (R4_IQ3S_32)
        const uint8_t* blk = src + b_idx * 110;
        const float d = rd_fp16_ua(blk);
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint8_t hb = blk[66 + ib];
        const uint8_t* sgn = blk + 74 + ib * 4;
        const uint8_t sc_byte = blk[106 + (ib >> 1)];
        const uint8_t sc4 = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
        if (ib == 0) {
            out.d_super = d;
            out.reserved = 0u;
        }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * sc4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(qs[l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(qs[l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t g0 = __ldg(&strata::nemochonk::iq::c_iq3s_grid[i0]);
            const uint32_t g1 = __ldg(&strata::nemochonk::iq::c_iq3s_grid[i1]);
            const uint8_t sb = sgn[l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                const uint32_t neg0 = (sb & (1u << j)) ? 8u : 0u;
                const uint32_t neg1 = (sb & (1u << (j + 4))) ? 8u : 0u;
                q[l * 8 + j]     = static_cast<uint8_t>(((v0 - 1u) >> 1) | neg0);
                q[l * 8 + j + 4] = static_cast<uint8_t>(((v1 - 1u) >> 1) | neg1);
            }
        }
    } else if constexpr (QTYPE == 18) { // IQ3_XXS (98 B) -> Mode 1 (R4_IQ3XXS_32)
        const uint8_t* blk = src + b_idx * 98;
        const float d = rd_fp16_ua(blk);
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint32_t aux = rd_u32_ua(blk + 66 + ib * 4);
        if (ib == 0) {
            out.d_super = d * 0.5f;
            out.reserved = 0u;
        }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sb = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
            const uint32_t g0 = __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[qs[l * 2 + 0]]);
            const uint32_t g1 = __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[qs[l * 2 + 1]]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                const uint32_t neg0 = (sb & (1u << j)) ? 8u : 0u;
                const uint32_t neg1 = (sb & (1u << (j + 4))) ? 8u : 0u;
                // {4,12,20,28,36,44,52,62} >> 3 maps exactly to {0,1,2,3,4,5,6,7}!
                q[l * 8 + j]     = static_cast<uint8_t>((v0 >> 3) | neg0);
                q[l * 8 + j + 4] = static_cast<uint8_t>((v1 >> 3) | neg1);
            }
        }
    } else if constexpr (QTYPE == 16) { // IQ2_XXS (66 B) -> Mode 2 (R4_IQ2_32)
        const uint8_t* blk = src + b_idx * 66;
        const float d = rd_fp16_ua(blk);
        const uint8_t* gidx = blk + 2 + ib * 8;
        const uint32_t aux = rd_u32_ua(gidx + 4);
        if (ib == 0) {
            out.d_super = d * 0.125f;
            out.reserved = 0u;
        }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gval = __ldg(&strata::nemochonk::iq::c_iq2xxs_grid[gidx[l]]);
            const uint8_t sb = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(encode_iq2_val(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (QTYPE == 19) { // IQ1_S (50 B) -> Mode 3 (R4_IQ1_32)
        const uint8_t* blk = src + b_idx * 50;
        const float d = rd_fp16_ua(blk);
        const uint8_t* qs = blk + 2 + ib * 4;
        const uint16_t hw = rd_u16_ua(blk + 34 + ib * 2);
        if (ib == 0) {
            out.d_super = d * 0.125f;
            out.reserved = 0u;
        }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * ((hw >> 12) & 7u));
        const bool neg_delta = (hw & 0x8000u) != 0u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv2 = strata::nemochonk::iq::c_iq1s_grid.load_u2(idx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>((gv2.x >> (8 * j)) & 0xFFu);
                const int8_t v1 = static_cast<int8_t>((gv2.y >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(encode_iq1_val(v0, neg_delta));
                q[l * 8 + j + 4] = static_cast<uint8_t>(encode_iq1_val(v1, neg_delta));
            }
        }
    } else if constexpr (QTYPE == 17) { // IQ2_XS (74 B) -> Mode 4 (R4_IQ2_16)
        const uint8_t* blk = src + b_idx * 74;
        const float d = rd_fp16_ua(blk);
        const uint8_t* qs = blk + 2 + ib * 8;
        if (ib == 0) {
            out.d_super = d * 0.125f;
            out.reserved = 0u;
        }
        out.sc[ib] = blk[66 + ib]; // lo nib = s0, hi nib = s1
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t qw = rd_u16_ua(qs + l * 2);
            const uint64_t gval = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw & 511u]);
            const uint8_t sb = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw >> 9]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(encode_iq2_val(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (QTYPE == 22) { // IQ2_S (82 B) -> Mode 4 (R4_IQ2_16)
        const uint8_t* blk = src + b_idx * 82;
        const float d = rd_fp16_ua(blk);
        const uint8_t* qs = blk + 2 + ib * 4;
        const uint8_t* sgn = blk + 34 + ib * 4;
        const uint8_t qh_b = blk[66 + ib];
        if (ib == 0) {
            out.d_super = d * 0.125f;
            out.reserved = 0u;
        }
        out.sc[ib] = blk[74 + ib]; // lo nib = s0, hi nib = s1
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx]);
            const uint8_t sb = sgn[l];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(encode_iq2_val(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (QTYPE == 29) { // IQ1_M (56 B) -> Mode 5 (R4_IQ1_16)
        const uint8_t* blk = src + b_idx * 56;
        const uint8_t* qs = blk + ib * 4;
        const uint8_t* qh = blk + 32 + ib * 2;
        const uint16_t s0w = rd_u16_ua(blk + 48);
        const uint16_t s1w = rd_u16_ua(blk + 50);
        const uint16_t s2w = rd_u16_ua(blk + 52);
        const uint16_t s3w = rd_u16_ua(blk + 54);
        if (ib == 0) {
            const uint16_t d_bits = static_cast<uint16_t>(
                (s0w >> 12) | ((s1w >> 8) & 0x00F0u) | ((s2w >> 4) & 0x0F00u) | (s3w & 0xF000u));
            out.d_super = __half2float(__ushort_as_half(d_bits)) * 0.125f;
            out.reserved = 0u;
        }
        const uint16_t sw = (ib < 2) ? s0w : ((ib < 4) ? s1w : ((ib < 6) ? s2w : s3w));
        const int sh = 6 * (ib & 1);
        const uint8_t sc0 = static_cast<uint8_t>((sw >> sh) & 7u);
        const uint8_t sc1 = static_cast<uint8_t>((sw >> (sh + 3)) & 7u);
        out.sc[ib] = static_cast<uint8_t>(sc0 | (sc1 << 4));
        const uint32_t idxs[4] = {
            static_cast<uint32_t>(qs[0]) | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u),
            static_cast<uint32_t>(qs[1]) | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u),
            static_cast<uint32_t>(qs[2]) | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u),
            static_cast<uint32_t>(qs[3]) | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u),
        };
        const bool neg_d[4] = {
            (qh[0] & 0x08u) != 0u, (qh[0] & 0x80u) != 0u,
            (qh[1] & 0x08u) != 0u, (qh[1] & 0x80u) != 0u,
        };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gv2 = strata::nemochonk::iq::c_iq1s_grid.load_u2(idxs[l]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>((gv2.x >> (8 * j)) & 0xFFu);
                const int8_t v1 = static_cast<int8_t>((gv2.y >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(encode_iq1_val(v0, neg_d[l]));
                q[l * 8 + j + 4] = static_cast<uint8_t>(encode_iq1_val(v1, neg_d[l]));
            }
        }
    }

    pack_subblock32(reinterpret_cast<uint32_t*>(out.qs + ib * 16), q);
}

// ============================================================================
// 2. Hardware 1-Cycle / 4-Cycle Zero-LUT Decode Primitives
// ============================================================================
template <int MODE>
__device__ __forceinline__ uint32_t decode_r4_nib4(uint32_t nib4) {
    if constexpr (MODE == R4_IQ3S_32) {
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x07050301u, 0x0F0D0B09u, idx);
        const uint32_t neg = __byte_perm(0xF9FBFDFFu, 0xF1F3F5F7u, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return (pos & ~msk) | (neg & msk);
    } else if constexpr (MODE == R4_IQ3XXS_32) {
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x0E0A0602u, 0x1F1A1612u, idx);
        const uint32_t neg = __byte_perm(0xF2F6FAFEu, 0xE1E6EAEEu, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return (pos & ~msk) | (neg & msk);
    } else if constexpr (MODE == R4_IQ2_32 || MODE == R4_IQ2_16) {
        return __byte_perm(0x08F8E7D5u, 0x00002B19u, nib4);
    } else { // R4_IQ1_32 || R4_IQ1_16
        return __byte_perm(0x01FFF9F7u, 0x00000907u, nib4);
    }
}

// ============================================================================
// 3. 32-Val Subblock 3-Stage cp.async.cg INT8 TC GEMM (Modes 0..3, 1x m16n8k32)
//    1 LDS.32/row, 0 SMEM LUTs, 0 dmin/xs terms, 0 spills on SM75..SM120a!
// ============================================================================
template <int MODE, int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_r4_32_tc_3stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c0 = SPLIT_K ? (sk * c_per) : 0;
    const int c1 = SPLIT_K ? min(chunks, c0 + c_per) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = SPLIT_K
        ? (y + (static_cast<size_t>(sk) * T + t_base) * n_out)
        : (y + static_cast<size_t>(t_base) * n_out);

    if (SPLIT_K && c0 >= c1) {
        pdl::wait();
        pdl::trigger();
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T_cur * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_r4_32_tc_3stage SMEM <= 48 KiB");

    float (*null_xs)[8][BN] = nullptr;
    if (c0 < c1)     cp_async_exact_wide<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, c0, tid);
    if (c0 + 1 < c1) cp_async_exact_wide<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, c0 + 1, tid);
    pdl::wait();
    pdl::trigger();
    if (c0 < c1)     stage_act_k256<3, BN, false>(xq_tile, c0,     0, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
    if (c0 + 1 < c1) stage_act_k256<3, BN, false>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_exact_wide<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, false>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
        }

        constexpr bool HOIST_ACT = (RM > 1) && (NTILES <= 2);
        constexpr int HOIST_N = HOIST_ACT ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (HOIST_ACT) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const float ds0 = v0 ? ((*reinterpret_cast<const float*>(blk0)) * tc16_i32_to_f32(static_cast<int>(blk0[4 + b]))) : 0.0f;
            const float ds1 = v1 ? ((*reinterpret_cast<const float*>(blk1)) * tc16_i32_to_f32(static_cast<int>(blk1[4 + b]))) : 0.0f;
            const uint32_t raw0 = v0 ? smem_u32_a4(blk0 + 16 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? smem_u32_a4(blk1 + 16 + b * 16 + tig * 4) : 0u;
            const uint32_t a0 = decode_r4_nib4<MODE>(raw0);
            const uint32_t a2 = decode_r4_nib4<MODE>(raw0 >> 16);
            const uint32_t a1 = decode_r4_nib4<MODE>(raw1);
            const uint32_t a3 = decode_r4_nib4<MODE>(raw1 >> 16);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (HOIST_ACT) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 4. 16-Val Subblock 3-Stage cp.async.cg INT8 TC GEMM (Modes 4 & 5: IQ2_XS/S, IQ1_M)
//    Exact per-16 subblock scale via 2x mma.m16n8k16 + 1-cycle __byte_perm, 0 spills!
// ============================================================================
template <int MODE, int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_r4_16_tc_3stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int c_per = SPLIT_K ? ((chunks + num_splits - 1) / num_splits) : chunks;
    const int c0 = SPLIT_K ? (sk * c_per) : 0;
    const int c1 = SPLIT_K ? min(chunks, c0 + c_per) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = SPLIT_K
        ? (y + (static_cast<size_t>(sk) * T + t_base) * n_out)
        : (y + static_cast<size_t>(t_base) * n_out);

    if (SPLIT_K && c0 >= c1) {
        pdl::wait();
        pdl::trigger();
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T_cur * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_r4_16_tc_3stage SMEM <= 48 KiB");

    float (*null_xs)[8][BN] = nullptr;
    if (c0 < c1)     cp_async_exact_wide<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, c0, tid);
    if (c0 + 1 < c1) cp_async_exact_wide<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, c0 + 1, tid);
    pdl::wait();
    pdl::trigger();
    if (c0 < c1)     stage_act_k256<3, BN, false>(xq_tile, c0,     0, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
    if (c0 + 1 < c1) stage_act_k256<3, BN, false>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            cp_async_exact_wide<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            stage_act_k256<3, BN, false>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
        }

        constexpr bool HOIST_ACT = (RM > 1) && (NTILES <= 2);
        constexpr int HOIST_N = HOIST_ACT ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (HOIST_ACT) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const float d0_sup = v0 ? *reinterpret_cast<const float*>(blk0) : 0.0f;
            const float d1_sup = v1 ? *reinterpret_cast<const float*>(blk1) : 0.0f;
            const uint8_t scb0 = v0 ? blk0[4 + b] : 0u;
            const uint8_t scb1 = v1 ? blk1[4 + b] : 0u;
            const int s0_lo = 1 + 2 * static_cast<int>(scb0 & 0x0Fu);
            const int s0_hi = 1 + 2 * static_cast<int>(scb0 >> 4);
            const int s1_lo = 1 + 2 * static_cast<int>(scb1 & 0x0Fu);
            const int s1_hi = 1 + 2 * static_cast<int>(scb1 >> 4);
            const uint32_t raw0 = v0 ? smem_u32_a4(blk0 + 16 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? smem_u32_a4(blk1 + 16 + b * 16 + tig * 4) : 0u;
            const uint32_t a0 = decode_r4_nib4<MODE>(raw0);
            const uint32_t a2 = decode_r4_nib4<MODE>(raw0 >> 16);
            const uint32_t a1 = decode_r4_nib4<MODE>(raw1);
            const uint32_t a3 = decode_r4_nib4<MODE>(raw1 >> 16);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (HOIST_ACT) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t dl[4] = {0, 0, 0, 0};
                int32_t dh[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(dl, a0, a1, b0_v);
                mma_s8_m16n8k16(dh, a2, a3, b1_v);
                // Exact integer scale merging before single float FMA!
                const int32_t mm0 = s0_lo * dl[0] + s0_hi * dh[0];
                const int32_t mm1 = s0_lo * dl[1] + s0_hi * dh[1];
                const int32_t mm2 = s1_lo * dl[2] + s1_hi * dh[2];
                const int32_t mm3 = s1_lo * dl[3] + s1_hi * dh[3];
                acc[rm][nt][0] = fmaf(d0_sup * dx0_v, tc16_i32_to_f32(mm0), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0_sup * dx1_v, tc16_i32_to_f32(mm1), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1_sup * dx0_v, tc16_i32_to_f32(mm2), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1_sup * dx1_v, tc16_i32_to_f32(mm3), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 5. Fused R4 Gate + Up + SwiGLU -> Q8_1 (SM80+, T=4..32, zero intermediate HBM!)
// ============================================================================
template <int MODE, int NTILES>
__global__ void __launch_bounds__(256) k_r4_ffn_gu_swiglu_q8_1(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int RM = 2;
    constexpr int BM = 32;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    Q81Block* const y_q8_tile = y_q8 + static_cast<size_t>(t_base) * static_cast<size_t>(n_out >> 5);

    __shared__ alignas(16) uint8_t sw_g[3][BM][144];
    __shared__ alignas(16) uint8_t sw_u[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw_g) + sizeof(sw_u) + sizeof(u) <= 49152u, "k_r4_ffn_gu_swiglu_q8_1 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_weights = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const size_t woff = static_cast<size_t>(gr) * rbytes +
                                    static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                const unsigned sg_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sw_g[slot][lr][w_seg * 16]));
                const unsigned su_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sw_u[slot][lr][w_seg * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;"
                             :: "r"(sg_addr), "l"(wg + woff) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;"
                             :: "r"(su_addr), "l"(wu + woff) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float (*null_xs)[8][BN] = nullptr;
    if (chunks > 0) stage_weights(0, 0);
    if (chunks > 1) stage_weights(1, 1);
    pdl::wait();
    pdl::trigger();
    if (chunks > 0) stage_act_k256<3, BN, false>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
    if (chunks > 1) stage_act_k256<3, BN, false>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);

    float acc_g[RM][NTILES][4] = {};
    float acc_u[RM][NTILES][4] = {};
    const int b = warp;
    int slot = 0;
    constexpr bool IS_16 = (MODE == R4_IQ2_16 || MODE == R4_IQ1_16);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_weights(chunk + 2, nslot);
            stage_act_k256<3, BN, false>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, null_xs);
        }

        uint32_t b0[NTILES], b1[NTILES];
        if constexpr (MODE >= R4_IQ2_32) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            // Gate
            {
                const uint8_t* blk0 = sw_g[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_g[slot][rm * 16 + g + 8];
                const float d0_sup = *reinterpret_cast<const float*>(blk0);
                const float d1_sup = *reinterpret_cast<const float*>(blk1);
                const uint8_t scb0 = blk0[4 + b];
                const uint8_t scb1 = blk1[4 + b];
                const uint32_t raw0 = smem_u32_a4(blk0 + 16 + b * 16 + tig * 4);
                const uint32_t raw1 = smem_u32_a4(blk1 + 16 + b * 16 + tig * 4);
                const uint32_t a0 = decode_r4_nib4<MODE>(raw0);
                const uint32_t a2 = decode_r4_nib4<MODE>(raw0 >> 16);
                const uint32_t a1 = decode_r4_nib4<MODE>(raw1);
                const uint32_t a3 = decode_r4_nib4<MODE>(raw1 >> 16);
                if constexpr (!IS_16) {
                    const float ds0 = d0_sup * tc16_i32_to_f32(static_cast<int>(scb0));
                    const float ds1 = d1_sup * tc16_i32_to_f32(static_cast<int>(scb1));
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v, b1_v;
                        if constexpr (MODE >= R4_IQ2_32) {
                            b0_v = b0[nt]; b1_v = b1[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                            b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                        }
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][nt * 8 + 2 * tig]);
                        const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                        acc_g[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), acc_g[rm][nt][0]);
                        acc_g[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), acc_g[rm][nt][1]);
                        acc_g[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), acc_g[rm][nt][2]);
                        acc_g[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), acc_g[rm][nt][3]);
                    }
                } else {
                    const int s0_lo = 1 + 2 * static_cast<int>(scb0 & 0x0Fu);
                    const int s0_hi = 1 + 2 * static_cast<int>(scb0 >> 4);
                    const int s1_lo = 1 + 2 * static_cast<int>(scb1 & 0x0Fu);
                    const int s1_hi = 1 + 2 * static_cast<int>(scb1 >> 4);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][nt * 8 + 2 * tig]);
                        const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                        int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(dl, a0, a1, b0[nt]);
                        mma_s8_m16n8k16(dh, a2, a3, b1[nt]);
                        acc_g[rm][nt][0] = fmaf(d0_sup * dx0_v, tc16_i32_to_f32(s0_lo * dl[0] + s0_hi * dh[0]), acc_g[rm][nt][0]);
                        acc_g[rm][nt][1] = fmaf(d0_sup * dx1_v, tc16_i32_to_f32(s0_lo * dl[1] + s0_hi * dh[1]), acc_g[rm][nt][1]);
                        acc_g[rm][nt][2] = fmaf(d1_sup * dx0_v, tc16_i32_to_f32(s1_lo * dl[2] + s1_hi * dh[2]), acc_g[rm][nt][2]);
                        acc_g[rm][nt][3] = fmaf(d1_sup * dx1_v, tc16_i32_to_f32(s1_lo * dl[3] + s1_hi * dh[3]), acc_g[rm][nt][3]);
                    }
                }
            }
            // Up
            {
                const uint8_t* blk0 = sw_u[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_u[slot][rm * 16 + g + 8];
                const float d0_sup = *reinterpret_cast<const float*>(blk0);
                const float d1_sup = *reinterpret_cast<const float*>(blk1);
                const uint8_t scb0 = blk0[4 + b];
                const uint8_t scb1 = blk1[4 + b];
                const uint32_t raw0 = smem_u32_a4(blk0 + 16 + b * 16 + tig * 4);
                const uint32_t raw1 = smem_u32_a4(blk1 + 16 + b * 16 + tig * 4);
                const uint32_t a0 = decode_r4_nib4<MODE>(raw0);
                const uint32_t a2 = decode_r4_nib4<MODE>(raw0 >> 16);
                const uint32_t a1 = decode_r4_nib4<MODE>(raw1);
                const uint32_t a3 = decode_r4_nib4<MODE>(raw1 >> 16);
                if constexpr (!IS_16) {
                    const float ds0 = d0_sup * tc16_i32_to_f32(static_cast<int>(scb0));
                    const float ds1 = d1_sup * tc16_i32_to_f32(static_cast<int>(scb1));
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v, b1_v;
                        if constexpr (MODE >= R4_IQ2_32) {
                            b0_v = b0[nt]; b1_v = b1[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                            b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                        }
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][nt * 8 + 2 * tig]);
                        const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                        acc_u[rm][nt][0] = fmaf(ds0 * dx0_v, tc16_i32_to_f32(d[0]), acc_u[rm][nt][0]);
                        acc_u[rm][nt][1] = fmaf(ds0 * dx1_v, tc16_i32_to_f32(d[1]), acc_u[rm][nt][1]);
                        acc_u[rm][nt][2] = fmaf(ds1 * dx0_v, tc16_i32_to_f32(d[2]), acc_u[rm][nt][2]);
                        acc_u[rm][nt][3] = fmaf(ds1 * dx1_v, tc16_i32_to_f32(d[3]), acc_u[rm][nt][3]);
                    }
                } else {
                    const int s0_lo = 1 + 2 * static_cast<int>(scb0 & 0x0Fu);
                    const int s0_hi = 1 + 2 * static_cast<int>(scb0 >> 4);
                    const int s1_lo = 1 + 2 * static_cast<int>(scb1 & 0x0Fu);
                    const int s1_hi = 1 + 2 * static_cast<int>(scb1 >> 4);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][nt * 8 + 2 * tig]);
                        const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                        int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(dl, a0, a1, b0[nt]);
                        mma_s8_m16n8k16(dh, a2, a3, b1[nt]);
                        acc_u[rm][nt][0] = fmaf(d0_sup * dx0_v, tc16_i32_to_f32(s0_lo * dl[0] + s0_hi * dh[0]), acc_u[rm][nt][0]);
                        acc_u[rm][nt][1] = fmaf(d0_sup * dx1_v, tc16_i32_to_f32(s0_lo * dl[1] + s0_hi * dh[1]), acc_u[rm][nt][1]);
                        acc_u[rm][nt][2] = fmaf(d1_sup * dx0_v, tc16_i32_to_f32(s1_lo * dl[2] + s1_hi * dh[2]), acc_u[rm][nt][2]);
                        acc_u[rm][nt][3] = fmaf(d1_sup * dx1_v, tc16_i32_to_f32(s1_lo * dl[3] + s1_hi * dh[3]), acc_u[rm][nt][3]);
                    }
                }
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // Reduce gate & up across warps into sw_g[0]/sw_u[0] FP32 scratch -> SwiGLU -> Q8_1!
    float (*red_g)[32] = reinterpret_cast<float (*)[32]>(sw_g[0]);
    float (*red_u)[32] = reinterpret_cast<float (*)[32]>(sw_u[0]);

#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            u.red[warp][t0][g]     = acc_g[rm][nt][0];
            u.red[warp][t1][g]     = acc_g[rm][nt][1];
            u.red[warp][t0][g + 8] = acc_g[rm][nt][2];
            u.red[warp][t1][g + 8] = acc_g[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float s = u.red[0][tk][lr] + u.red[1][tk][lr] + u.red[2][tk][lr] + u.red[3][tk][lr] +
                      u.red[4][tk][lr] + u.red[5][tk][lr] + u.red[6][tk][lr] + u.red[7][tk][lr];
            red_g[tk][rm * 16 + lr] = s;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            u.red[warp][t0][g]     = acc_u[rm][nt][0];
            u.red[warp][t1][g]     = acc_u[rm][nt][1];
            u.red[warp][t0][g + 8] = acc_u[rm][nt][2];
            u.red[warp][t1][g + 8] = acc_u[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float s = u.red[0][tk][lr] + u.red[1][tk][lr] + u.red[2][tk][lr] + u.red[3][tk][lr] +
                      u.red[4][tk][lr] + u.red[5][tk][lr] + u.red[6][tk][lr] + u.red[7][tk][lr];
            red_u[tk][rm * 16 + lr] = s;
        }
    }
    __syncthreads();

    // Each warp handles one token tk (or two tokens for NTILES=2) and quantizes 32 channels -> 1 Q81Block!
    const int n_out_blks = n_out >> 5;
    const int out_blk = m0 >> 5;
    for (int tk = warp; tk < T_cur; tk += 8) {
        const float gv = red_g[tk][lane];
        const float uv = red_u[tk][lane];
        const float val = (gv / (1.0f + __expf(-gv))) * uv;
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = __float2int_rn(val * inv_d);
        const int8_t q8 = static_cast<int8_t>(max(-127, min(127, qi)));
        int qsum = static_cast<int>(q8);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        Q81Block& ob = y_q8_tile[static_cast<size_t>(tk) * n_out_blks + out_blk];
        ob.qs[lane] = q8;
        if (lane == 0) {
            ob.ds = __floats2half2_rn(d, d * static_cast<float>(qsum));
        }
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 6. Fast __dp4a GEMV / Multi-T Kernel for V100 (sm_70) & Pascal (sm_61)
//    1 warp per output row, 4 threads per 32-weight subblock -> 100% coalesced!
// ============================================================================
template <int MODE, int MAX_T>
__global__ void __launch_bounds__(256) k_r4_dp4a_gemv(
    const RepackR4Block* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_in, int n_out, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= n_out) return;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const RepackR4Block* row_ptr = weights + static_cast<size_t>(row) * chunks;
    const int b = lane >> 2;   // subblock 0..7
    const int j = lane & 3;    // word 0..3 within subblock
    constexpr bool IS_16 = (MODE == R4_IQ2_16 || MODE == R4_IQ1_16);

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int c = 0; c < chunks; ++c) {
        const RepackR4Block& blk = row_ptr[c];
        const float d_sup = __ldg(&blk.d_super);
        const uint8_t scb = __ldg(&blk.sc[b]);
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + b * 16 + j * 4));
        const uint32_t w_lo = decode_r4_nib4<MODE>(raw);
        const uint32_t w_hi = decode_r4_nib4<MODE>(raw >> 16);
        const int xblk_idx = c * 8 + b;
        if constexpr (!IS_16) {
            const float ds = d_sup * static_cast<float>(static_cast<int>(scb));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const Q81Block& xb = xq[static_cast<size_t>(t) * nb32 + xblk_idx];
                    const float dx = __low2float(__ldg(&xb.ds));
                    const uint32_t x_lo = __ldg(reinterpret_cast<const uint32_t*>(xb.qs + j * 4));
                    const uint32_t x_hi = __ldg(reinterpret_cast<const uint32_t*>(xb.qs + 16 + j * 4));
                    int dp = tc16_dp4a(static_cast<int>(w_lo), static_cast<int>(x_lo), 0);
                    dp = tc16_dp4a(static_cast<int>(w_hi), static_cast<int>(x_hi), dp);
                    acc[t] = fmaf(ds * dx, static_cast<float>(dp), acc[t]);
                }
            }
        } else {
            const int s_lo = 1 + 2 * static_cast<int>(scb & 0x0Fu);
            const int s_hi = 1 + 2 * static_cast<int>(scb >> 4);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const Q81Block& xb = xq[static_cast<size_t>(t) * nb32 + xblk_idx];
                    const float dx = __low2float(__ldg(&xb.ds));
                    const uint32_t x_lo = __ldg(reinterpret_cast<const uint32_t*>(xb.qs + j * 4));
                    const uint32_t x_hi = __ldg(reinterpret_cast<const uint32_t*>(xb.qs + 16 + j * 4));
                    const int d0 = tc16_dp4a(static_cast<int>(w_lo), static_cast<int>(x_lo), 0);
                    const int d1 = tc16_dp4a(static_cast<int>(w_hi), static_cast<int>(x_hi), 0);
                    acc[t] = fmaf(d_sup * dx, static_cast<float>(s_lo * d0 + s_hi * d1), acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float s = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) {
                y[static_cast<size_t>(t) * n_out + row] = s;
            }
        }
    }
}

// ============================================================================
// 7. Ultra-Fast R4 -> FP16 / BF16 Tile Dequant (for V100 FP16 TC & Fast Prefill!)
//    1 thread decodes 8 weights (1 uint32_t load -> 8 half/bf16 stores)
// ============================================================================
template <int MODE, bool TO_BF16>
__global__ void __launch_bounds__(256) k_dequant_r4_tile(
    const RepackR4Block* __restrict__ src, void* __restrict__ dst_void,
    int row0, int tile_n, int n_in) {
    const int chunks = n_in >> 8;
    const int64_t total_words = static_cast<int64_t>(tile_n) * static_cast<int64_t>(chunks) * 32;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (wid >= total_words) return;

    const int local_row = static_cast<int>(wid / (chunks * 32));
    const int rem = static_cast<int>(wid - static_cast<int64_t>(local_row) * (chunks * 32));
    const int c = rem >> 5;
    const int w_in_blk = rem & 31;
    const int b = w_in_blk >> 2;
    const int j = w_in_blk & 3;

    const RepackR4Block& blk = src[static_cast<size_t>(row0 + local_row) * chunks + c];
    const float d_sup = __ldg(&blk.d_super);
    const uint8_t scb = __ldg(&blk.sc[b]);
    const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + b * 16 + j * 4));
    const uint32_t w_lo = decode_r4_nib4<MODE>(raw);
    const uint32_t w_hi = decode_r4_nib4<MODE>(raw >> 16);

    constexpr bool IS_16 = (MODE == R4_IQ2_16 || MODE == R4_IQ1_16);
    const float ds_lo = IS_16 ? (d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb & 0x0Fu)))
                              : (d_sup * static_cast<float>(static_cast<int>(scb)));
    const float ds_hi = IS_16 ? (d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb >> 4)))
                              : ds_lo;

    const size_t base_out = static_cast<size_t>(local_row) * n_in + static_cast<size_t>(c) * 256 +
                            static_cast<size_t>(b) * 32 + static_cast<size_t>(j) * 4;
    if constexpr (TO_BF16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        auto* out = static_cast<__nv_bfloat16*>(dst_void);
        __nv_bfloat162 lo0 = __floats2bfloat162_rn(
            ds_lo * static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu)),
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu)));
        __nv_bfloat162 lo1 = __floats2bfloat162_rn(
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu)),
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu)));
        __nv_bfloat162 hi0 = __floats2bfloat162_rn(
            ds_hi * static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu)),
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu)));
        __nv_bfloat162 hi1 = __floats2bfloat162_rn(
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu)),
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu)));
        *reinterpret_cast<uint2*>(out + base_out) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
        *reinterpret_cast<uint2*>(out + base_out + 16) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
#endif
    } else {
        auto* out = static_cast<__half*>(dst_void);
        __half2 lo0 = __floats2half2_rn(
            ds_lo * static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu)),
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu)));
        __half2 lo1 = __floats2half2_rn(
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu)),
            ds_lo * static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu)));
        __half2 hi0 = __floats2half2_rn(
            ds_hi * static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu)),
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu)));
        __half2 hi1 = __floats2half2_rn(
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu)),
            ds_hi * static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu)));
        *reinterpret_cast<uint2*>(out + base_out) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
        *reinterpret_cast<uint2*>(out + base_out + 16) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
    }
}

} // namespace detail

// ============================================================================
// Public Launchers
// ============================================================================

inline bool launch_repack_iq_to_r4(int qtype, const void* src, void* dst,
                                   int n_in, int n_out, cudaStream_t s) {
    if (!src || !dst || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return false;
    const int64_t total_blocks = static_cast<int64_t>(n_out) * static_cast<int64_t>(n_in >> 8);
    const int64_t total_subs = total_blocks * 8;
    const unsigned grid = static_cast<unsigned>((total_subs + 255) / 256);
    const auto* sp = static_cast<const uint8_t*>(src);
    auto* dp = static_cast<RepackR4Block*>(dst);
    switch (qtype) {
    case 21: detail::k_repack_iq_to_r4<21><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 18: detail::k_repack_iq_to_r4<18><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 16: detail::k_repack_iq_to_r4<16><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 19: detail::k_repack_iq_to_r4<19><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 17: detail::k_repack_iq_to_r4<17><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 22: detail::k_repack_iq_to_r4<22><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    case 29: detail::k_repack_iq_to_r4<29><<<grid, 256, 0, s>>>(sp, dp, total_blocks); break;
    default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_r4_tc(int mode, const void* weights, const void* x_q8_1, float* y,
                         float* scratch, size_t scratch_floats,
                         int K, int N, int T, int sm_major, int sm_minor, int sm_count,
                         cudaStream_t s) {
    if (mode < 0 || mode > 5 || !weights || !x_q8_1 || !y) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    if (sm_major < 7 || (sm_major == 7 && sm_minor < 5)) return false;

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const detail::Q81Block*>(x_q8_1);
    const int chunks = K >> 8;

    // Arch-aware Split-K for high-SM saturation:
    // - Ampere sm_86 (82 SMs): BM=64, SK=3 on N=6144..6656, K>=16384 -> 312 CTAs = 1.90 full waves at 2 CTAs/SM + 2x act reuse!
    if (sm_major == 8 && sm_minor == 6 && T <= 16 && scratch != nullptr &&
        N >= 6144 && N <= 6656 && (N & 3) == 0 && K >= 16384 && chunks >= 32) {
        constexpr int sk = 3;
        if (sk > 1 && static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) <= scratch_floats) {
            const unsigned gx64 = static_cast<unsigned>((N + 63) / 64);
            const unsigned usk = static_cast<unsigned>(sk);
#define R4_LAUNCH_SK64(fn, M) do {     if (T <= 8) pdl::launch(fn<M, 4, 1, true>, dim3(gx64, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk);     else        pdl::launch(fn<M, 4, 2, true>, dim3(gx64, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk); } while (0)
            switch (mode) {
            case R4_IQ3S_32:   R4_LAUNCH_SK64(detail::k_r4_32_tc_3stage, R4_IQ3S_32);   break;
            case R4_IQ3XXS_32: R4_LAUNCH_SK64(detail::k_r4_32_tc_3stage, R4_IQ3XXS_32); break;
            case R4_IQ2_32:    R4_LAUNCH_SK64(detail::k_r4_32_tc_3stage, R4_IQ2_32);    break;
            case R4_IQ1_32:    R4_LAUNCH_SK64(detail::k_r4_32_tc_3stage, R4_IQ1_32);    break;
            case R4_IQ2_16:    R4_LAUNCH_SK64(detail::k_r4_16_tc_3stage, R4_IQ2_16);    break;
            case R4_IQ1_16:    R4_LAUNCH_SK64(detail::k_r4_16_tc_3stage, R4_IQ1_16);    break;
            }
#undef R4_LAUNCH_SK64
            const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
            pdl::launch(detail::k_tc16_splitk_reduce_f4<0>, dim3((tot4 + 255u) / 256u), dim3(256), 0, s, scratch, y, N, T, sk);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    // Arch-aware Split-K for high-SM saturation (Blackwell BW_BIG 170 SMs, Ada 128 SMs, Ampere 82 SMs on narrow N)
    if (T <= 16 && scratch != nullptr && (N & 3) == 0 && chunks >= 16) {
        const int n_tiles16 = (N + 15) / 16;
        int sk = 1;
        if (N <= 1024 && sm_count >= 64) {
            sk = std::min(chunks / 4, std::max(2, sm_count / std::max(1, n_tiles16)));
            if (sk > 6) sk = 6;
        } else if (sm_count >= 128 && N <= 6656 && K >= 16384 && chunks >= 32) {
            sk = 2;
        }
        if (sk > 1 && static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) <= scratch_floats) {
            const unsigned gx = static_cast<unsigned>(n_tiles16);
            const unsigned usk = static_cast<unsigned>(sk);
#define R4_LAUNCH_SK(fn, M) do { \
    if (T <= 8) pdl::launch(fn<M, 1, 1, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk); \
    else        pdl::launch(fn<M, 1, 2, true>, dim3(gx, 1, usk), dim3(256), 0, s, w, x, scratch, K, N, T, sk); \
} while (0)
            switch (mode) {
            case R4_IQ3S_32:   R4_LAUNCH_SK(detail::k_r4_32_tc_3stage, R4_IQ3S_32);   break;
            case R4_IQ3XXS_32: R4_LAUNCH_SK(detail::k_r4_32_tc_3stage, R4_IQ3XXS_32); break;
            case R4_IQ2_32:    R4_LAUNCH_SK(detail::k_r4_32_tc_3stage, R4_IQ2_32);    break;
            case R4_IQ1_32:    R4_LAUNCH_SK(detail::k_r4_32_tc_3stage, R4_IQ1_32);    break;
            case R4_IQ2_16:    R4_LAUNCH_SK(detail::k_r4_16_tc_3stage, R4_IQ2_16);    break;
            case R4_IQ1_16:    R4_LAUNCH_SK(detail::k_r4_16_tc_3stage, R4_IQ1_16);    break;
            }
#undef R4_LAUNCH_SK
            const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
            pdl::launch(detail::k_tc16_splitk_reduce_f4<0>, dim3((tot4 + 255u) / 256u), dim3(256), 0, s, scratch, y, N, T, sk);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    // Main tile geometry:
    // - For T > 16 (C32 batching & T=64 Wide-64 suffix verify), use BM=16, BN=32 (RM=1, NTILES=4) on SM80+:
    //   same 16 accumulators as BM=32/BN=16 (0 register spills!), 33.75 KiB SMEM, HALF the weight reads!
    // - For T <= 16, use BM=32 (RM=2) for N >= 4096 (high activation reuse), BM=16 (RM=1) for smaller N.
    const bool use_bm32 = (N >= 4096) && (sm_major >= 8);
    const unsigned gx16 = static_cast<unsigned>((N + 15) / 16);
    const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);

#define R4_LAUNCH_MAIN(fn, M) do { \
    if (T > 16 && sm_major >= 8) { \
        pdl::launch(fn<M, 1, 4, false>, dim3(gx16, gy32), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else if (use_bm32) { \
        if (T <= 8) pdl::launch(fn<M, 2, 1, false>, dim3(gx32, 1),    dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else        pdl::launch(fn<M, 2, 2, false>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8) pdl::launch(fn<M, 1, 1, false>, dim3(gx16, 1),    dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else        pdl::launch(fn<M, 1, 2, false>, dim3(gx16, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
} while (0)

    switch (mode) {
    case R4_IQ3S_32:   R4_LAUNCH_MAIN(detail::k_r4_32_tc_3stage, R4_IQ3S_32);   break;
    case R4_IQ3XXS_32: R4_LAUNCH_MAIN(detail::k_r4_32_tc_3stage, R4_IQ3XXS_32); break;
    case R4_IQ2_32:    R4_LAUNCH_MAIN(detail::k_r4_32_tc_3stage, R4_IQ2_32);    break;
    case R4_IQ1_32:    R4_LAUNCH_MAIN(detail::k_r4_32_tc_3stage, R4_IQ1_32);    break;
    case R4_IQ2_16:    R4_LAUNCH_MAIN(detail::k_r4_16_tc_3stage, R4_IQ2_16);    break;
    case R4_IQ1_16:    R4_LAUNCH_MAIN(detail::k_r4_16_tc_3stage, R4_IQ1_16);    break;
    default: return false;
    }
#undef R4_LAUNCH_MAIN
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_r4_ffn_gu_swiglu_q8_1(int mode, const void* wg, const void* wu,
                                         const void* x_q8_1, void* y_q8_1,
                                         int K, int N, int T, int sm_major, cudaStream_t s) {
    if (sm_major < 8 || mode < 0 || mode > 5 || !wg || !wu || !x_q8_1 || !y_q8_1) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || (N & 31) != 0 || T < 4 || T > 32) return false;
    if ((reinterpret_cast<uintptr_t>(wg) & 15u) != 0 || (reinterpret_cast<uintptr_t>(wu) & 15u) != 0) return false;

    const auto* wgp = static_cast<const uint8_t*>(wg);
    const auto* wup = static_cast<const uint8_t*>(wu);
    const auto* x = static_cast<const detail::Q81Block*>(x_q8_1);
    auto* y = static_cast<detail::Q81Block*>(y_q8_1);
    const unsigned gx = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);

#define R4_LAUNCH_FUSED(M) do { \
    if (T <= 8) pdl::launch(detail::k_r4_ffn_gu_swiglu_q8_1<M, 1>, dim3(gx, 1),    dim3(256), 0, s, wgp, wup, x, y, K, N, T); \
    else        pdl::launch(detail::k_r4_ffn_gu_swiglu_q8_1<M, 2>, dim3(gx, gy16), dim3(256), 0, s, wgp, wup, x, y, K, N, T); \
} while (0)

    switch (mode) {
    case R4_IQ3S_32:   R4_LAUNCH_FUSED(R4_IQ3S_32);       break;
    case R4_IQ3XXS_32: R4_LAUNCH_FUSED(R4_IQ3XXS_32);     break;
    case R4_IQ2_32:    R4_LAUNCH_FUSED(R4_IQ2_32);        break;
    case R4_IQ1_32:    R4_LAUNCH_FUSED(R4_IQ1_32);        break;
    case R4_IQ2_16:    R4_LAUNCH_FUSED(R4_IQ2_16);        break;
    case R4_IQ1_16:    R4_LAUNCH_FUSED(R4_IQ1_16);        break;
    default: return false;
    }
#undef R4_LAUNCH_FUSED
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_r4_dp4a(int mode, const void* weights, const void* x_q8_1, float* y,
                           int K, int N, int T, cudaStream_t s) {
    if (mode < 0 || mode > 5 || !weights || !x_q8_1 || !y) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 16) return false;
    const auto* wp = static_cast<const RepackR4Block*>(weights);
    const auto* xp = static_cast<const detail::Q81Block*>(x_q8_1);
    const unsigned grid = static_cast<unsigned>((N + 7) / 8);
    const int nb32 = K >> 5;

    // Tile T > 4 in chunks of 4 tokens so max register count stays tiny (0 stack/local spills on sm_61/sm_70!)
#define R4_LAUNCH_DP4A(M) do { \
    if (T == 1) { \
        detail::k_r4_dp4a_gemv<M, 1><<<grid, 256, 0, s>>>(wp, xp, y, K, N, 1); \
    } else { \
        for (int t0 = 0; t0 < T; t0 += 4) { \
            const int tc = (T - t0 < 4) ? (T - t0) : 4; \
            detail::k_r4_dp4a_gemv<M, 4><<<grid, 256, 0, s>>>( \
                wp, xp + static_cast<size_t>(t0) * nb32, y + static_cast<size_t>(t0) * N, K, N, tc); \
        } \
    } \
} while (0)

    switch (mode) {
    case R4_IQ3S_32:   R4_LAUNCH_DP4A(R4_IQ3S_32);   break;
    case R4_IQ3XXS_32: R4_LAUNCH_DP4A(R4_IQ3XXS_32); break;
    case R4_IQ2_32:    R4_LAUNCH_DP4A(R4_IQ2_32);    break;
    case R4_IQ1_32:    R4_LAUNCH_DP4A(R4_IQ1_32);    break;
    case R4_IQ2_16:    R4_LAUNCH_DP4A(R4_IQ2_16);    break;
    case R4_IQ1_16:    R4_LAUNCH_DP4A(R4_IQ1_16);    break;
    default: return false;
    }
#undef R4_LAUNCH_DP4A
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_dequant_r4_tile_fp16(int mode, const void* weights, __half* dst,
                                        int row0, int tile_n, int K, cudaStream_t s) {
    if (mode < 0 || mode > 5 || !weights || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0) return false;
    const auto* wp = static_cast<const RepackR4Block*>(weights);
    const int64_t total_words = static_cast<int64_t>(tile_n) * static_cast<int64_t>(K >> 8) * 32;
    const unsigned grid = static_cast<unsigned>((total_words + 255) / 256);
    switch (mode) {
    case R4_IQ3S_32:   detail::k_dequant_r4_tile<R4_IQ3S_32,   false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ3XXS_32: detail::k_dequant_r4_tile<R4_IQ3XXS_32, false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ2_32:    detail::k_dequant_r4_tile<R4_IQ2_32,    false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ1_32:    detail::k_dequant_r4_tile<R4_IQ1_32,    false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ2_16:    detail::k_dequant_r4_tile<R4_IQ2_16,    false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ1_16:    detail::k_dequant_r4_tile<R4_IQ1_16,    false><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_dequant_r4_tile_bf16(int mode, const void* weights, __nv_bfloat16* dst,
                                        int row0, int tile_n, int K, cudaStream_t s) {
    if (mode < 0 || mode > 5 || !weights || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0) return false;
    const auto* wp = static_cast<const RepackR4Block*>(weights);
    const int64_t total_words = static_cast<int64_t>(tile_n) * static_cast<int64_t>(K >> 8) * 32;
    const unsigned grid = static_cast<unsigned>((total_words + 255) / 256);
    switch (mode) {
    case R4_IQ3S_32:   detail::k_dequant_r4_tile<R4_IQ3S_32,   true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ3XXS_32: detail::k_dequant_r4_tile<R4_IQ3XXS_32, true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ2_32:    detail::k_dequant_r4_tile<R4_IQ2_32,    true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ1_32:    detail::k_dequant_r4_tile<R4_IQ1_32,    true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ2_16:    detail::k_dequant_r4_tile<R4_IQ2_16,    true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    case R4_IQ1_16:    detail::k_dequant_r4_tile<R4_IQ1_16,    true><<<grid, 256, 0, s>>>(wp, dst, row0, tile_n, K); break;
    default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace strata::glimmer::r4
