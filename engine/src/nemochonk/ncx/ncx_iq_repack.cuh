// ncx_iq_repack.cuh - Cleanroom lossless VRAM-headroom IQ* -> 144 B R4 repacker for NemoChonk GSQ-RCO.
// Included by ncx_kernels.cu inside namespace ncx (after ncx_codec.cuh).
//
// Repacks IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S blocks into 16-byte-aligned 144 B / 256-weight
// RepackR4Block tiles (DC_R4_IQ3S_32 .. DC_R4_IQ1_16), eliminating all codebook LUT loads, unaligned
// accesses, and bit-packed sign/scale extraction while remaining 100% mathematically lossless.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

struct alignas(16) RepackR4Block {
    float    d_super;   // Exact FP32 super-scale
    uint8_t  sc[8];     // 32-val modes: odd scale (1..31); 16-val modes: lo/hi nib = s0/s1 (scale = 2*s+1)
    uint32_t reserved;  // 0 (16B alignment)
    uint8_t  qs[128];   // 256 x 4-bit codes packed for 1-load dp4a/mma + 1-cycle __byte_perm decode
};
static_assert(sizeof(RepackR4Block) == 144, "RepackR4Block must be 144 bytes");

namespace r4detail {

__device__ __forceinline__ uint32_t enc_iq2(uint8_t mag, bool neg) {
    // mag in {8, 25, 43} -> (mag >> 4) in {0, 1, 2} -> 0..5 for {-43,-25,-8,+8,+25,+43}
    const uint32_t m = static_cast<uint32_t>(mag >> 4);
    return neg ? (2u - m) : (3u + m);
}

__device__ __forceinline__ uint32_t enc_iq1(int8_t gv, bool neg_delta) {
    // gv in {-1, 0, +1} -> 0..5 for {-9,-7,-1,+1,+7,+9}
    return static_cast<uint32_t>((static_cast<int>(gv) + 1) * 2 + (neg_delta ? 0 : 1));
}

__device__ __forceinline__ void pack_sub32(uint32_t* dst32, const uint8_t q[32]) {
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

template <int SRC_CODE>
__global__ void __launch_bounds__(256) k_repack_iq_to_r4(
    const uint8_t* __restrict__ src, RepackR4Block* __restrict__ dst, int64_t total_blocks) {
    const int64_t sub_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t b_idx = sub_idx >> 3;
    if (b_idx >= total_blocks) return;
    const int ib = static_cast<int>(sub_idx & 7);

    RepackR4Block& out = dst[b_idx];
    uint8_t q[32];

    if constexpr (SRC_CODE == DC_IQ3_S) {
        const uint8_t* blk = src + b_idx * 110;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint8_t hb = blk[66 + ib];
        const uint8_t* sgn = blk + 74 + ib * 4;
        const uint8_t scb = blk[106 + (ib >> 1)];
        const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        if (ib == 0) { out.d_super = d; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * sc4);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(qs[l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(qs[l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t g0 = __ldg(&iqtab::iq3s_grid[i0]);
            const uint32_t g1 = __ldg(&iqtab::iq3s_grid[i1]);
            const uint8_t sb = sgn[l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(((v0 - 1u) >> 1) | ((sb & (1u << j)) ? 8u : 0u));
                q[l * 8 + j + 4] = static_cast<uint8_t>(((v1 - 1u) >> 1) | ((sb & (1u << (j + 4))) ? 8u : 0u));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ3_XXS) {
        const uint8_t* blk = src + b_idx * 98;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint32_t aux = iq_rd32(blk + 66 + ib * 4);
        if (ib == 0) { out.d_super = d * 0.5f; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sb = __ldg(&iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
            const uint32_t g0 = __ldg(&iqtab::iq3xxs_grid[qs[l * 2 + 0]]);
            const uint32_t g1 = __ldg(&iqtab::iq3xxs_grid[qs[l * 2 + 1]]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>((v0 >> 3) | ((sb & (1u << j)) ? 8u : 0u));
                q[l * 8 + j + 4] = static_cast<uint8_t>((v1 >> 3) | ((sb & (1u << (j + 4))) ? 8u : 0u));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ2_XXS) {
        const uint8_t* blk = src + b_idx * 66;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* gidx = blk + 2 + ib * 8;
        const uint32_t aux = iq_rd32(gidx + 4);
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gval = __ldg(&iqtab::iq2xxs_grid[gidx[l]]);
            const uint8_t sb = __ldg(&iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ2_XS) {
        const uint8_t* blk = src + b_idx * 74;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = blk[66 + ib];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t qw = iq_rd16(qs + l * 2);
            const uint64_t gval = __ldg(&iqtab::iq2xs_grid[qw & 511u]);
            const uint8_t sb = __ldg(&iqtab::ksigns_iq2xs[qw >> 9]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ2_S) {
        const uint8_t* blk = src + b_idx * 82;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* qs = blk + 2 + ib * 4;
        const uint8_t* sgn = blk + 34 + ib * 4;
        const uint8_t qhb = blk[66 + ib];
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = blk[74 + ib];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = __ldg(&iqtab::iq2s_grid[idx]);
            const uint8_t sb = sgn[l];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ1_S) {
        const uint8_t* blk = src + b_idx * 50;
        const float d = iq_fp16(iq_rd16(blk));
        const uint8_t* qs = blk + 2 + ib * 4;
        const uint16_t hw = iq_rd16(blk + 34 + ib * 2);
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * ((hw >> 12) & 7u));
        const bool neg_d = (hw & 0x8000u) != 0u;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv2 = iq_load_iq1s_u2(idx);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>((gv2.x >> (8 * j)) & 0xFFu);
                const int8_t v1 = static_cast<int8_t>((gv2.y >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(enc_iq1(v0, neg_d));
                q[l * 8 + j + 4] = static_cast<uint8_t>(enc_iq1(v1, neg_d));
            }
        }
    } else if constexpr (SRC_CODE == DC_IQ1_M) {
        const uint8_t* blk = src + b_idx * 56;
        const uint8_t* qs = blk + ib * 4;
        const uint8_t* qh = blk + 32 + ib * 2;
        const uint16_t s0w = iq_rd16(blk + 48);
        const uint16_t s1w = iq_rd16(blk + 50);
        const uint16_t s2w = iq_rd16(blk + 52);
        const uint16_t s3w = iq_rd16(blk + 54);
        if (ib == 0) {
            const uint16_t d_bits = static_cast<uint16_t>(
                (s0w >> 12) | ((s1w >> 8) & 0x00F0u) | ((s2w >> 4) & 0x0F00u) | (s3w & 0xF000u));
            out.d_super = iq_fp16(d_bits) * 0.125f;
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
            const uint2 gv2 = iq_load_iq1s_u2(idxs[l]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>((gv2.x >> (8 * j)) & 0xFFu);
                const int8_t v1 = static_cast<int8_t>((gv2.y >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(enc_iq1(v0, neg_d[l]));
                q[l * 8 + j + 4] = static_cast<uint8_t>(enc_iq1(v1, neg_d[l]));
            }
        }
    }

    pack_sub32(reinterpret_cast<uint32_t*>(out.qs + ib * 16), q);
}

}  // namespace r4detail

inline bool launch_repack_iq_to_r4_impl(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st) {
    if (total_blocks <= 0) return false;
    const unsigned grid = static_cast<unsigned>((total_blocks * 8 + 255) / 256);
    auto* out = reinterpret_cast<RepackR4Block*>(dst);
    switch (src_code) {
        case DC_IQ3_S:   r4detail::k_repack_iq_to_r4<DC_IQ3_S><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ3_XXS: r4detail::k_repack_iq_to_r4<DC_IQ3_XXS><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ2_XXS: r4detail::k_repack_iq_to_r4<DC_IQ2_XXS><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ2_XS:  r4detail::k_repack_iq_to_r4<DC_IQ2_XS><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ2_S:   r4detail::k_repack_iq_to_r4<DC_IQ2_S><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ1_S:   r4detail::k_repack_iq_to_r4<DC_IQ1_S><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        case DC_IQ1_M:   r4detail::k_repack_iq_to_r4<DC_IQ1_M><<<grid, 256, 0, st>>>(src, out, total_blocks); return true;
        default:         return false;
    }
}
