// ncx_hip_iq_repack.cuh - Cleanroom Lossless AMD Wave32 VRAM-Headroom IQ* -> R4 Repacker (ncx/hip-multiarch).
// Included by ncx_kernels.cu on HIP after ncx_iq_codec.cuh (inside namespace ncx).
//
// Repacks slow ALU/LUT-bound GGUF IQ* matrices (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) into a
// 16-byte-aligned 144 B / 256-weight HipR4Block with sequential per-lane (lo4, hi4) nibble layout:
//   - 100% mathematically lossless (exact FP32 d_super + exact integer subblock scales, 0 requantization error)
//   - 1 coalesced 128-byte Wave32 load per superblock (1 uint32_t per lane)
//   - ZERO LUT loads, ZERO unaligned loads, ZERO selector bit-spreading before __builtin_amdgcn_perm (v_perm_b32)!
//   - Works identically across RDNA4 (gfx120x), RDNA3/3.5 (gfx11xx), and RDNA2 (gfx103x) with 0 VGPR spills.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if defined(STRATA_USE_HIP)

namespace hipiq {

enum : int {
    DC_R4_IQ3S   = 41,  // 256 elems, 144 B (from DC_IQ3_S,   8x32 subblocks, +-{1,3,5,7,9,11,13,15})
    DC_R4_IQ3XXS = 42,  // 256 elems, 144 B (from DC_IQ3_XXS, 8x32 subblocks, +-{2,6,10,14,18,22,26,31})
    DC_R4_IQ2_32 = 43,  // 256 elems, 144 B (from DC_IQ2_XXS, 8x32 subblocks, {-43,-25,-8,+8,+25,+43})
    DC_R4_IQ2_16 = 44,  // 256 elems, 144 B (from DC_IQ2_XS/S,16x16 subblocks,{-43,-25,-8,+8,+25,+43})
    DC_R4_IQ1_16 = 45,  // 256 elems, 144 B (from DC_IQ1_M,   16x16 subblocks,{-9,-7,-1,+1,+7,+9})
    DC_R4_IQ1_32 = 46,  // 256 elems, 144 B (from DC_IQ1_S,   8x32 subblocks, {-9,-7,-1,+1,+7,+9})
};

struct alignas(16) HipR4Block {
    float    d_super;   // Exact FP32 super-scale (zero FP16 underflow/overflow)
    uint8_t  sc[8];     // 32-val modes: odd scale 1..31; 16-val modes: lo4=s0, hi4=s1 (scale = 2*s+1)
    uint32_t reserved;  // 0 (keeps 16-byte header alignment)
    uint32_t qs[32];    // 1 uint32_t per Wave32 lane (0..31): byte k holds lo4=q[k], hi4=q[k+4] for k=0..3
};
static_assert(sizeof(HipR4Block) == 144, "HipR4Block must be 144 bytes (16B aligned)");

__host__ __device__ __forceinline__ bool is_r4_code(int code) {
    return code >= DC_R4_IQ3S && code <= DC_R4_IQ1_32;
}

__host__ __device__ __forceinline__ int r4_code_for_iq(int code) {
    switch (code) {
        case DC_IQ3_S:   return DC_R4_IQ3S;
        case DC_IQ3_XXS: return DC_R4_IQ3XXS;
        case DC_IQ2_XXS: return DC_R4_IQ2_32;
        case DC_IQ2_XS:  return DC_R4_IQ2_16;
        case DC_IQ2_S:   return DC_R4_IQ2_16;
        case DC_IQ1_S:   return DC_R4_IQ1_32;
        case DC_IQ1_M:   return DC_R4_IQ1_16;
        default:         return 0;
    }
}

__device__ __forceinline__ uint32_t r4_encode_iq2(uint8_t mag, bool neg) {
    // mag in {8, 25, 43} -> (mag >> 4) maps {8->0, 25->1, 43->2}
    const uint32_t m = static_cast<uint32_t>(mag >> 4);
    return neg ? (2u - m) : (3u + m);
}

__device__ __forceinline__ uint32_t r4_encode_iq1(int8_t gv, bool neg_delta) {
    // gv in {-1, 0, +1} -> idx in 0..5 for {-9, -7, -1, +1, +7, +9}
    return static_cast<uint32_t>((static_cast<int>(gv) + 1) * 2 + (neg_delta ? 0 : 1));
}

__device__ __forceinline__ uint8_t r4_ksigns(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

// Load-time GPU repack kernel: 1 warp (32 lanes) per 256-weight superblock, 8 warps/block (256 threads).
template <int SRC_CODE>
__global__ void __launch_bounds__(256) k_repack_iq_to_r4_hip(
    const uint8_t* __restrict__ src, HipR4Block* __restrict__ dst, int64_t total_blocks) {
    const int64_t b_idx = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (b_idx >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2;  // 0..7
    const int l  = lane & 3;   // 0..3

    HipR4Block& out = dst[b_idx];
    uint8_t q[8];

    if constexpr (SRC_CODE == DC_IQ3_S) {
        const uint8_t* sb = src + b_idx * 110;
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb));
            out.reserved = 0u;
        }
        if (l == 0) {
            const uint8_t scb = sb[106 + (ib >> 1)];
            const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
            out.sc[ib] = static_cast<uint8_t>(1u + 2u * sc4);
        }
        const uint8_t hb = sb[66 + ib];
        const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint32_t g0 = iqtab::iq3s_grid[i0];
        const uint32_t g1 = iqtab::iq3s_grid[i1];
        const uint8_t sgn = sb[74 + lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * k)) & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * k)) & 0xFFu);
            q[k]     = static_cast<uint8_t>(((v0 - 1u) >> 1) | ((sgn & (1u << k)) ? 8u : 0u));
            q[k + 4] = static_cast<uint8_t>(((v1 - 1u) >> 1) | ((sgn & (1u << (k + 4))) ? 8u : 0u));
        }
    } else if constexpr (SRC_CODE == DC_IQ3_XXS) {
        const uint8_t* sb = src + b_idx * 98;
        const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb)) * 0.5f;
            out.reserved = 0u;
        }
        if (l == 0) {
            out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
        }
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint32_t g0 = iqtab::iq3xxs_grid[sb[2 + lane * 2 + 0]];
        const uint32_t g1 = iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * k)) & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * k)) & 0xFFu);
            q[k]     = static_cast<uint8_t>((v0 >> 3) | ((sgn & (1u << k)) ? 8u : 0u));
            q[k + 4] = static_cast<uint8_t>((v1 >> 3) | ((sgn & (1u << (k + 4))) ? 8u : 0u));
        }
    } else if constexpr (SRC_CODE == DC_IQ2_XXS) {
        const uint8_t* sb = src + b_idx * 66;
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = iq_rd32(gidx + 4);
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb)) * 0.125f;
            out.reserved = 0u;
        }
        if (l == 0) {
            out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
        }
        const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * k)) & 0xFFu);
            q[k] = static_cast<uint8_t>(r4_encode_iq2(mag, (sgn & (1u << k)) != 0u));
        }
    } else if constexpr (SRC_CODE == DC_IQ2_XS) {
        const uint8_t* sb = src + b_idx * 74;
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb)) * 0.125f;
            out.reserved = 0u;
        }
        if (l == 0) {
            out.sc[ib] = sb[66 + ib];  // lo4 = s0, hi4 = s1
        }
        const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * k)) & 0xFFu);
            q[k] = static_cast<uint8_t>(r4_encode_iq2(mag, (sgn & (1u << k)) != 0u));
        }
    } else if constexpr (SRC_CODE == DC_IQ2_S) {
        const uint8_t* sb = src + b_idx * 82;
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb)) * 0.125f;
            out.reserved = 0u;
        }
        if (l == 0) {
            out.sc[ib] = sb[74 + ib];  // lo4 = s0, hi4 = s1
        }
        const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) |
                             ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = sb[34 + lane];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * k)) & 0xFFu);
            q[k] = static_cast<uint8_t>(r4_encode_iq2(mag, (sgn & (1u << k)) != 0u));
        }
    } else if constexpr (SRC_CODE == DC_IQ1_S) {
        const uint8_t* sb = src + b_idx * 50;
        const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
        if (lane == 0) {
            out.d_super = iq_fp16(iq_rd16(sb)) * 0.125f;
            out.reserved = 0u;
        }
        if (l == 0) {
            out.sc[ib] = static_cast<uint8_t>(1u + 2u * ((hw >> 12) & 7u));
        }
        const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                             (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
        const bool neg_delta = (hw & 0x8000u) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int8_t v0 = static_cast<int8_t>(static_cast<int>((g >> (8 * k)) & 0xFu) - 1);
            const int8_t v1 = static_cast<int8_t>(static_cast<int>((g >> (8 * k + 4)) & 0xFu) - 1);
            q[k]     = static_cast<uint8_t>(r4_encode_iq1(v0, neg_delta));
            q[k + 4] = static_cast<uint8_t>(r4_encode_iq1(v1, neg_delta));
        }
    } else if constexpr (SRC_CODE == DC_IQ1_M) {
        const uint8_t* sb = src + b_idx * 56;
        const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
        if (lane == 0) {
            const uint16_t d_bits = static_cast<uint16_t>(
                (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            out.d_super = iq_fp16(d_bits) * 0.125f;
            out.reserved = 0u;
        }
        if (l == 0) {
            const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
            const int sh = 6 * (ib & 1);
            const uint8_t sc0 = static_cast<uint8_t>((sw >> sh) & 7u);
            const uint8_t sc1 = static_cast<uint8_t>((sw >> (sh + 3)) & 7u);
            out.sc[ib] = static_cast<uint8_t>(sc0 | (sc1 << 4));
        }
        const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
        const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                             ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                      : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
        const bool neg_delta = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int8_t v0 = static_cast<int8_t>(static_cast<int>((g >> (8 * k)) & 0xFu) - 1);
            const int8_t v1 = static_cast<int8_t>(static_cast<int>((g >> (8 * k + 4)) & 0xFu) - 1);
            q[k]     = static_cast<uint8_t>(r4_encode_iq1(v0, neg_delta));
            q[k + 4] = static_cast<uint8_t>(r4_encode_iq1(v1, neg_delta));
        }
    }

    uint32_t packed = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t b = (static_cast<uint32_t>(q[k]) & 0xFu) | ((static_cast<uint32_t>(q[k + 4]) & 0xFu) << 4);
        packed |= (b << (8 * k));
    }
    out.qs[lane] = packed;
}

inline int launch_repack_iq_to_r4(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st) {
    const int r4c = r4_code_for_iq(src_code);
    if (r4c == 0 || total_blocks <= 0) return 0;
    const dim3 grid(static_cast<unsigned>((total_blocks + 7) / 8));
    auto* out = reinterpret_cast<HipR4Block*>(dst);
    switch (src_code) {
        case DC_IQ3_S:   k_repack_iq_to_r4_hip<DC_IQ3_S><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ3_XXS: k_repack_iq_to_r4_hip<DC_IQ3_XXS><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ2_XXS: k_repack_iq_to_r4_hip<DC_IQ2_XXS><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ2_XS:  k_repack_iq_to_r4_hip<DC_IQ2_XS><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ2_S:   k_repack_iq_to_r4_hip<DC_IQ2_S><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ1_S:   k_repack_iq_to_r4_hip<DC_IQ1_S><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        case DC_IQ1_M:   k_repack_iq_to_r4_hip<DC_IQ1_M><<<grid, 256, 0, st>>>(src, out, total_blocks); break;
        default: return 0;
    }
    return r4c;
}

}  // namespace hipiq
#endif  // STRATA_USE_HIP
