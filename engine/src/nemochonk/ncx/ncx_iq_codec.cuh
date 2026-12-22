// ncx_iq_codec.cuh - Cleanroom GGUF IQ* / Q4_K / Q8_0 decoders and warp-cooperative dot products
// for NemoChonk GSQ-RCO GGUF models (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0).
// Reuses Strata's canonical MIT-attributed block/codebook header (engine/include/strata/quant/strata-quant-common.h).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#else
#include <cmath>
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#endif

namespace ncx {

// Non-overlapping codec IDs for GGUF GSQ-RCO quant types (fit in uint8_t c1/c2 of Expert & ExpDesc)
enum : int {
    DC_IQ1_M   = 32,  // 256 elems,  56 B (GGUF 29)
    DC_IQ2_XXS = 33,  // 256 elems,  66 B (GGUF 16)
    DC_IQ2_XS  = 34,  // 256 elems,  74 B (GGUF 17)
    DC_IQ2_S   = 35,  // 256 elems,  82 B (GGUF 22)
    DC_IQ3_XXS = 36,  // 256 elems,  98 B (GGUF 18)
    DC_IQ3_S   = 37,  // 256 elems, 110 B (GGUF 21)
    DC_IQ4_XS  = 38,  // 256 elems, 136 B (GGUF 23)
    DC_Q4_K    = 39,  // 256 elems, 144 B (GGUF 12)
    DC_Q8_0    = 40,  //  32 elems,  34 B (GGUF  8) -> 272 B per 256 elems
    DC_R4_IQ   = 41,  // 256 elems, 144 B lossless R4 TC-tile repack (Phase 2)
};

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)
#define NCX_HD_INLINE __host__ __device__ __forceinline__
#else
#define NCX_HD_INLINE inline
#endif

NCX_HD_INLINE bool is_gguf_iq_code(int code) {
    return code >= DC_IQ1_M && code <= DC_Q8_0;
}

NCX_HD_INLINE int iq_sb_bytes(int code) {
    switch (code) {
        case DC_IQ1_M:   return 56;
        case DC_IQ2_XXS: return 66;
        case DC_IQ2_XS:  return 74;
        case DC_IQ2_S:   return 82;
        case DC_IQ3_XXS: return 98;
        case DC_IQ3_S:   return 110;
        case DC_IQ4_XS:  return 136;
        case DC_Q4_K:    return 144;
        case DC_Q8_0:    return 272;  // 8 x 34 B (8 blocks of 32 = 256 elems)
        default:         return 0;
    }
}

namespace iqtab {
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)

__device__ __forceinline__ uint16_t iq_rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t iq_rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float iq_fp16(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint2 iq_load_iq1s_u2(uint32_t idx) {
    const uint32_t g = iqtab::iq1s_grid_gpu[idx];
#if defined(__CUDA_ARCH__)
    const uint32_t lo = __vsub4(g & 0x0F0F0F0Fu, 0x01010101u);
    const uint32_t hi = __vsub4((g >> 4) & 0x0F0F0F0Fu, 0x01010101u);
    return make_uint2(lo, hi);
#else
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t b0 = static_cast<uint8_t>(((g >> (8 * k)) & 0xFu) - 1u);
        const uint32_t b1 = static_cast<uint8_t>(((g >> (8 * k + 4)) & 0xFu) - 1u);
        lo |= (b0 << (8 * k));
        hi |= (b1 << (8 * k));
    }
    return make_uint2(lo, hi);
#endif
}

__device__ __forceinline__ void iq_k4_sc_min(int j, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = static_cast<uint8_t>(sc12[j] & 63u);
        mn = static_cast<uint8_t>(sc12[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((sc12[j + 4] & 0x0Fu) | ((sc12[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4));
    }
}

// Decode element t (0..255) of one 256-weight GGUF block on device
__device__ __forceinline__ float iq_sb_dec_dev(int code, const uint8_t* sb, int t) {
    const int ib = t >> 5;       // 0..7 (32-weight group)
    const int l  = (t >> 3) & 3; // 0..3 (8-weight sub-group)
    const int j  = t & 7;        // 0..7
    switch (code) {
        case DC_IQ1_M: {
            const uint8_t* qs = sb;
            const uint8_t* qh = sb + 32;
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = qh[ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                 ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                          : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t w = (j < 4) ? gv.x : gv.y;
            const int8_t val = static_cast<int8_t>((w >> (8 * (j & 3))) & 0xFFu);
            return dl * (static_cast<float>(val) + delta);
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            return db * static_cast<float>(mag) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + (ib * 4 + l) * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            return dl * static_cast<float>(mag) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                 ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
            const uint8_t sgn = sb[34 + ib * 4 + l];
            return dl * static_cast<float>(mag) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint8_t qidx = sb[2 + ib * 8 + l * 2 + (j >> 2)];
            const uint32_t g = iqtab::iq3xxs_grid[qidx];
            const uint8_t mag = static_cast<uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
            return db * static_cast<float>(mag) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const int half4 = j >> 2;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + half4]) |
                                 ((static_cast<uint32_t>(hb) << (8 - 2 * l - half4)) & 256u);
            const uint32_t g = iqtab::iq3s_grid[idx];
            const uint8_t mag = static_cast<uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
            const uint8_t sgn = sb[74 + ib * 4 + l];
            return dl * static_cast<float>(mag) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const int pos = t & 31;
            const uint8_t byte = sb[8 + ib * 16 + (pos & 15)];
            const int nib = (pos < 16) ? (byte & 0x0Fu) : (byte >> 4);
            return dl * static_cast<float>(iqtab::kvalues_iq4nl[nib]);
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const uint8_t byte = sb[16 + ((ib >> 1) << 5) + (t & 31)];
            const uint32_t nib = (ib & 1) ? static_cast<uint32_t>(byte >> 4) : static_cast<uint32_t>(byte & 0x0Fu);
            return d * static_cast<float>(sc) * static_cast<float>(nib) - dmin * static_cast<float>(mn);
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            return d * static_cast<float>(static_cast<int8_t>(blk[2 + (t & 31)]));
        }
        default:
            return 0.0f;
    }
}

// Warp-cooperative dot product: lane l (0..31) owns 8 elements [8*l .. 8*l+7] of one 256-weight GGUF block!
// Matches ncx's exact 32-lane x 8-weight/lane superblock convention (works on CUDA and AMD HIP Wave32).
__device__ __forceinline__ float iq_lane_dot_sb_f32(int code, const uint8_t* sb, const float (&xv)[8], int lane) {
    const int ib = lane >> 2;  // 0..7 (32-weight sub-block)
    const int l  = lane & 3;   // 0..3 (8-weight group inside sub-block)
    float acc = 0.0f;
    switch (code) {
        case DC_IQ1_M: {
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                                 ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                          : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int8_t val = static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(static_cast<float>(val) + delta, xv[k], acc);
            }
            return acc * dl;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t w0 = static_cast<uint32_t>(gval), w1 = static_cast<uint32_t>(gval >> 32);
            const uint32_t mw[2] = {w0, w1};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(((sgn >> k) & 1u) ? -mag : mag, xv[k], acc);
            }
            return acc * db;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(((sgn >> k) & 1u) ? -mag : mag, xv[k], acc);
            }
            return acc * dl;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) |
                                 ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t sgn = sb[34 + lane];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(((sgn >> k) & 1u) ? -mag : mag, xv[k], acc);
            }
            return acc * dl;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g0 = iqtab::iq3xxs_grid[sb[2 + lane * 2 + 0]];
            const uint32_t g1 = iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]];
            const uint32_t mw[2] = {g0, g1};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(((sgn >> k) & 1u) ? -mag : mag, xv[k], acc);
            }
            return acc * db;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t mw[2] = {iqtab::iq3s_grid[i0], iqtab::iq3s_grid[i1]};
            const uint8_t sgn = sb[74 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(((sgn >> k) & 1u) ? -mag : mag, xv[k], acc);
            }
            return acc * dl;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
            if (l < 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc = fmaf(static_cast<float>(iqtab::kvalues_iq4nl[qs[k] & 0x0Fu]), xv[k], acc);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc = fmaf(static_cast<float>(iqtab::kvalues_iq4nl[qs[k] >> 4]), xv[k], acc);
            }
            return acc * dl;
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(mn);
            const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
            float xsum = 0.0f;
            if (ib & 1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = fmaf(static_cast<float>(qs[k] >> 4), xv[k], acc);
                    xsum += xv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = fmaf(static_cast<float>(qs[k] & 0x0Fu), xv[k], acc);
                    xsum += xv[k];
                }
            }
            return fmaf(acc, dl, -ml * xsum);
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + l * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc = fmaf(static_cast<float>(qs[k]), xv[k], acc);
            return acc * d;
        }
        default:
            return 0.0f;
    }
}

#else  // Host-only C++ helpers (used by ncx_cpu_expert.cpp & unit tests)

inline uint16_t iq_rd16_h(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t iq_rd32_h(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline float iq_fp16_h(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m; int sh = -14;
            while ((mm & 0x400u) == 0) { mm <<= 1; --sh; }
            u = s | (static_cast<uint32_t>(sh + 127) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
inline void iq_k4_sc_min_h(int j, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) noexcept {
    if (j < 4) { sc = sc12[j] & 63u; mn = sc12[j + 4] & 63u; }
    else { sc = (sc12[j + 4] & 0x0Fu) | ((sc12[j - 4] >> 6) << 4); mn = (sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4); }
}

inline float iq_dot_sb_host(int code, const uint8_t* sb, const float* x) noexcept {
    float acc = 0.0f;
    switch (code) {
        case DC_IQ1_M: {
            const uint8_t* qs = sb;
            const uint8_t* qh = sb + 32;
            const uint16_t scw[4] = {iq_rd16_h(sb + 48), iq_rd16_h(sb + 50), iq_rd16_h(sb + 52), iq_rd16_h(sb + 54)};
            const uint16_t db = static_cast<uint16_t>((scw[0] >> 12) | ((scw[1] >> 8) & 0x00F0u) | ((scw[2] >> 4) & 0x0F00u) | (scw[3] & 0xF000u));
            const float d = iq_fp16_h(db);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = scw[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
                const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
                const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
                const uint32_t idx[4] = {
                    static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u),
                };
                const float del[4] = {
                    (h0 & 0x08u) ? -0.125f : 0.125f, (h0 & 0x80u) ? -0.125f : 0.125f,
                    (h1 & 0x08u) ? -0.125f : 0.125f, (h1 & 0x80u) ? -0.125f : 0.125f,
                };
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const uint64_t gv = iqtab::iq1s_grid[idx[l]];
                    const auto* b = reinterpret_cast<const int8_t*>(&gv);
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j) s += (static_cast<float>(b[j]) + del[l]) * x[ib * 32 + l * 8 + j];
                    acc += dl * s;
                }
            }
            return acc;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* gidx = sb + 2 + ib * 8;
                const uint32_t aux = iq_rd32_h(gidx + 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                float s = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gv = iqtab::iq2xxs_grid[gidx[l]];
                    const auto* b = reinterpret_cast<const uint8_t*>(&gv);
                    const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j)
                        s += static_cast<float>(b[j]) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j];
                }
                acc += db * s;
            }
            return acc;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scb = sb[66 + ib];
                const float db[2] = {d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f,
                                     d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f};
                for (int l = 0; l < 4; ++l) {
                    const uint16_t qw = iq_rd16_h(sb + 2 + (ib * 4 + l) * 2);
                    const uint64_t gv = iqtab::iq2xs_grid[qw & 511u];
                    const auto* b = reinterpret_cast<const uint8_t*>(&gv);
                    const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j)
                        s += static_cast<float>(b[j]) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j];
                    acc += db[l >> 1] * s;
                }
            }
            return acc;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scb = sb[74 + ib];
                const float db[2] = {d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f,
                                     d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f};
                const uint8_t qhb = sb[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
                    const uint64_t gv = iqtab::iq2s_grid[idx];
                    const auto* b = reinterpret_cast<const uint8_t*>(&gv);
                    const uint8_t sgn = sb[34 + ib * 4 + l];
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j)
                        s += static_cast<float>(b[j]) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j];
                    acc += db[l >> 1] * s;
                }
            }
            return acc;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = iq_rd32_h(sb + 66 + ib * 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                float s = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = iqtab::iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 0]];
                    const uint32_t g1 = iqtab::iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 1]];
                    const auto* b0 = reinterpret_cast<const uint8_t*>(&g0);
                    const auto* b1 = reinterpret_cast<const uint8_t*>(&g1);
                    for (int j = 0; j < 4; ++j) {
                        s += static_cast<float>(b0[j]) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j];
                        s += static_cast<float>(b1[j]) * ((sgn & iqtab::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j + 4];
                    }
                }
                acc += db * s;
            }
            return acc;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scb = sb[106 + (ib >> 1)];
                const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
                const uint8_t hb = sb[66 + ib];
                float s = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                    const uint32_t g0 = iqtab::iq3s_grid[i0], g1 = iqtab::iq3s_grid[i1];
                    const auto* b0 = reinterpret_cast<const uint8_t*>(&g0);
                    const auto* b1 = reinterpret_cast<const uint8_t*>(&g1);
                    const uint8_t sgn = sb[74 + ib * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        s += static_cast<float>(b0[j]) * ((sgn & iqtab::kmask_iq2xs[j]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j];
                        s += static_cast<float>(b1[j]) * ((sgn & iqtab::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f) * x[ib * 32 + l * 8 + j + 4];
                    }
                }
                acc += dl * s;
            }
            return acc;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            const uint16_t sch = iq_rd16_h(sb + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scl = sb[4 + (ib >> 1)];
                const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = sb + 8 + ib * 16;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s += static_cast<float>(iqtab::kvalues_iq4nl[qs[j] & 0x0Fu]) * x[ib * 32 + j];
                    s += static_cast<float>(iqtab::kvalues_iq4nl[qs[j] >> 4]) * x[ib * 32 + j + 16];
                }
                acc += dl * s;
            }
            return acc;
        }
        case DC_Q4_K: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            const float dmin = iq_fp16_h(iq_rd16_h(sb + 2));
            for (int ib = 0; ib < 8; ++ib) {
                uint8_t sc = 0, mn = 0;
                iq_k4_sc_min_h(ib, sb + 4, sc, mn);
                const float dl = d * static_cast<float>(sc);
                const float ml = dmin * static_cast<float>(mn);
                const uint8_t* qs = sb + 16 + ((ib >> 1) << 5);
                float s = 0.0f, xs = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t q = (ib & 1) ? static_cast<uint32_t>(qs[j] >> 4) : static_cast<uint32_t>(qs[j] & 0x0Fu);
                    s += static_cast<float>(q) * x[ib * 32 + j];
                    xs += x[ib * 32 + j];
                }
                acc += dl * s - ml * xs;
            }
            return acc;
        }
        case DC_Q8_0: {
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* blk = sb + ib * 34;
                const float d = iq_fp16_h(iq_rd16_h(blk));
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += static_cast<float>(qs[j]) * x[ib * 32 + j];
                acc += d * s;
            }
            return acc;
        }
        default:
            return 0.0f;
    }
}

#endif  // __CUDACC__ || STRATA_USE_HIP

}  // namespace ncx
