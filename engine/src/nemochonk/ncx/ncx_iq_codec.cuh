// ncx_iq_codec.cuh - Cleanroom GGUF IQ* / Q4_K / Q8_0 decoders and warp-cooperative dot products
// for NemoChonk GSQ-RCO GGUF models (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0).
// Reuses Strata's canonical MIT-attributed block/codebook header (engine/include/strata/quant/strata-quant-common.h).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIP__)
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
    DC_IQ1_S        = 31,  // 256 elems,  50 B (GGUF 19)
    DC_IQ1_M        = 32,  // 256 elems,  56 B (GGUF 29)
    DC_IQ2_XXS      = 33,  // 256 elems,  66 B (GGUF 16)
    DC_IQ2_XS       = 34,  // 256 elems,  74 B (GGUF 17)
    DC_IQ2_S        = 35,  // 256 elems,  82 B (GGUF 22)
    DC_IQ3_XXS      = 36,  // 256 elems,  98 B (GGUF 18)
    DC_IQ3_S        = 37,  // 256 elems, 110 B (GGUF 21)
    DC_IQ4_XS       = 38,  // 256 elems, 136 B (GGUF 23)
    DC_Q4_K         = 39,  // 256 elems, 144 B (GGUF 12)
    DC_Q8_0         = 40,  //  32 elems,  34 B (GGUF  8) -> 272 B per 256 elems
    DC_R4_IQ3S_32   = 41,  // 256 elems, 144 B lossless R4 repack (IQ3_S, 8x32)
    DC_R4_IQ3XXS_32 = 42,  // 256 elems, 144 B lossless R4 repack (IQ3_XXS, 8x32)
    DC_R4_IQ2_32    = 43,  // 256 elems, 144 B lossless R4 repack (IQ2_XXS, 8x32)
    DC_R4_IQ1_32    = 44,  // 256 elems, 144 B lossless R4 repack (IQ1_S, 8x32)
    DC_R4_IQ2_16    = 45,  // 256 elems, 144 B lossless R4 repack (IQ2_XS/S, 16x16)
    DC_R4_IQ1_16    = 46,  // 256 elems, 144 B lossless R4 repack (IQ1_M, 16x16)
};

#if defined(__CUDACC__) || defined(__HIP__)
#define NCX_HD_INLINE __host__ __device__ __forceinline__
#else
#define NCX_HD_INLINE inline
#endif

NCX_HD_INLINE bool is_r4_iq_code(int code) {
    return code >= DC_R4_IQ3S_32 && code <= DC_R4_IQ1_16;
}

NCX_HD_INLINE bool is_gguf_iq_code(int code) {
    return code >= DC_IQ1_S && code <= DC_R4_IQ1_16;
}

NCX_HD_INLINE int iq_sb_bytes(int code) {
    switch (code) {
        case DC_IQ1_S:   return 50;
        case DC_IQ1_M:   return 56;
        case DC_IQ2_XXS: return 66;
        case DC_IQ2_XS:  return 74;
        case DC_IQ2_S:   return 82;
        case DC_IQ3_XXS: return 98;
        case DC_IQ3_S:   return 110;
        case DC_IQ4_XS:  return 136;
        case DC_Q4_K:    return 144;
        case DC_Q8_0:    return 272;  // 8 x 34 B (8 blocks of 32 = 256 elems)
        case DC_R4_IQ3S_32:
        case DC_R4_IQ3XXS_32:
        case DC_R4_IQ2_32:
        case DC_R4_IQ1_32:
        case DC_R4_IQ2_16:
        case DC_R4_IQ1_16:
            return 144;
        default:         return 0;
    }
}

namespace iqtab {
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

#if defined(__CUDACC__) || defined(__HIP__)

__device__ __forceinline__ uint16_t iq_rd16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t iq_rd32(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

// 100% bit-exact parity sign byte for 7-bit IQ2/IQ3 sign index (replaces ksigns_iq2xs[s7] LUT load).
__device__ __forceinline__ uint8_t iq_sign_byte(uint32_t s7) {
    return static_cast<uint8_t>(s7 | ((__popc(s7) & 1u) << 7));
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
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                 (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t w = (j < 4) ? gv.x : gv.y;
            const int8_t val = static_cast<int8_t>((w >> (8 * (j & 3))) & 0xFFu);
            return dl * (static_cast<float>(val) + delta);
        }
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
        case DC_R4_IQ3S_32:
        case DC_R4_IQ3XXS_32:
        case DC_R4_IQ2_32:
        case DC_R4_IQ1_32:
        case DC_R4_IQ2_16:
        case DC_R4_IQ1_16: {
            const float d_sup = *reinterpret_cast<const float*>(sb);
            const uint8_t scb = sb[4 + ib];
            const int pos = t & 31;
            const int hi16 = pos >> 4;
            const int p16 = pos & 15;
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + (p16 >> 2) * 4);
            const uint32_t nib = ((hi16 ? (raw >> 16) : raw) >> (4 * (p16 & 3))) & 0xFu;
            float sc = 0.0f;
            if (code == DC_R4_IQ2_16 || code == DC_R4_IQ1_16)
                sc = d_sup * static_cast<float>(1 + 2 * static_cast<int>(hi16 ? (scb >> 4) : (scb & 0x0Fu)));
            else
                sc = d_sup * static_cast<float>(static_cast<int>(scb));
            int val = 0;
            if (code == DC_R4_IQ3S_32) {
                const int m = 1 + 2 * static_cast<int>(nib & 7u);
                val = (nib & 8u) ? -m : m;
            } else if (code == DC_R4_IQ3XXS_32) {
                static constexpr int8_t k3xxs[8] = {2, 6, 10, 14, 18, 22, 26, 31};
                const int m = static_cast<int>(k3xxs[nib & 7u]);
                val = (nib & 8u) ? -m : m;
            } else if (code == DC_R4_IQ2_32 || code == DC_R4_IQ2_16) {
                static constexpr int8_t k2[6] = {-43, -25, -8, 8, 25, 43};
                val = static_cast<int>(k2[nib < 6u ? nib : 0u]);
            } else {
                static constexpr int8_t k1[6] = {-9, -7, -1, 1, 7, 9};
                val = static_cast<int>(k1[nib < 6u ? nib : 0u]);
            }
            return sc * static_cast<float>(val);
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ uint32_t iq_sign_mask4(uint32_t s4) {
    return ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
}

__device__ __forceinline__ uint32_t iq_neg_bytes(uint32_t mag, uint32_t m) {
#if defined(__CUDA_ARCH__)
    return __vsub4(mag ^ m, m);
#else
    uint32_t r = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t b = static_cast<uint8_t>((mag >> (8 * k)) & 0xFFu);
        const uint8_t s = static_cast<uint8_t>((m >> (8 * k)) & 0xFFu);
        r |= static_cast<uint32_t>(static_cast<uint8_t>((b ^ s) - s)) << (8 * k);
    }
    return r;
#endif
}

__device__ __forceinline__ float iq_i2f_fast(int v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

// Zero-LUT 4-nibble IQ4_NL signed int8 decode using __byte_perm (exact kvalues_iq4nl)
__device__ __forceinline__ uint32_t iq4nl_decode_nib4(uint32_t nib4) {
    const uint32_t idx = nib4 & 0x7777u;
    const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, idx);
    const uint32_t hi = __byte_perm(0x26190D01u, 0x71594535u, idx);
    const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
    return (lo & ~msk) | (hi & msk);
}

// 1-cycle / 4-cycle zero-LUT R4 4-nibble signed int8 decode
template <int CODE>
__device__ __forceinline__ uint32_t iq_decode_r4_nib4(uint32_t nib4) {
    if constexpr (CODE == DC_R4_IQ3S_32) {
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x07050301u, 0x0F0D0B09u, idx);
        const uint32_t neg = __byte_perm(0xF9FBFDFFu, 0xF1F3F5F7u, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return (pos & ~msk) | (neg & msk);
    } else if constexpr (CODE == DC_R4_IQ3XXS_32) {
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x0E0A0602u, 0x1F1A1612u, idx);
        const uint32_t neg = __byte_perm(0xF2F6FAFEu, 0xE1E6EAEEu, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return (pos & ~msk) | (neg & msk);
    } else if constexpr (CODE == DC_R4_IQ2_32 || CODE == DC_R4_IQ2_16) {
        return __byte_perm(0x08F8E7D5u, 0x00002B19u, nib4);
    } else {  // DC_R4_IQ1_32 || DC_R4_IQ1_16
        return __byte_perm(0x01FFF9F7u, 0x00000907u, nib4);
    }
}

// Quantize 128 floats held across 1 warp (4 floats/lane) into 4 Q8_1 32-weight blocks:
// xq[128] (int8) + xd[4] (float2: .x = d, .y = d * sum(q[0..31])).
__device__ __forceinline__ void iq_quant32_warp(const float (&v)[4], int lane, uint32_t& qw_out, float2& d_out) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am > 0.f ? am * (1.0f / 127.0f) : 0.f;
    const float inv = am > 0.f ? 127.0f / am : 0.f;
    int s = 0;
    uint32_t qw = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-127, min(127, q));
        s += q;
        qw |= static_cast<uint32_t>(q & 0xFF) << (8 * i);
    }
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    qw_out = qw;
    d_out = make_float2(d, d * static_cast<float>(s));
}

// Decode lane's 8 weights of one 256-weight superblock into two packed int8x4 words (w0, w1) + scales.
// For raw codes (DC_IQ1_M..DC_Q8_0): w0/w1 map to contiguous [ib*32 + sub*8 .. +7], s0=eff, s1=min_term (Q4_K sub==0 only).
// For R4 codes (DC_R4_*): w0 maps to [ib*32 + sub*4 .. +3], w1 maps to [ib*32 + 16 + sub*4 .. +3],
//   32-val modes: s0 = d_sup * sc[ib]; 16-val modes: s0 = d_sup, i_sc = (sc_lo | (sc_hi << 16)).
struct IqLaneW {
    int w0, w1;
    float s0, s1;
    int is0, is1;
};

template <int CODE>
__device__ __forceinline__ void iq_decode_lane(const uint8_t* __restrict__ sb, int lane, IqLaneW& out) {
    const int ib  = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3
    out.s1 = 0.0f;
    out.is0 = 0;
    out.is1 = 0;
    if constexpr (CODE == DC_IQ1_S) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
        out.s0 = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1) * 0.125f;
        const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + sub]) |
                             (((static_cast<uint32_t>(hw) >> (3 * sub)) & 7u) << 8);
        const uint32_t sub_bias = (hw & 0x8000u) ? 0x09090909u : 0x07070707u;
        const uint32_t g = __ldg(&iqtab::iq1s_grid_gpu[idx]);
#if defined(__CUDA_ARCH__)
        out.w0 = static_cast<int>(__vsub4((g & 0x0F0F0F0Fu) << 3, sub_bias));
        out.w1 = static_cast<int>(__vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, sub_bias));
#else
        const uint2 gv = iq_load_iq1s_u2(idx);
        const int8_t delta = (sub_bias == 0x09090909u) ? -1 : 1;
        uint32_t r0 = 0, r1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((gv.x >> (8 * k)) & 0xFFu) * 8 + delta)) << (8 * k);
            r1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((gv.y >> (8 * k)) & 0xFFu) * 8 + delta)) << (8 * k);
        }
        out.w0 = static_cast<int>(r0);
        out.w1 = static_cast<int>(r1);
#endif
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = iq_fp16(d_bits);
        const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
        const int sh = 6 * (ib & 1) + (sub >= 2 ? 3 : 0);
        out.s0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1) * 0.125f;
        const uint8_t hb = sb[32 + ib * 2 + (sub >> 1)];
        const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + sub]) |
                             ((sub & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                        : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
        const uint32_t sub_bias = (hb & ((sub & 1) ? 0x80u : 0x08u)) ? 0x09090909u : 0x07070707u;
        const uint32_t g = __ldg(&iqtab::iq1s_grid_gpu[idx]);
#if defined(__CUDA_ARCH__)
        out.w0 = static_cast<int>(__vsub4((g & 0x0F0F0F0Fu) << 3, sub_bias));
        out.w1 = static_cast<int>(__vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, sub_bias));
#else
        const uint2 gv = iq_load_iq1s_u2(idx);
        const int8_t delta = (sub_bias == 0x09090909u) ? -1 : 1;
        uint32_t r0 = 0, r1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((gv.x >> (8 * k)) & 0xFFu) * 8 + delta)) << (8 * k);
            r1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((gv.y >> (8 * k)) & 0xFFu) * 8 + delta)) << (8 * k);
        }
        out.w0 = static_cast<int>(r0);
        out.w1 = static_cast<int>(r1);
#endif
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = iq_rd32(gidx + 4);
        out.s0 = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = __ldg(&iqtab::iq2xxs_grid[gidx[sub]]);
        const uint8_t sgn = iq_sign_byte((aux >> (7 * sub)) & 127u);
        out.w0 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval), iq_sign_mask4(sgn & 0xFu)));
        out.w1 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval >> 32), iq_sign_mask4(sgn >> 4)));
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint8_t scb = sb[66 + ib];
        out.s0 = d * (0.5f + static_cast<float>((sub < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
        const uint64_t gval = __ldg(&iqtab::iq2xs_grid[qw & 511u]);
        const uint8_t sgn = iq_sign_byte(qw >> 9);
        out.w0 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval), iq_sign_mask4(sgn & 0xFu)));
        out.w1 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval >> 32), iq_sign_mask4(sgn >> 4)));
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint8_t scb = sb[74 + ib];
        out.s0 = d * (0.5f + static_cast<float>((sub < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) |
                             ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * sub)) & 0x300u);
        const uint64_t gval = __ldg(&iqtab::iq2s_grid[idx]);
        const uint8_t sgn = sb[34 + lane];
        out.w0 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval), iq_sign_mask4(sgn & 0xFu)));
        out.w1 = static_cast<int>(iq_neg_bytes(static_cast<uint32_t>(gval >> 32), iq_sign_mask4(sgn >> 4)));
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
        out.s0 = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = iq_sign_byte((aux >> (7 * sub)) & 127u);
        const uint32_t qw = __ldg(reinterpret_cast<const uint16_t*>(sb + 2 + lane * 2));
        const uint32_t g0 = __ldg(&iqtab::iq3xxs_grid[qw & 0xFFu]);
        const uint32_t g1 = __ldg(&iqtab::iq3xxs_grid[qw >> 8]);
        out.w0 = static_cast<int>(iq_neg_bytes(g0, iq_sign_mask4(sgn & 0xFu)));
        out.w1 = static_cast<int>(iq_neg_bytes(g1, iq_sign_mask4(sgn >> 4)));
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        out.s0 = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint32_t qw = __ldg(reinterpret_cast<const uint16_t*>(sb + 2 + lane * 2));
        const uint32_t i0 = (qw & 0xFFu) | ((static_cast<uint32_t>(hb) << (8 - 2 * sub)) & 256u);
        const uint32_t i1 = (qw >> 8) | ((static_cast<uint32_t>(hb) << (7 - 2 * sub)) & 256u);
        const uint32_t g0 = __ldg(&iqtab::iq3s_grid[i0]);
        const uint32_t g1 = __ldg(&iqtab::iq3s_grid[i1]);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        out.w0 = static_cast<int>(iq_neg_bytes(g0, iq_sign_mask4(sgn & 0xFu)));
        out.w1 = static_cast<int>(iq_neg_bytes(g1, iq_sign_mask4(sgn >> 4)));
    } else if constexpr (CODE == DC_IQ4_XS) {
        const float d = iq_fp16(iq_rd16(sb));
        const uint16_t sch = iq_rd16(sb + 2);
        const uint8_t scl = sb[4 + (ib >> 1)];
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
        out.s0 = d * static_cast<float>(ls - 32);
        const uint8_t* qs = sb + 8 + ib * 16 + (sub & 1) * 8;
        const uint32_t u0 = iq_rd32(qs);
        const uint32_t u1 = iq_rd32(qs + 4);
        const uint32_t t0 = (sub < 2) ? (u0 & 0x0F0F0F0Fu) : ((u0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t t1 = (sub < 2) ? (u1 & 0x0F0F0F0Fu) : ((u1 >> 4) & 0x0F0F0F0Fu);
        const uint32_t p0 = (t0 | (t0 >> 4)) & 0x00FF00FFu;
        const uint32_t p1 = (t1 | (t1 >> 4)) & 0x00FF00FFu;
        out.w0 = static_cast<int>(iq4nl_decode_nib4((p0 & 0xFFu) | (p0 >> 8)));
        out.w1 = static_cast<int>(iq4nl_decode_nib4((p1 & 0xFFu) | (p1 >> 8)));
    } else if constexpr (CODE == DC_Q4_K) {
        const float d = iq_fp16(iq_rd16(sb));
        const float dmin = iq_fp16(iq_rd16(sb + 2));
        uint8_t sc = 0, mn = 0;
        iq_k4_sc_min(ib, sb + 4, sc, mn);
        out.s0 = d * static_cast<float>(sc);
        out.s1 = (sub == 0) ? (dmin * static_cast<float>(mn)) : 0.0f;
        const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + sub * 8;
        const uint32_t u0 = iq_rd32(qs);
        const uint32_t u1 = iq_rd32(qs + 4);
        out.w0 = static_cast<int>((ib & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu));
        out.w1 = static_cast<int>((ib & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu));
    } else if constexpr (CODE == DC_Q8_0) {
        const uint8_t* blk = sb + ib * 34;
        out.s0 = iq_fp16(iq_rd16(blk));
        out.w0 = static_cast<int>(iq_rd32(blk + 2 + sub * 8));
        out.w1 = static_cast<int>(iq_rd32(blk + 6 + sub * 8));
    } else if constexpr (CODE >= DC_R4_IQ3S_32 && CODE <= DC_R4_IQ1_16) {
        const float d_sup = *reinterpret_cast<const float*>(sb);
        const uint8_t scb = sb[4 + ib];
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + sub * 4);
        out.w0 = static_cast<int>(iq_decode_r4_nib4<CODE>(raw));
        out.w1 = static_cast<int>(iq_decode_r4_nib4<CODE>(raw >> 16));
        if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
            out.s0 = d_sup;
            out.is0 = 1 + 2 * static_cast<int>(scb & 0x0Fu);
            out.is1 = 1 + 2 * static_cast<int>(scb >> 4);
        } else {
            out.s0 = d_sup * static_cast<float>(static_cast<int>(scb));
        }
    }
}

template <int CODE>
__device__ __forceinline__ float iq_lane_dot_q8(const IqLaneW& w, const int8_t* __restrict__ xq_sb,
                                                const float2* __restrict__ xd_sb, int lane) {
    const int ib  = lane >> 2;
    const int sub = lane & 3;
    const float2 xd = xd_sb[ib];
    if constexpr (CODE >= DC_R4_IQ3S_32 && CODE <= DC_R4_IQ1_16) {
        const int x0 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + sub * 4);
        const int x1 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + 16 + sub * 4);
        if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
            const int d0 = __dp4a(w.w0, x0, 0);
            const int d1 = __dp4a(w.w1, x1, 0);
            return iq_i2f_fast(w.is0 * d0 + w.is1 * d1) * (w.s0 * xd.x);
        } else {
            int s = __dp4a(w.w0, x0, 0x4B400000);
            s = __dp4a(w.w1, x1, s);
            return (__uint_as_float(static_cast<uint32_t>(s)) - 12582912.0f) * (w.s0 * xd.x);
        }
    } else {
        const int2 x01 = *reinterpret_cast<const int2*>(xq_sb + lane * 8);
        int s = __dp4a(w.w0, x01.x, 0x4B400000);
        s = __dp4a(w.w1, x01.y, s);
        const float dot = (__uint_as_float(static_cast<uint32_t>(s)) - 12582912.0f) * (w.s0 * xd.x);
        if constexpr (CODE == DC_Q4_K) {
            return fmaf(-w.s1, xd.y, dot);
        } else {
            return dot;
        }
    }
}

template <int CODE>
__device__ __forceinline__ float iq_lane_dot_q8_parts(const IqLaneW& w, const int8_t* __restrict__ xq_sb,
                                                       float xd, int lane) {
    const int2 x01 = *reinterpret_cast<const int2*>(xq_sb + lane * 8);
    int s = __dp4a(w.w0, x01.x, 0x4B400000);
    s = __dp4a(w.w1, x01.y, s);
    return (__uint_as_float(static_cast<uint32_t>(s)) - 12582912.0f) * (w.s0 * xd);
}

// Warp-cooperative dot product: lane l (0..31) owns 8 elements [8*l .. 8*l+7] of one 256-weight GGUF block!
// Matches ncx's exact 32-lane x 8-weight/lane superblock convention (works on CUDA and AMD HIP Wave32).
__device__ __forceinline__ float iq_lane_dot_sb_f32(int code, const uint8_t* sb, const float (&xv)[8], int lane) {
    const int ib = lane >> 2;  // 0..7 (32-weight sub-block)
    const int l  = lane & 3;   // 0..3 (8-weight group inside sub-block)
    float acc = 0.0f;
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                 (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int8_t val = static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                acc = fmaf(static_cast<float>(val) + delta, xv[k], acc);
            }
            return acc * dl;
        }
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

inline bool iq_dequant_sb_host(int code, const uint8_t* sb, float* out) noexcept {
    const float d = iq_fp16_h(iq_rd16_h(sb));
    for (int ib = 0; ib < 8; ++ib) {
        for (int l = 0; l < 4; ++l) {
            const int base = ib * 32 + l * 8;
            if (code == DC_IQ1_S) {
                const uint16_t hw = iq_rd16_h(sb + 34 + ib * 2);
                const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
                const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
                const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                     (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                const uint64_t gv = iqtab::iq1s_grid[idx];
                const auto* v = reinterpret_cast<const int8_t*>(&gv);
                for (int j = 0; j < 8; ++j) out[base + j] = dl * (static_cast<float>(v[j]) + delta);
            } else if (code == DC_IQ2_XXS) {
                const uint8_t* gidx = sb + 2 + ib * 8;
                const uint32_t aux = iq_rd32_h(gidx + 4);
                const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                const uint64_t gv = iqtab::iq2xxs_grid[gidx[l]];
                const auto* v = reinterpret_cast<const uint8_t*>(&gv);
                const uint8_t sign = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) out[base + j] = dl * v[j] * ((sign >> j & 1u) ? -1.0f : 1.0f);
            } else if (code == DC_IQ2_XS) {
                const uint8_t sc = sb[66 + ib];
                const float dl = d * (0.5f + static_cast<float>(l < 2 ? sc & 15u : sc >> 4)) * 0.25f;
                const uint16_t qw = iq_rd16_h(sb + 2 + (ib * 4 + l) * 2);
                const uint64_t gv = iqtab::iq2xs_grid[qw & 511u];
                const auto* v = reinterpret_cast<const uint8_t*>(&gv);
                const uint8_t sign = iqtab::ksigns_iq2xs[qw >> 9];
                for (int j = 0; j < 8; ++j) out[base + j] = dl * v[j] * ((sign >> j & 1u) ? -1.0f : 1.0f);
            } else if (code == DC_IQ2_S) {
                const uint8_t sc = sb[74 + ib];
                const float dl = d * (0.5f + static_cast<float>(l < 2 ? sc & 15u : sc >> 4)) * 0.25f;
                const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                     ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
                const uint64_t gv = iqtab::iq2s_grid[idx];
                const auto* v = reinterpret_cast<const uint8_t*>(&gv);
                const uint8_t sign = sb[34 + ib * 4 + l];
                for (int j = 0; j < 8; ++j) out[base + j] = dl * v[j] * ((sign >> j & 1u) ? -1.0f : 1.0f);
            } else if (code == DC_IQ4_XS) {
                const uint16_t sch = iq_rd16_h(sb + 2);
                const uint8_t scl = sb[4 + (ib >> 1)];
                const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 15u) | (((sch >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
                for (int j = 0; j < 8; ++j) out[base + j] = dl * iqtab::kvalues_iq4nl[l < 2 ? qs[j] & 15u : qs[j] >> 4];
            } else {
                return false;
            }
        }
    }
    return true;
}

inline float iq_dot_sb_host(int code, const uint8_t* sb, const float* x) noexcept {
    float acc = 0.0f;
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16_h(iq_rd16_h(sb));
            const uint8_t* qs = sb + 2;
            const uint8_t* qh = sb + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t hw = iq_rd16_h(qh + ib * 2);
                const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
                const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
                float s = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                         (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                    const uint64_t gv = iqtab::iq1s_grid[idx];
                    const auto* b = reinterpret_cast<const int8_t*>(&gv);
                    for (int j = 0; j < 8; ++j) s += (static_cast<float>(b[j]) + delta) * x[ib * 32 + l * 8 + j];
                }
                acc += dl * s;
            }
            return acc;
        }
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

#endif  // __CUDACC__ || __HIP__

}  // namespace ncx
