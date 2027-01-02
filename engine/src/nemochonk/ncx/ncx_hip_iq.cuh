// ncx_hip_iq.cuh - Cleanroom AMD HIP Wave32 DP4A/v_perm_b32/DPP/INT8-WMMA GGUF IQ* / Q4_K / Q8_0 / R4 Kernels.
// Included by ncx_kernels.cu on HIP after ncx_hip_iq_repack.cuh and ncx_expert_grouped.inc (inside namespace ncx).
//
// Features:
//   1. Template-specialized zero-spill dec8_i8<CODE> across all 9 GGUF IQ/K/Q8 codecs + 5 lossless R4 codecs:
//      - Uses __builtin_amdgcn_perm (v_perm_b32), 3-instr sign negation, __popc parity signs (zero ksigns LUT),
//        and native __dp4a (v_dot4_i32_iu8 on RDNA3/3.5/4, v_dot4_i32_i8 on RDNA2).
//   2. Per-32-element symmetric int8 activation quantization (2-shuffle subblock max, exact subblock alignment).
//   3. Multi-token LDS-staged trunk GEMV (k_gemv_iq_hip<CODE, MT, RW, ACT, OutT>):
//      - Decodes every superblock ONCE across M=1..8 tokens & RW=2 rows/warp; 100% bit-exact M=1 == M=2..8!
//   4. Single-pair & Deduplicated T=2..8 verify routed expert kernels (k_expert_iq_w1/w2 + dedup):
//      - Fuses act_relu2 + per-32 int8 quantize into W1 epilogue (stored in existing sc.h, 0 extra VRAM!).
//      - Bit-exact between single-pair and dedup (1..4 pairs/expert) -> 100% lossless DMTP-5 parity!
//   5. Grouped Prefill (T >= 32):
//      - RDNA4 (gfx120x) & RDNA3/3.5 (gfx11xx): Native Wave32 INT8 WMMA 16x16x16 bucketed grouped experts.
//      - RDNA2 (gfx103x): Zero-spill Wave32 sdot4 8-token grouped experts.
//   6. Fast superblock-parallel R4 -> BF16/F32 decoder (k_decode_r4_mat) for M > 8 trunk prefill.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if defined(STRATA_USE_HIP)

namespace hipiq {

// ---- AMD Wave32 Low-Level Helpers (0 spills across gfx103x / gfx11xx / gfx120x) ----
__device__ __forceinline__ float wsum32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float wsum8(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    return v;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

__device__ __forceinline__ uint16_t rd16_a2(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t rd32_a2(const uint8_t* p) {
#if defined(__GFX12__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

__device__ __forceinline__ int sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (t * 0xFFu)) + t);
}

__device__ __forceinline__ int iq4nl_unpack4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi_v = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    return static_cast<int>(__builtin_amdgcn_perm(hi_v, lo, 0x03020100u | ((q & 0x08080808u) >> 1)));
}

__device__ __forceinline__ void r4_lut16(uint32_t raw, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int& w0, int& w1) {
    const uint32_t q_e = raw;
    const uint32_t q_o = raw >> 4;
    const uint32_t se = q_e & 0x07070707u;
    const uint32_t so = q_o & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, se);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, so);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, se);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, so);
    w0 = static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_e & 0x08080808u) >> 1)));
    w1 = static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_o & 0x08080808u) >> 1)));
}

__host__ __device__ __forceinline__ int sb_bytes_all(int code) {
    if (is_r4_code(code)) return 144;
    return iq_sb_bytes(code);
}

constexpr int sb_bytes_const(int code) {
    return (code >= DC_R4_IQ3S && code <= DC_R4_IQ1_32) ? 144 :
           (code == DC_IQ1_S ? 50 : code == DC_IQ1_M ? 56 : code == DC_IQ2_XXS ? 66 : code == DC_IQ2_XS ? 74 :
            code == DC_IQ2_S ? 82 : code == DC_IQ3_XXS ? 98 : code == DC_IQ3_S ? 110 :
            code == DC_IQ4_XS ? 136 : code == DC_Q4_K ? 144 : 272);
}

// Compile-time specialized 8-weight decoder for lane (0..31) of one 256-weight superblock -> packed signed int8x4 (w0, w1) + wsc (+ wmin for Q4_K).
template <int CODE>
__device__ __forceinline__ void dec8_i8(const uint8_t* sb, int lane, int& w0, int& w1, float& wsc, float& wmin) {
    const int ib = lane >> 2;  // 0..7 (32-weight subblock)
    const int l  = lane & 3;   // 0..3 (8-weight group inside subblock)
    wmin = 0.0f;
    if constexpr (CODE == DC_R4_IQ3S) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x07050301u, 0x0F0D0B09u, 0xF9FBFDFFu, 0xF1F3F5F7u, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ3XXS) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ2_32) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ2_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s4 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s4);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ1_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s3 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s3);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ1_32) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_IQ1_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint16_t hw = rd16_a2(sb + 34 + ib * 2);
        wsc = d * static_cast<float>(2u * ((hw >> 12) & 7u) + 1u) * 0.125f;
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + 2 + ib * 4 + l)) |
                             (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
        const bool neg = (hw & 0x8000u) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        w0 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = rd16_a2(sb + 48), s1 = rd16_a2(sb + 50), s2 = rd16_a2(sb + 52), s3 = rd16_a2(sb + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = iq_fp16(d_bits);
        const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
        const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
        wsc = d * static_cast<float>(2u * ((sw >> sh) & 7u) + 1u) * 0.125f;
        const uint8_t hb = __ldg(sb + 32 + ib * 2 + (l >> 1));
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + ib * 4 + l)) |
                             ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                      : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
        const bool neg = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        w0 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_a2(gidx + 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = iqtab::iq2xxs_grid[__ldg(gidx + l)];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_a2(sb + 2 + lane * 2);
        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 74 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + 2 + lane)) |
                             ((static_cast<uint32_t>(__ldg(sb + 66 + ib)) << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = __ldg(sb + 34 + lane);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint32_t g0 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 0)];
        const uint32_t g1 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 1)];
        w0 = sign_negate4(g0, sgn & 0xFu);
        w1 = sign_negate4(g1, sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        wsc = d * static_cast<float>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint32_t i0 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 0)) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 1)) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        w0 = sign_negate4(iqtab::iq3s_grid[i0], sgn & 0xFu);
        w1 = sign_negate4(iqtab::iq3s_grid[i1], sgn >> 4);
    } else if constexpr (CODE == DC_IQ4_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint16_t sch = rd16_a2(sb + 2);
        const uint8_t scl = __ldg(sb + 4 + (ib >> 1));
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
        wsc = d * static_cast<float>(ls - 32);
        const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
        const bool hi = (l >= 2);
        w0 = iq4nl_unpack4(rd32_a2(qs + 0), hi);
        w1 = iq4nl_unpack4(rd32_a2(qs + 4), hi);
    } else if constexpr (CODE == DC_Q4_K) {
        const float d = iq_fp16(rd16_a2(sb));
        const float dmin = iq_fp16(rd16_a2(sb + 2));
        uint8_t sc = 0, mn = 0;
        iq_k4_sc_min(ib, sb + 4, sc, mn);
        wsc = d * static_cast<float>(sc);
        wmin = dmin * static_cast<float>(mn);
        const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
        const uint32_t r0 = rd32_a2(qs + 0);
        const uint32_t r1 = rd32_a2(qs + 4);
        w0 = static_cast<int>((ib & 1) ? ((r0 >> 4) & 0x0F0F0F0Fu) : (r0 & 0x0F0F0F0Fu));
        w1 = static_cast<int>((ib & 1) ? ((r1 >> 4) & 0x0F0F0F0Fu) : (r1 & 0x0F0F0F0Fu));
    } else if constexpr (CODE == DC_Q8_0) {
        const uint8_t* blk = sb + ib * 34;
        wsc = iq_fp16(rd16_a2(blk));
        w0 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 0));
        w1 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 4));
    }
}

template <int CODE>
struct IqLdsLut {
    static constexpr int kU64 = (CODE == DC_IQ2_XXS) ? 256 : (CODE == DC_IQ2_XS) ? 512 : 1;
    static constexpr int kU32 = (CODE == DC_IQ3_XXS) ? 256 : (CODE == DC_IQ3_S) ? 512 : 1;
    uint64_t g64[kU64];
    uint32_t g32[kU32];
    __device__ __forceinline__ void load(int tid) {
        if constexpr (CODE == DC_IQ2_XXS) {
            g64[tid] = iqtab::iq2xxs_grid[tid];
        } else if constexpr (CODE == DC_IQ2_XS) {
            g64[tid] = iqtab::iq2xs_grid[tid];
            g64[tid + 256] = iqtab::iq2xs_grid[tid + 256];
        } else if constexpr (CODE == DC_IQ3_XXS) {
            g32[tid] = iqtab::iq3xxs_grid[tid];
        } else if constexpr (CODE == DC_IQ3_S) {
            g32[tid] = iqtab::iq3s_grid[tid];
            g32[tid + 256] = iqtab::iq3s_grid[tid + 256];
        }
    }
};

template <int CODE>
__device__ __forceinline__ void dec8_i8_lds(const uint8_t* sb, int lane, const IqLdsLut<CODE>& lut,
                                            int& w0, int& w1, float& wsc, float& wmin) {
    if constexpr (CODE == DC_IQ2_XXS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_a2(gidx + 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = lut.g64[__ldg(gidx + l)];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_a2(sb + 2 + lane * 2);
        const uint64_t gval = lut.g64[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint16_t gi = rd16_a2(sb + 2 + lane * 2);
        w0 = sign_negate4(lut.g32[gi & 0xFFu], sgn & 0xFu);
        w1 = sign_negate4(lut.g32[gi >> 8], sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_S) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        wsc = d * static_cast<float>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint16_t gi = rd16_a2(sb + 2 + lane * 2);
        const uint32_t i0 = static_cast<uint32_t>(gi & 0xFFu) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(gi >> 8) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        w0 = sign_negate4(lut.g32[i0], sgn & 0xFu);
        w1 = sign_negate4(lut.g32[i1], sgn >> 4);
    } else {
        dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    }
}

template <int CODE>
__device__ __forceinline__ float dot8_dp4a(int w0, int w1, float wsc, float wmin, int2 xq, float xsc) {
    int isum = __dp4a(w0, xq.x, 0);
    isum = __dp4a(w1, xq.y, isum);
    if constexpr (CODE == DC_Q4_K) {
        int sa = __dp4a(0x01010101, xq.x, 0);
        sa = __dp4a(0x01010101, xq.y, sa);
        return xsc * (wsc * static_cast<float>(isum) - wmin * static_cast<float>(sa));
    } else {
        return (wsc * xsc) * static_cast<float>(isum);
    }
}

// Per-32-element symmetric int8 quantizer: 1 warp (32 lanes x 8 elems = 256 elems = 8 subblocks of 32).
// 4 consecutive lanes share one 32-element subblock -> only 2 shuffles, 0 LDS reduction!
__device__ __forceinline__ void quant8_sub32(const float (&v)[8], int2& q_out, float& sc_out) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    sc_out = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(v[k] * inv);
        int q1 = __float2int_rn(v[k + 4] * inv);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    q_out = make_int2(static_cast<int>(p0), static_cast<int>(p1));
}

// ============================================================================
// 1. Multi-Token LDS-Staged Wave32 DP4A Trunk GEMV (M = 1..8, K % 256 == 0)
//    Unified code path for MT = 1, 2, 4, 8 with RW=2 interleaved rows/warp (2x MLP):
//    Weights loaded & decoded ONCE across M tokens; 100% bit-identical M=1 == M=2..8!
// ============================================================================
template <int CODE, int MT, int RW, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip(
    const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
    int M, int N, int K, float cs, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    // Stage 2 superblocks (512 elements) per tile -> 4.5 KiB LDS even at MT=8!
    alignas(16) __shared__ int8_t s_xq[MT][512];
    __shared__ float s_xsc[MT][16];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    s_lut.load(tid);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int n_cur = (sb0 + 1 < nsb) ? 2 : 1;
        const int tot_sb = M * n_cur;
        for (int job = warp; job < tot_sb; job += 8) {
            const int m = (n_cur == 2) ? (job >> 1) : job;
            const int u = (n_cur == 2) ? (job & 1) : 0;
            const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + (sb0 + u) * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = __bfloat162float(xm[k]);
                if constexpr (ACT) f = act_relu2(f, cs);
                v[k] = f;
            }
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[m][u * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[m][u * 8 + (lane >> 2)] = sc;
        }
        __syncthreads();

        if (row0 < N) {
            #pragma unroll 1
            for (int u = 0; u < n_cur; ++u) {
                const int sbi = sb0 + u;
                int w0[RW], w1[RW];
                float wsc[RW], wmin[RW];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int row = min(row0 + r, N - 1);
                    const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                    dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
                }
                const int sc_idx = u * 8 + (lane >> 2);
                const int x_off = u * 256 + lane * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                        const float xs = s_xsc[m][sc_idx];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Pre-allocated tiny activation quantization scratch (115 KiB total; initialized at Engine::load before hipGraph capture).
struct HipActBuf {
    int8_t* xq = nullptr;      // [8, 12288] trunk activation int8
    float* xsc = nullptr;      // [8, 384]   trunk per-32 scales
    int8_t* zbq = nullptr;     // [8, 768]   expert latent int8
    float* zbsc = nullptr;     // [8, 24]    expert latent per-32 scales
    uint64_t* w2_zstat = nullptr;  // [2] {zero_cnt, total_cnt} when NCX_W2_ZERO_STAT=1
    bool ensure() {
        if (xq && xsc && zbq && zbsc) return true;
        if (!xq && cudaMalloc(&xq, 8u * 12288u) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!xsc && cudaMalloc(&xsc, 8u * 384u * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!zbq && cudaMalloc(&zbq, 8u * 768u) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!zbsc && cudaMalloc(&zbsc, 8u * 24u * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        return true;
    }
};
static HipActBuf g_act_bufs[16];
inline HipActBuf& cur_act_buf() {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    return g_act_bufs[dev & 15];
}

inline void get_act_buf_ptrs(int8_t** xq, float** xsc) {
    auto& ab = cur_act_buf();
    if (xq) *xq = ab.xq;
    if (xsc) *xsc = ab.xsc;
}

inline void init_act_buf() {
    auto& ab = cur_act_buf();
    (void)ab.ensure();
    if (std::getenv("NCX_W2_ZERO_STAT") && std::atoi(std::getenv("NCX_W2_ZERO_STAT")) != 0 && !ab.w2_zstat) {
        if (cudaMalloc(&ab.w2_zstat, 2 * sizeof(uint64_t)) == cudaSuccess) {
            cudaMemset(ab.w2_zstat, 0, 2 * sizeof(uint64_t));
        } else {
            (void)cudaGetLastError();
        }
    }
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_quant_x_hip(
    const __nv_bfloat16* __restrict__ x, int M, int K, float cs,
    int8_t* __restrict__ xq, float* __restrict__ xsc) {
    const int nsb = K >> 8;
    const int job = static_cast<int>(blockIdx.x);
    const int m = job / nsb;
    const int sbi = job % nsb;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + sbi * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float f = __bfloat162float(xm[k]);
        if constexpr (ACT) f = act_relu2(f, cs);
        v[k] = f;
    }
    int2 q2;
    float sc;
    quant8_sub32(v, q2, sc);
    *reinterpret_cast<int2*>(xq + static_cast<size_t>(m) * K + sbi * 256 + lane * 8) = q2;
    if ((lane & 3) == 0) xsc[static_cast<size_t>(m) * (nsb * 8) + sbi * 8 + (lane >> 2)] = sc;
}

// Fast zero-LDS L0-cached GEMV for small K (<= 1536) and Q8_0 (0 LDS overhead, 2x occupancy, 100% bit-exact).
template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_l0(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = K >> 8;
    const int nsc = nsb * 8;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;

    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int row0 = (blk * 8 + warp) * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (MT <= 4 || m < M) {
                    const int2 xq = __ldg(reinterpret_cast<const int2*>(xq_g + static_cast<size_t>(m) * K + x_off));
                    const float xs = __ldg(xsc_g + static_cast<size_t>(m) * nsc + sc_idx);
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT <= 4 || m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Fast single-barrier K <= 3072 GEMV reading pre-quantized xq_g/xsc_g once into LDS (100% bit-exact with k_gemv_iq_hip).
template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    s_lut.load(tid);
    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int row0 = (blk * 8 + warp) * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Tiled pre-quantized GEMV for K > 3072 (4096, 12288): loads 3072-elem tiles from g_act_buf.xq/xsc (2-4 barriers vs 16-48).
template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast_tiled(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr int KT = 3072;
    alignas(16) __shared__ int8_t s_xq[MT][KT];
    __shared__ float s_xsc[MT][96];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;
    const int nsc_tot = nsb * 8;
    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int tk = min(KT, K - k0);
        const int tsb = tk >> 8;
        const int t16 = tk >> 4;
        const int tsc = tsb * 8;
        const int sb0 = k0 >> 8;
        const int sc0 = sb0 * 8;
        for (int idx = tid; idx < M * t16; idx += 256) {
            const int m = idx / t16;
            const int c16 = idx % t16;
            *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
                *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + k0 + c16 * 16);
        }
        for (int idx = tid; idx < M * tsc; idx += 256) {
            const int m = idx / tsc;
            const int c = idx % tsc;
            s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc_tot + sc0 + c];
        }
        __syncthreads();

        if (row0 < N) {
            #pragma unroll 1
            for (int sl = 0; sl < tsb; ++sl) {
                const int sbi = sb0 + sl;
                int w0[RW], w1[RW];
                float wsc[RW], wmin[RW];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int row = min(row0 + r, N - 1);
                    const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                    dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
                }
                const int sc_idx = sl * 8 + lane_sub;
                const int x_off = sl * 256 + lane_x8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                        const float xs = s_xsc[m][sc_idx];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 >= N) return;
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float v = wsum32(acc[r][m]);
                    if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                }
            }
        }
    }
}

// Multi-part fused fast3k GEMV: merges up to 4 same-codec GDP input projections (each N % (8*RW) == 0) into ONE grid with zero block divergence.
struct GdpIqGroup {
    const uint8_t* raw[4];
    int n[4];
    int y_off[4];
    int count;
    int total_n;
};

template <int CODE, int MT, int RW>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k_grp(
    GdpIqGroup grp, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int K, __nv_bfloat16* __restrict__ y, int ld_y) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_blks = (grp.total_n + 8 * RW - 1) / (8 * RW);
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    s_lut.load(tid);
    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int blk_row0 = blk * (8 * RW);
        if (blk_row0 >= grp.total_n) break;

        int part = 0;
        int part_base = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < grp.count && blk_row0 >= part_base + grp.n[p]) {
                part_base += grp.n[p];
                part = p + 1;
            } else {
                break;
            }
        }
        if (part >= grp.count) break;
        const uint8_t* raw = grp.raw[part];
        const int N = grp.n[part];
        const int y_off = grp.y_off[part];
        const int row0 = (blk_row0 - part_base) + warp * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
}

template <int CODE, bool ACT, typename OutT>
inline void dispatch_gemv_iq_mt(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st,
                                int ld_y = 0, int y_off = 0, bool x_prequant = false) {
    constexpr int RW = 2;
    const int ldy = ld_y > 0 ? ld_y : N;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const dim3 grid(static_cast<unsigned>(total_blks));
    static const bool preq_on = !std::getenv("NCX_HIP_PREQ") || std::atoi(std::getenv("NCX_HIP_PREQ")) != 0;
    static const bool persist_on = !std::getenv("NCX_HIP_PERSIST") || std::atoi(std::getenv("NCX_HIP_PERSIST")) != 0;
    static const bool l0_on = !std::getenv("NCX_HIP_L0") || std::atoi(std::getenv("NCX_HIP_L0")) != 0;
    auto& ab = cur_act_buf();
    if (preq_on && K <= 12288 && M <= 8 && ab.xq && ab.xsc) {
        if (!x_prequant) k_quant_x_hip<ACT><<<M * (K >> 8), 32, 0, st>>>(x, M, K, cs, ab.xq, ab.xsc);
        const dim3 pgrid(static_cast<unsigned>((persist_on && total_blks > 320) ? 320 : total_blks));
        if (l0_on && M >= 2 && M <= 4 && (K <= 1536 || CODE == DC_Q8_0)) {
            if (M == 2) k_gemv_iq_hip_l0<CODE, 2, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 3) k_gemv_iq_hip_l0<CODE, 3, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else k_gemv_iq_hip_l0<CODE, 4, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            return;
        }
        if (K <= 3072) {
            if (M == 1) k_gemv_iq_hip_fast3k<CODE, 1, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 2) k_gemv_iq_hip_fast3k<CODE, 2, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 3) k_gemv_iq_hip_fast3k<CODE, 3, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 4) k_gemv_iq_hip_fast3k<CODE, 4, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 5) k_gemv_iq_hip_fast3k<CODE, 5, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 6) k_gemv_iq_hip_fast3k<CODE, 6, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else k_gemv_iq_hip_fast3k<CODE, 8, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            return;
        }
        if (M == 1) k_gemv_iq_hip_fast_tiled<CODE, 1, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 2) k_gemv_iq_hip_fast_tiled<CODE, 2, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 3) k_gemv_iq_hip_fast_tiled<CODE, 3, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 4) k_gemv_iq_hip_fast_tiled<CODE, 4, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 5) k_gemv_iq_hip_fast_tiled<CODE, 5, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 6) k_gemv_iq_hip_fast_tiled<CODE, 6, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else k_gemv_iq_hip_fast_tiled<CODE, 8, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        return;
    }
    if (M == 1) k_gemv_iq_hip<CODE, 1, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 2) k_gemv_iq_hip<CODE, 2, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 3) k_gemv_iq_hip<CODE, 3, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 4) k_gemv_iq_hip<CODE, 4, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 5) k_gemv_iq_hip<CODE, 5, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 6) k_gemv_iq_hip<CODE, 6, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else k_gemv_iq_hip<CODE, 8, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
}

template <int CODE>
inline void dispatch_gemv_iq_grp(const GdpIqGroup& grp, int M, int K, __nv_bfloat16* y, int ld_y, cudaStream_t st) {
    constexpr int RW = 2;
    auto& ab = cur_act_buf();
    static const bool persist_on = !std::getenv("NCX_HIP_PERSIST") || std::atoi(std::getenv("NCX_HIP_PERSIST")) != 0;
    const int total_blks = (grp.total_n + 8 * RW - 1) / (8 * RW);
    const dim3 grid(static_cast<unsigned>((persist_on && total_blks > 320) ? 320 : total_blks));
    if (M == 1) k_gemv_iq_hip_fast3k_grp<CODE, 1, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 2) k_gemv_iq_hip_fast3k_grp<CODE, 2, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 3) k_gemv_iq_hip_fast3k_grp<CODE, 3, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 4) k_gemv_iq_hip_fast3k_grp<CODE, 4, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 5) k_gemv_iq_hip_fast3k_grp<CODE, 5, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 6) k_gemv_iq_hip_fast3k_grp<CODE, 6, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else k_gemv_iq_hip_fast3k_grp<CODE, 8, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
}

template <int CODE, int MT, int RW>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k_argmax(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, float* __restrict__ blk_val, int32_t* __restrict__ blk_id, int n_blk) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ float s_bval[MT][8];
    __shared__ int32_t s_bid[MT][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    if (row0 < N) {
        const int lane_sub = lane >> 2;
        const int lane_x8 = lane * 8;
        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float bv = -3.402823466e+38f;
            int32_t bi = N;
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float v = wsum32(acc[r][m]);
                if (row0 + r < N && (v > bv || (v == bv && (row0 + r) < bi))) {
                    bv = v;
                    bi = row0 + r;
                }
            }
            if (lane == 0) {
                s_bval[m][warp] = bv;
                s_bid[m][warp] = bi;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float bv = s_bval[m][0];
        int32_t bi = s_bid[m][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v = s_bval[m][w];
            const int32_t id = s_bid[m][w];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        blk_val[static_cast<size_t>(m) * n_blk + blockIdx.x] = bv;
        blk_id[static_cast<size_t>(m) * n_blk + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) k_reduce_blk_argmax(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_id, int n_blk,
    int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* vals = blk_val + static_cast<size_t>(m) * n_blk;
    const int32_t* ids = blk_id + static_cast<size_t>(m) * n_blk;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < n_blk; i += 256) {
        const float v = vals[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_v[0];
        int32_t fi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_id[m] = fi;
        out_val[m] = fv;
    }
}

template <int CODE>
inline void dispatch_gemv_iq_argmax_mt(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                                       float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st) {
    constexpr int RW = 2;
    auto& ab = cur_act_buf();
    const int n_blk = (N + 8 * RW - 1) / (8 * RW);
    k_quant_x_hip<false><<<M * (K >> 8), 32, 0, st>>>(x, M, K, 0.0f, ab.xq, ab.xsc);
    float* blk_val = scratch_f32;
    int32_t* blk_id = reinterpret_cast<int32_t*>(scratch_f32 + static_cast<size_t>(M) * n_blk);
    const dim3 grid(static_cast<unsigned>(n_blk));
    if (M == 1)      k_gemv_iq_hip_fast3k_argmax<CODE, 1, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 2) k_gemv_iq_hip_fast3k_argmax<CODE, 2, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M <= 4) k_gemv_iq_hip_fast3k_argmax<CODE, 4, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 5) k_gemv_iq_hip_fast3k_argmax<CODE, 5, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 6) k_gemv_iq_hip_fast3k_argmax<CODE, 6, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else             k_gemv_iq_hip_fast3k_argmax<CODE, 8, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    k_reduce_blk_argmax<<<M, 256, 0, st>>>(blk_val, blk_id, n_blk, out_id, out_val);
}

inline bool launch_gemv_iq_argmax_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                                      float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st) {
    auto& ab = cur_act_buf();
    if (M < 1 || M > 8 || K > 3072 || (K & 255) != 0 || !scratch_f32 || !ab.xq || !ab.xsc) return false;
    switch (code) {
        case DC_IQ1_S:     dispatch_gemv_iq_argmax_mt<DC_IQ1_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ1_M:     dispatch_gemv_iq_argmax_mt<DC_IQ1_M>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ2_XXS:   dispatch_gemv_iq_argmax_mt<DC_IQ2_XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_IQ2_XS:    dispatch_gemv_iq_argmax_mt<DC_IQ2_XS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);    return true;
        case DC_IQ2_S:     dispatch_gemv_iq_argmax_mt<DC_IQ2_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ3_XXS:   dispatch_gemv_iq_argmax_mt<DC_IQ3_XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_IQ3_S:     dispatch_gemv_iq_argmax_mt<DC_IQ3_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ4_XS:    dispatch_gemv_iq_argmax_mt<DC_IQ4_XS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);    return true;
        case DC_Q4_K:      dispatch_gemv_iq_argmax_mt<DC_Q4_K>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);      return true;
        case DC_Q8_0:      dispatch_gemv_iq_argmax_mt<DC_Q8_0>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);      return true;
        case DC_R4_IQ3S:   dispatch_gemv_iq_argmax_mt<DC_R4_IQ3S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_R4_IQ3XXS: dispatch_gemv_iq_argmax_mt<DC_R4_IQ3XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ2_32: dispatch_gemv_iq_argmax_mt<DC_R4_IQ2_32>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ2_16: dispatch_gemv_iq_argmax_mt<DC_R4_IQ2_16>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ1_16: dispatch_gemv_iq_argmax_mt<DC_R4_IQ1_16>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ1_32: dispatch_gemv_iq_argmax_mt<DC_R4_IQ1_32>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        default: return false;
    }
}

template <bool ACT, typename OutT>
inline bool launch_gemv_iq_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st,
                               int ld_y = 0, int y_off = 0, bool x_prequant = false) {
    if (M < 1 || M > 8 || (K & 255) != 0) return false;
    switch (code) {
        case DC_IQ1_S:     dispatch_gemv_iq_mt<DC_IQ1_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ1_M:     dispatch_gemv_iq_mt<DC_IQ1_M,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_XXS:   dispatch_gemv_iq_mt<DC_IQ2_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_XS:    dispatch_gemv_iq_mt<DC_IQ2_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_S:     dispatch_gemv_iq_mt<DC_IQ2_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ3_XXS:   dispatch_gemv_iq_mt<DC_IQ3_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ3_S:     dispatch_gemv_iq_mt<DC_IQ3_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ4_XS:    dispatch_gemv_iq_mt<DC_IQ4_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_Q4_K:      dispatch_gemv_iq_mt<DC_Q4_K,      ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_Q8_0:      dispatch_gemv_iq_mt<DC_Q8_0,      ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ3S:   dispatch_gemv_iq_mt<DC_R4_IQ3S,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ3XXS: dispatch_gemv_iq_mt<DC_R4_IQ3XXS, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ2_32: dispatch_gemv_iq_mt<DC_R4_IQ2_32, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ2_16: dispatch_gemv_iq_mt<DC_R4_IQ2_16, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ1_16: dispatch_gemv_iq_mt<DC_R4_IQ1_16, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ1_32: dispatch_gemv_iq_mt<DC_R4_IQ1_32, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        default: return false;
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_gemv_bf16_pair_hip(
    const __nv_bfloat16* __restrict__ w0, int n0, int off0,
    const __nv_bfloat16* __restrict__ w1, int n1, int off1,
    const __nv_bfloat16* __restrict__ x, int M, int K, int ld_y, __nv_bfloat16* __restrict__ dst) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tot = n0 + n1;
    if (g >= tot) return;
    const bool is1 = (g >= n0);
    const int r = is1 ? (g - n0) : g;
    const int y_col = is1 ? (off1 + r) : (off0 + r);
    const __nv_bfloat16* wr = (is1 ? w1 : w0) + static_cast<size_t>(r) * static_cast<size_t>(K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(wf[j], __bfloat162float(xb[j]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = wsum32(acc[m]);
            if (lane == 0) dst[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_col] = __float2bfloat16(v);
        }
    }
}

inline void launch_gdp_in_iq6_hip(
    const int codes[4], const uint8_t* const raws[4], const int ns[4],
    const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
    const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st, bool x_prequant = false) {
    const int ld_y = ns[0] + ns[1] + ns[2] + ns[3] + n_decay + n_beta;
    static const bool preq_on = !std::getenv("NCX_HIP_PREQ") || std::atoi(std::getenv("NCX_HIP_PREQ")) != 0;
    auto& ab = cur_act_buf();
    const bool preq = preq_on && K <= 3072 && M <= 8 && ab.xq && ab.xsc;
    if (preq && !x_prequant) k_quant_x_hip<false><<<M * (K >> 8), 32, 0, st>>>(x, M, K, 0.0f, ab.xq, ab.xsc);
    const int offs[4] = {0, ns[0], ns[0] + ns[1], ns[0] + ns[1] + ns[2]};
    const bool aligned16 = ((ns[0] | ns[1] | ns[2] | ns[3]) & 15) == 0;
    if (preq && aligned16) {
        bool done[4] = {false, false, false, false};
        for (int p = 0; p < 4; ++p) {
            if (done[p]) continue;
            GdpIqGroup grp{};
            const int c = codes[p];
            for (int q = p; q < 4; ++q) {
                if (!done[q] && codes[q] == c) {
                    grp.raw[grp.count] = raws[q];
                    grp.n[grp.count] = ns[q];
                    grp.y_off[grp.count] = offs[q];
                    grp.total_n += ns[q];
                    ++grp.count;
                    done[q] = true;
                }
            }
            switch (c) {
                case DC_IQ1_S:     dispatch_gemv_iq_grp<DC_IQ1_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ1_M:     dispatch_gemv_iq_grp<DC_IQ1_M>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_XXS:   dispatch_gemv_iq_grp<DC_IQ2_XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_XS:    dispatch_gemv_iq_grp<DC_IQ2_XS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_S:     dispatch_gemv_iq_grp<DC_IQ2_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ3_XXS:   dispatch_gemv_iq_grp<DC_IQ3_XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ3_S:     dispatch_gemv_iq_grp<DC_IQ3_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ4_XS:    dispatch_gemv_iq_grp<DC_IQ4_XS>(grp, M, K, dst, ld_y, st); break;
                case DC_Q4_K:      dispatch_gemv_iq_grp<DC_Q4_K>(grp, M, K, dst, ld_y, st); break;
                case DC_Q8_0:      dispatch_gemv_iq_grp<DC_Q8_0>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ3S:   dispatch_gemv_iq_grp<DC_R4_IQ3S>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ3XXS: dispatch_gemv_iq_grp<DC_R4_IQ3XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ2_32: dispatch_gemv_iq_grp<DC_R4_IQ2_32>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ2_16: dispatch_gemv_iq_grp<DC_R4_IQ2_16>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ1_16: dispatch_gemv_iq_grp<DC_R4_IQ1_16>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ1_32: dispatch_gemv_iq_grp<DC_R4_IQ1_32>(grp, M, K, dst, ld_y, st); break;
                default:
                    for (int k = 0; k < grp.count; ++k)
                        launch_gemv_iq_hip<false, __nv_bfloat16>(c, grp.raw[k], x, M, grp.n[k], K, 0.0f, dst, st, ld_y, grp.y_off[k], preq);
                    break;
            }
        }
    } else {
        for (int p = 0; p < 4; ++p) {
            launch_gemv_iq_hip<false, __nv_bfloat16>(codes[p], raws[p], x, M, ns[p], K, 0.0f, dst, st, ld_y, offs[p], preq);
        }
    }
    const int off_d = ns[0] + ns[1] + ns[2] + ns[3];
    const dim3 g_db(static_cast<unsigned>((n_decay + n_beta + 7) / 8));
    if (M <= 1)      k_gemv_bf16_pair_hip<1><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 2) k_gemv_bf16_pair_hip<2><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 3) k_gemv_bf16_pair_hip<3><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 4) k_gemv_bf16_pair_hip<4><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 5) k_gemv_bf16_pair_hip<5><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 6) k_gemv_bf16_pair_hip<6><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else             k_gemv_bf16_pair_hip<8><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
}

// ============================================================================
// 2. Fast Superblock-Parallel R4 -> BF16 / F32 Decoder (for M > 8 trunk prefill)
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_decode_iq_h_hip(const uint8_t* __restrict__ src, int n_sb, __half* __restrict__ out) {
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * static_cast<size_t>(SBB);
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    const int8_t* p0 = reinterpret_cast<const int8_t*>(&w0);
    const int8_t* p1 = reinterpret_cast<const int8_t*>(&w1);
    __half2 h[4];
    if constexpr (CODE == DC_Q4_K) {
        h[0] = __floats2half2_rn(wsc * static_cast<float>(p0[0]) - wmin, wsc * static_cast<float>(p0[1]) - wmin);
        h[1] = __floats2half2_rn(wsc * static_cast<float>(p0[2]) - wmin, wsc * static_cast<float>(p0[3]) - wmin);
        h[2] = __floats2half2_rn(wsc * static_cast<float>(p1[0]) - wmin, wsc * static_cast<float>(p1[1]) - wmin);
        h[3] = __floats2half2_rn(wsc * static_cast<float>(p1[2]) - wmin, wsc * static_cast<float>(p1[3]) - wmin);
    } else {
        h[0] = __floats2half2_rn(wsc * static_cast<float>(p0[0]), wsc * static_cast<float>(p0[1]));
        h[1] = __floats2half2_rn(wsc * static_cast<float>(p0[2]), wsc * static_cast<float>(p0[3]));
        h[2] = __floats2half2_rn(wsc * static_cast<float>(p1[0]), wsc * static_cast<float>(p1[1]));
        h[3] = __floats2half2_rn(wsc * static_cast<float>(p1[2]), wsc * static_cast<float>(p1[3]));
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(sb_idx) * 256u + lane * 8) = *reinterpret_cast<const uint4*>(h);
}

inline bool launch_decode_iq_h_hip(int code, const uint8_t* src, int n_sb, __half* out, cudaStream_t st) {
    const int grid = (n_sb + 7) / 8;
    switch (code) {
        case DC_IQ1_S:     k_decode_iq_h_hip<DC_IQ1_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ1_M:     k_decode_iq_h_hip<DC_IQ1_M><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ2_XXS:   k_decode_iq_h_hip<DC_IQ2_XXS><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_IQ2_XS:    k_decode_iq_h_hip<DC_IQ2_XS><<<grid, 256, 0, st>>>(src, n_sb, out);    return true;
        case DC_IQ2_S:     k_decode_iq_h_hip<DC_IQ2_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ3_XXS:   k_decode_iq_h_hip<DC_IQ3_XXS><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_IQ3_S:     k_decode_iq_h_hip<DC_IQ3_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ4_XS:    k_decode_iq_h_hip<DC_IQ4_XS><<<grid, 256, 0, st>>>(src, n_sb, out);    return true;
        case DC_Q4_K:      k_decode_iq_h_hip<DC_Q4_K><<<grid, 256, 0, st>>>(src, n_sb, out);      return true;
        case DC_Q8_0:      k_decode_iq_h_hip<DC_Q8_0><<<grid, 256, 0, st>>>(src, n_sb, out);      return true;
        case DC_R4_IQ3S:   k_decode_iq_h_hip<DC_R4_IQ3S><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_R4_IQ3XXS: k_decode_iq_h_hip<DC_R4_IQ3XXS><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32: k_decode_iq_h_hip<DC_R4_IQ2_32><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16: k_decode_iq_h_hip<DC_R4_IQ2_16><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16: k_decode_iq_h_hip<DC_R4_IQ1_16><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_32: k_decode_iq_h_hip<DC_R4_IQ1_32><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}

template <int CODE, typename OutT>
__global__ void __launch_bounds__(256) k_decode_r4_mat(const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * 144u;
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    OutT* dst = out + static_cast<size_t>(sb_idx) * 256u + lane * 8;
    const uint32_t mw[2] = {static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t q = static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
        dst[k] = cvt_out<OutT>(static_cast<float>(q) * wsc);
    }
}

template <typename OutT>
inline bool launch_decode_r4(int code, const uint8_t* src, int rows, int cols, OutT* out, cudaStream_t st) {
    if (!is_r4_code(code)) return false;
    const int n_sb = static_cast<int>((static_cast<int64_t>(rows) * cols) >> 8);
    const dim3 grid(static_cast<unsigned>((n_sb + 7) / 8));
    switch (code) {
        case DC_R4_IQ3S:   k_decode_r4_mat<DC_R4_IQ3S,   OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ3XXS: k_decode_r4_mat<DC_R4_IQ3XXS, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32: k_decode_r4_mat<DC_R4_IQ2_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16: k_decode_r4_mat<DC_R4_IQ2_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16: k_decode_r4_mat<DC_R4_IQ1_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_32: k_decode_r4_mat<DC_R4_IQ1_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}
inline bool launch_decode_r4_bf16(int code, const uint8_t* src, int rows, int cols, __nv_bfloat16* out, cudaStream_t st) {
    return launch_decode_r4<__nv_bfloat16>(code, src, rows, cols, out, st);
}
inline bool launch_decode_r4_f32(int code, const uint8_t* src, int rows, int cols, float* out, cudaStream_t st) {
    return launch_decode_r4<float>(code, src, rows, cols, out, st);
}

// ============================================================================
// 3. Wave32 DP4A Single-Pair Routed Experts (W1 with fused relu^2 + q32 epilogue, W2)
//    Stores quantized intermediate activations directly inside existing sc.h:
//      pair p slot [p*4096 floats = 16384 B]:
//        bytes [0 .. 4095]    = int8_t aq[4096]
//        bytes [4096 .. 4607] = float  asc[128] (per-32 subblock scales!)
//    Zero extra VRAM, zero extra launches, eliminates 1.15M tanhf calls/token!
// ============================================================================
__device__ __forceinline__ int8_t* hbuf_aq_ptr(float* hbuf, int p) {
    return reinterpret_cast<int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ const int8_t* hbuf_aq_cptr(const float* hbuf, int p) {
    return reinterpret_cast<const int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ float* hbuf_as_ptr(float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}
__device__ __forceinline__ const float* hbuf_as_cptr(const float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}

// Quantize 128 floats in hs[0..127] with fused act_relu2 -> 128 int8 + 4 float per-32 scales (1 warp = 32 lanes x 4 elems!)
__device__ __forceinline__ void epilogue_act_q32_128(
    const float* hs, int lane, float clamp_scale, int8_t* dst_aq128, float* dst_as4) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                  act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    // 8 consecutive lanes = 32 elements -> 3 shuffles (xor 1, 2, 4)!
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q = __float2int_rn(v[k] * inv);
        q = max(-127, min(127, q));
        pk |= (static_cast<uint32_t>(q & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint32_t*>(dst_aq128 + lane * 4) = pk;
    if ((lane & 7) == 0) dst_as4[lane >> 3] = sc;
}

// Single-launch latent pre-quantizer for routed experts (K=768 = 3 superblocks, 96 threads = 3 warps per token).
__global__ void __launch_bounds__(96) k_quant_zb_hip(
    const __nv_bfloat16* __restrict__ zb, int T, int8_t* __restrict__ zq, float* __restrict__ zsc) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * 768u + warp * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
    int2 q2;
    float sc;
    quant8_sub32(v, q2, sc);
    *reinterpret_cast<int2*>(zq + static_cast<size_t>(tok) * 768u + warp * 256 + lane * 8) = q2;
    if ((lane & 3) == 0) zsc[static_cast<size_t>(tok) * 24u + warp * 8 + (lane >> 2)] = sc;
}

// All-8-warps-parallel 256-row/block pre-quantized W1 (16 blocks/pair, 1 tanhf/lane, 100% bit-exact!)
template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_hip_preq(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[COLS];
    __shared__ float s_xsc[24];
    alignas(16) __shared__ float hs[8][32];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    s_lut.load(tid);
    if (tid < 48) {
        *reinterpret_cast<uint4*>(&s_xq[tid * 16]) =
            *reinterpret_cast<const uint4*>(zq + static_cast<size_t>(tok) * COLS + tid * 16);
    }
    if (tid < 24) s_xsc[tid] = zsc[static_cast<size_t>(tok) * 24u + tid];
    __syncthreads();

    int2 xq[3];
    float xs[3];
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
    }

    #pragma unroll 1
    for (int g = 0; g < 16; ++g) {
        const int r0 = chunk * 256 + warp * 32 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            hs[warp][g * 2 + 0] = v0;
            hs[warp][g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    const float v = act_relu2(hs[warp][lane], clamp_scale);
    float m = fabsf(v);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x161, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x162, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x164, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x168, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(m), 0x76543210, 0xfedcba98, false, false)));
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
#endif
    const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    hbuf_aq_ptr(hbuf, p)[chunk * 256 + warp * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) hbuf_as_ptr(hbuf, p)[chunk * 8 + warp] = sc;
}

__global__ void __launch_bounds__(256) k_w2_zstat_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, uint64_t* __restrict__ zstat) {
    const int p = pl ? pl[blockIdx.x] : static_cast<int>(blockIdx.x);
    if (tab[ids[p]].base == nullptr) return;
    const int8_t* aq = hbuf_aq_cptr(hbuf, p);
    const int tid = threadIdx.x;
    uint32_t z = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (aq[tid * 16 + i] == 0) ++z;
    }
    __shared__ uint32_t sz;
    if (tid == 0) sz = 0u;
    __syncthreads();
    if (z) atomicAdd(&sz, z);
    __syncthreads();
    if (tid == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&zstat[0]), (unsigned long long)sz);
        atomicAdd(reinterpret_cast<unsigned long long*>(&zstat[1]), 4096ull);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    alignas(16) __shared__ int8_t s_xq[COLS];
    __shared__ float s_xsc[24];
    alignas(16) __shared__ float hs[128];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    s_lut.load(static_cast<int>(threadIdx.x));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize the 3 superblocks (768 elems = 24 subblocks of 32)
    if (warp < 3) {
        const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[warp * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[warp * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    int2 xq[3];
    float xs[3];
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
    }

    // Each warp owns 16 output rows (8 steps of RW=2 interleaved for 2x memory-level parallelism!)
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            hs[warp * 16 + g * 2 + 0] = v0;
            hs[warp * 16 + g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        epilogue_act_q32_128(hs, lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    alignas(16) __shared__ int8_t s_xq[4096];
    __shared__ float s_xsc[128];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_lut.load(tid);
    // 256 threads load 4096 int8 (1 uint4/thread) + 128 float scales -> 4.5 KiB LDS!
    const int8_t* aq = hbuf_aq_cptr(hbuf, p);
    const float* as = hbuf_as_cptr(hbuf, p);
    *reinterpret_cast<uint4*>(&s_xq[tid * 16]) = *reinterpret_cast<const uint4*>(aq + tid * 16);
    if (tid < 128) s_xsc[tid] = as[tid];
    __syncthreads();

    const uint8_t* base = d.base + d.w2off;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (int sbi = 0; sbi < 16; ++sbi) {
        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        const float xs = s_xsc[sbi * 8 + (lane >> 2)];
        int w0, w1;
        float wsc, wmin;
        dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
        a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
        a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
    }
    const float v0 = wsum32(a0);
    const float v1 = wsum32(a1);
    if (lane == 0) {
        y[static_cast<size_t>(p) * ROWS + r0 + 0] = v0;
        y[static_cast<size_t>(p) * ROWS + r0 + 1] = v1;
    }
}

// ============================================================================
// 4. Deduplicated T = 2..8 Verify Routed Experts (1..4 pairs share weight loads & decode)
//    100% BIT-IDENTICAL to single-pair k_expert_iq_w1_hip / k_expert_iq_w2_hip!
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][COLS];
    __shared__ float s_xsc[4][24];
    alignas(16) __shared__ float hs[4][128];
    __shared__ IqLdsLut<CODE> s_lut;

    s_lut.load(static_cast<int>(threadIdx.x));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize all cnt (1..4) token latent vectors identically to single-pair W1
    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = it_p[it * 4 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w00, w01, ws0, wm0);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w10, w11, ws1, wm1);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][sbi * 256 + lane * 8]);
                const float xs = s_xsc[q][sbi * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v0 = wsum32(a0[q]);
            const float v1 = wsum32(a1[q]);
            if (lane == 0) {
                hs[q][warp * 16 + g * 2 + 0] = v0;
                hs[q][warp * 16 + g * 2 + 1] = v1;
            }
        }
    }
    __syncthreads();

    // Warps 0..cnt-1 concurrently run the exact same epilogue as single-pair W1
    if (warp < cnt) {
        const int p = it_p[it * 4 + warp];
        epilogue_act_q32_128(hs[warp], lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, KT = 1024;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][KT];
    __shared__ float s_xsc[4][32];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    s_lut.load(tid);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    // Fast path for cnt == 1 (~60-67% of experts): single-barrier full-4096 LDS load, identical to k_expert_iq_w2_hip!
    if (cnt == 1) {
        const int p0 = it_p[it * 4];
        int8_t* s_xq1 = &s_xq[0][0];
        float* s_xsc1 = &s_xsc[0][0];
        *reinterpret_cast<uint4*>(&s_xq1[tid * 16]) = *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, p0) + tid * 16);
        if (tid < 128) s_xsc1[tid] = hbuf_as_cptr(hbuf, p0)[tid];
        __syncthreads();
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (int sbi = 0; sbi < 16; ++sbi) {
            const int2 xq = *reinterpret_cast<const int2*>(&s_xq1[sbi * 256 + lane * 8]);
            const float xs = s_xsc1[sbi * 8 + (lane >> 2)];
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            y[static_cast<size_t>(p0) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(p0) * ROWS + r0 + 1] = v1;
        }
        return;
    }

    int ps[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) ps[q] = (q < cnt) ? it_p[it * 4 + q] : 0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int st4 = 0; st4 < COLS / KT; ++st4) {
        const int k0 = st4 * KT;
        const int sb0 = st4 * 4;
        // 256 threads load cnt * 64 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 64) {
            const int q = tid >> 6, c16 = tid & 63;
            *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, ps[q]) + k0 + c16 * 16);
        }
        if (tid < cnt * 32) {
            const int q = tid >> 5, s32 = tid & 31;
            s_xsc[q][s32] = hbuf_as_cptr(hbuf, ps[q])[st4 * 32 + s32];
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            const int sbi = sb0 + u;
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w00, w01, ws0, wm0);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w10, w11, ws1, wm1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][u * 256 + lane * 8]);
                const float xs = s_xsc[q][u * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q >= cnt) break;
        const float v0 = wsum32(a0[q]);
        const float v1 = wsum32(a1[q]);
        if (lane == 0) {
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 1] = v1;
        }
    }
}

// ============================================================================
// 4b. Subblock-Coalesced 8-Lane-Per-Row (4x2 = 8 Rows/Warp) Routed IQ1/IQ2 Experts
//     Each lane owns a complete 32-element subblock (1x d/scale load, 8x sdot4 -> 1x FP32 FMA).
//     0-ULP row-invariant across T=1..8 (MAX_CNT=1 == MAX_CNT=4).
// ============================================================================
inline bool is_sub8_iq_code(int code) {
    return code == DC_IQ1_S || code == DC_IQ1_M || code == DC_IQ2_XXS || code == DC_IQ2_XS || code == DC_IQ2_S;
}

template <int CODE>
struct Sub8IqLdsLut {
    static constexpr int kU64 = (CODE == DC_IQ2_XXS) ? 256 : (CODE == DC_IQ2_XS) ? 512 : (CODE == DC_IQ2_S) ? 1024 : 1;
    static constexpr int kU32 = (CODE == DC_IQ1_S || CODE == DC_IQ1_M) ? 2048 : 1;
    uint64_t g64[kU64];
    uint32_t g32[kU32];
    __device__ __forceinline__ void load(int tid) {
        if constexpr (CODE == DC_IQ2_XXS) {
            g64[tid] = iqtab::iq2xxs_grid[tid];
        } else if constexpr (CODE == DC_IQ2_XS) {
            #pragma unroll
            for (int i = tid; i < 512; i += 256) g64[i] = iqtab::iq2xs_grid[i];
        } else if constexpr (CODE == DC_IQ2_S) {
            #pragma unroll
            for (int i = tid; i < 1024; i += 256) g64[i] = iqtab::iq2s_grid[i];
        } else if constexpr (CODE == DC_IQ1_S || CODE == DC_IQ1_M) {
            #pragma unroll
            for (int i = tid; i < 2048; i += 256) g32[i] = iqtab::iq1s_grid_gpu[i];
        }
    }
};

template <int CODE, int MT, int XS, int SS>
__device__ __forceinline__ void sub8_rw2_acc_sb(
    const uint8_t* sb0, const uint8_t* sb1, int ib, const Sub8IqLdsLut<CODE>& lut,
    const int8_t (&s_xq)[MT][XS], const float (&s_xsc)[MT][SS],
    int x_off, int sc_idx, int cnt, float (&acc0)[MT], float (&acc1)[MT]) {
    if constexpr (CODE == DC_IQ2_XXS) {
        const float d0 = iq_fp16(rd16_a2(sb0)), d1 = iq_fp16(rd16_a2(sb1));
        const uint32_t g0 = rd32_a2(sb0 + 2 + ib * 8), a0 = rd32_a2(sb0 + 6 + ib * 8);
        const uint32_t g1 = rd32_a2(sb1 + 2 + ib * 8), a1 = rd32_a2(sb1 + 6 + ib * 8);
        const float wsc0 = d0 * (0.5f + static_cast<float>(a0 >> 28)) * 0.25f;
        const float wsc1 = d1 * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        int s0[MT], s1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { s0[m] = 0; s1[m] = 0; }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gv0 = lut.g64[(g0 >> (8 * l)) & 0xFFu];
            const uint64_t gv1 = lut.g64[(g1 >> (8 * l)) & 0xFFu];
            const uint8_t sg0 = r4_ksigns((a0 >> (7 * l)) & 127u);
            const uint8_t sg1 = r4_ksigns((a1 >> (7 * l)) & 127u);
            const int w00 = sign_negate4(static_cast<uint32_t>(gv0), sg0 & 0xFu);
            const int w01 = sign_negate4(static_cast<uint32_t>(gv0 >> 32), sg0 >> 4);
            const int w10 = sign_negate4(static_cast<uint32_t>(gv1), sg1 & 0xFu);
            const int w11 = sign_negate4(static_cast<uint32_t>(gv1 >> 32), sg1 >> 4);
            const int xoff = x_off + ib * 32 + l * 8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][xoff]);
                s0[m] = __dp4a(w00, xq.x, s0[m]); s0[m] = __dp4a(w01, xq.y, s0[m]);
                s1[m] = __dp4a(w10, xq.x, s1[m]); s1[m] = __dp4a(w11, xq.y, s1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= cnt) break;
            const float xs = s_xsc[m][sc_idx];
            acc0[m] = __fmaf_rn(__fmul_rn(wsc0, xs), static_cast<float>(s0[m]), acc0[m]);
            acc1[m] = __fmaf_rn(__fmul_rn(wsc1, xs), static_cast<float>(s1[m]), acc1[m]);
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d0 = iq_fp16(rd16_a2(sb0)), d1 = iq_fp16(rd16_a2(sb1));
        const uint8_t scb0 = __ldg(sb0 + 66 + ib), scb1 = __ldg(sb1 + 66 + ib);
        const float w0l = d0 * (0.5f + static_cast<float>(scb0 & 0x0Fu)) * 0.25f;
        const float w0h = d0 * (0.5f + static_cast<float>(scb0 >> 4)) * 0.25f;
        const float w1l = d1 * (0.5f + static_cast<float>(scb1 & 0x0Fu)) * 0.25f;
        const float w1h = d1 * (0.5f + static_cast<float>(scb1 >> 4)) * 0.25f;
        const uint32_t q0l = rd32_a2(sb0 + 2 + ib * 8), q0h = rd32_a2(sb0 + 6 + ib * 8);
        const uint32_t q1l = rd32_a2(sb1 + 2 + ib * 8), q1h = rd32_a2(sb1 + 6 + ib * 8);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int s0[MT], s1[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) { s0[m] = 0; s1[m] = 0; }
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int l = half * 2 + k;
                const uint32_t p0 = half ? q0h : q0l, p1 = half ? q1h : q1l;
                const uint16_t qw0 = k ? (p0 >> 16) : (p0 & 0xFFFFu);
                const uint16_t qw1 = k ? (p1 >> 16) : (p1 & 0xFFFFu);
                const uint64_t gv0 = lut.g64[qw0 & 511u], gv1 = lut.g64[qw1 & 511u];
                const uint8_t sg0 = r4_ksigns(qw0 >> 9), sg1 = r4_ksigns(qw1 >> 9);
                const int w00 = sign_negate4(static_cast<uint32_t>(gv0), sg0 & 0xFu);
                const int w01 = sign_negate4(static_cast<uint32_t>(gv0 >> 32), sg0 >> 4);
                const int w10 = sign_negate4(static_cast<uint32_t>(gv1), sg1 & 0xFu);
                const int w11 = sign_negate4(static_cast<uint32_t>(gv1 >> 32), sg1 >> 4);
                const int xoff = x_off + ib * 32 + l * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m >= cnt) break;
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][xoff]);
                    s0[m] = __dp4a(w00, xq.x, s0[m]); s0[m] = __dp4a(w01, xq.y, s0[m]);
                    s1[m] = __dp4a(w10, xq.x, s1[m]); s1[m] = __dp4a(w11, xq.y, s1[m]);
                }
            }
            const float ws0 = half ? w0h : w0l, ws1 = half ? w1h : w1l;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= cnt) break;
                const float xs = s_xsc[m][sc_idx];
                acc0[m] = __fmaf_rn(__fmul_rn(ws0, xs), static_cast<float>(s0[m]), acc0[m]);
                acc1[m] = __fmaf_rn(__fmul_rn(ws1, xs), static_cast<float>(s1[m]), acc1[m]);
            }
        }
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d0 = iq_fp16(rd16_a2(sb0)), d1 = iq_fp16(rd16_a2(sb1));
        const uint8_t scb0 = __ldg(sb0 + 74 + ib), scb1 = __ldg(sb1 + 74 + ib);
        const float w0l = d0 * (0.5f + static_cast<float>(scb0 & 0x0Fu)) * 0.25f;
        const float w0h = d0 * (0.5f + static_cast<float>(scb0 >> 4)) * 0.25f;
        const float w1l = d1 * (0.5f + static_cast<float>(scb1 & 0x0Fu)) * 0.25f;
        const float w1h = d1 * (0.5f + static_cast<float>(scb1 >> 4)) * 0.25f;
        const uint8_t hb0 = __ldg(sb0 + 66 + ib), hb1 = __ldg(sb1 + 66 + ib);
        const uint32_t g0 = rd32_a2(sb0 + 2 + ib * 4), g1 = rd32_a2(sb1 + 2 + ib * 4);
        const uint32_t sg0 = rd32_a2(sb0 + 34 + ib * 4), sg1 = rd32_a2(sb1 + 34 + ib * 4);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int s0[MT], s1[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) { s0[m] = 0; s1[m] = 0; }
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int l = half * 2 + k;
                const uint32_t i0 = ((g0 >> (8 * l)) & 0xFFu) | (((static_cast<uint32_t>(hb0) >> (2 * l)) & 3u) << 8);
                const uint32_t i1 = ((g1 >> (8 * l)) & 0xFFu) | (((static_cast<uint32_t>(hb1) >> (2 * l)) & 3u) << 8);
                const uint64_t gv0 = lut.g64[i0], gv1 = lut.g64[i1];
                const uint8_t sn0 = (sg0 >> (8 * l)) & 0xFFu, sn1 = (sg1 >> (8 * l)) & 0xFFu;
                const int w00 = sign_negate4(static_cast<uint32_t>(gv0), sn0 & 0xFu);
                const int w01 = sign_negate4(static_cast<uint32_t>(gv0 >> 32), sn0 >> 4);
                const int w10 = sign_negate4(static_cast<uint32_t>(gv1), sn1 & 0xFu);
                const int w11 = sign_negate4(static_cast<uint32_t>(gv1 >> 32), sn1 >> 4);
                const int xoff = x_off + ib * 32 + l * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m >= cnt) break;
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][xoff]);
                    s0[m] = __dp4a(w00, xq.x, s0[m]); s0[m] = __dp4a(w01, xq.y, s0[m]);
                    s1[m] = __dp4a(w10, xq.x, s1[m]); s1[m] = __dp4a(w11, xq.y, s1[m]);
                }
            }
            const float ws0 = half ? w0h : w0l, ws1 = half ? w1h : w1l;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= cnt) break;
                const float xs = s_xsc[m][sc_idx];
                acc0[m] = __fmaf_rn(__fmul_rn(ws0, xs), static_cast<float>(s0[m]), acc0[m]);
                acc1[m] = __fmaf_rn(__fmul_rn(ws1, xs), static_cast<float>(s1[m]), acc1[m]);
            }
        }
    } else if constexpr (CODE == DC_IQ1_S) {
        const float d0 = iq_fp16(rd16_a2(sb0)), d1 = iq_fp16(rd16_a2(sb1));
        const uint16_t hw0 = rd16_a2(sb0 + 34 + ib * 2), hw1 = rd16_a2(sb1 + 34 + ib * 2);
        const float wsc0 = __fmul_rn(d0, static_cast<float>(2u * ((hw0 >> 12) & 7u) + 1u) * 0.125f);
        const float wsc1 = __fmul_rn(d1, static_cast<float>(2u * ((hw1 >> 12) & 7u) + 1u) * 0.125f);
        const uint32_t tbl0 = (hw0 & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
        const uint32_t tbl1 = (hw1 & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
        const uint32_t q0 = rd32_a2(sb0 + 2 + ib * 4), q1 = rd32_a2(sb1 + 2 + ib * 4);
        int s0[MT], s1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { s0[m] = 0; s1[m] = 0; }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = lut.g32[((q0 >> (8 * l)) & 0xFFu) | (((static_cast<uint32_t>(hw0) >> (3 * l)) & 7u) << 8)];
            const uint32_t g1 = lut.g32[((q1 >> (8 * l)) & 0xFFu) | (((static_cast<uint32_t>(hw1) >> (3 * l)) & 7u) << 8)];
            const int w00 = static_cast<int>(__builtin_amdgcn_perm(tbl0, tbl0, g0 & 0x03030303u));
            const int w01 = static_cast<int>(__builtin_amdgcn_perm(tbl0, tbl0, (g0 >> 4) & 0x03030303u));
            const int w10 = static_cast<int>(__builtin_amdgcn_perm(tbl1, tbl1, g1 & 0x03030303u));
            const int w11 = static_cast<int>(__builtin_amdgcn_perm(tbl1, tbl1, (g1 >> 4) & 0x03030303u));
            const int xoff = x_off + ib * 32 + l * 8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][xoff]);
                s0[m] = __dp4a(w00, xq.x, s0[m]); s0[m] = __dp4a(w01, xq.y, s0[m]);
                s1[m] = __dp4a(w10, xq.x, s1[m]); s1[m] = __dp4a(w11, xq.y, s1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= cnt) break;
            const float xs = s_xsc[m][sc_idx];
            acc0[m] = __fmaf_rn(__fmul_rn(wsc0, xs), static_cast<float>(s0[m]), acc0[m]);
            acc1[m] = __fmaf_rn(__fmul_rn(wsc1, xs), static_cast<float>(s1[m]), acc1[m]);
        }
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t a0 = rd16_a2(sb0 + 48), a1 = rd16_a2(sb0 + 50), a2 = rd16_a2(sb0 + 52), a3 = rd16_a2(sb0 + 54);
        const uint16_t b0 = rd16_a2(sb1 + 48), b1 = rd16_a2(sb1 + 50), b2 = rd16_a2(sb1 + 52), b3 = rd16_a2(sb1 + 54);
        const float d0 = iq_fp16(static_cast<uint16_t>((a0 >> 12) | ((a1 >> 8) & 0x00F0u) | ((a2 >> 4) & 0x0F00u) | (a3 & 0xF000u)));
        const float d1 = iq_fp16(static_cast<uint16_t>((b0 >> 12) | ((b1 >> 8) & 0x00F0u) | ((b2 >> 4) & 0x0F00u) | (b3 & 0xF000u)));
        const uint16_t sw0 = (ib < 2) ? a0 : ((ib < 4) ? a1 : ((ib < 6) ? a2 : a3));
        const uint16_t sw1 = (ib < 2) ? b0 : ((ib < 4) ? b1 : ((ib < 6) ? b2 : b3));
        const int sh0 = 6 * (ib & 1);
        const float w0l = __fmul_rn(d0, static_cast<float>(2u * ((sw0 >> sh0) & 7u) + 1u) * 0.125f);
        const float w0h = __fmul_rn(d0, static_cast<float>(2u * ((sw0 >> (sh0 + 3)) & 7u) + 1u) * 0.125f);
        const float w1l = __fmul_rn(d1, static_cast<float>(2u * ((sw1 >> sh0) & 7u) + 1u) * 0.125f);
        const float w1h = __fmul_rn(d1, static_cast<float>(2u * ((sw1 >> (sh0 + 3)) & 7u) + 1u) * 0.125f);
        const uint32_t q0 = rd32_a2(sb0 + ib * 4), q1 = rd32_a2(sb1 + ib * 4);
        const uint16_t hb20 = rd16_a2(sb0 + 32 + ib * 2), hb21 = rd16_a2(sb1 + 32 + ib * 2);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int s0[MT], s1[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) { s0[m] = 0; s1[m] = 0; }
            const uint8_t hb0 = half ? (hb20 >> 8) : (hb20 & 0xFFu);
            const uint8_t hb1 = half ? (hb21 >> 8) : (hb21 & 0xFFu);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int l = half * 2 + k;
                const uint32_t i0 = ((q0 >> (8 * l)) & 0xFFu) | (k ? ((static_cast<uint32_t>(hb0) << 4) & 0x700u) : ((static_cast<uint32_t>(hb0) << 8) & 0x700u));
                const uint32_t i1 = ((q1 >> (8 * l)) & 0xFFu) | (k ? ((static_cast<uint32_t>(hb1) << 4) & 0x700u) : ((static_cast<uint32_t>(hb1) << 8) & 0x700u));
                const uint32_t tbl0 = (hb0 & (k ? 0x80u : 0x08u)) ? 0x0007FFF7u : 0x000901F9u;
                const uint32_t tbl1 = (hb1 & (k ? 0x80u : 0x08u)) ? 0x0007FFF7u : 0x000901F9u;
                const uint32_t g0 = lut.g32[i0], g1 = lut.g32[i1];
                const int w00 = static_cast<int>(__builtin_amdgcn_perm(tbl0, tbl0, g0 & 0x03030303u));
                const int w01 = static_cast<int>(__builtin_amdgcn_perm(tbl0, tbl0, (g0 >> 4) & 0x03030303u));
                const int w10 = static_cast<int>(__builtin_amdgcn_perm(tbl1, tbl1, g1 & 0x03030303u));
                const int w11 = static_cast<int>(__builtin_amdgcn_perm(tbl1, tbl1, (g1 >> 4) & 0x03030303u));
                const int xoff = x_off + ib * 32 + l * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m >= cnt) break;
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][xoff]);
                    s0[m] = __dp4a(w00, xq.x, s0[m]); s0[m] = __dp4a(w01, xq.y, s0[m]);
                    s1[m] = __dp4a(w10, xq.x, s1[m]); s1[m] = __dp4a(w11, xq.y, s1[m]);
                }
            }
            const float ws0 = half ? w0h : w0l, ws1 = half ? w1h : w1l;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= cnt) break;
                const float xs = s_xsc[m][sc_idx];
                acc0[m] = __fmaf_rn(__fmul_rn(ws0, xs), static_cast<float>(s0[m]), acc0[m]);
                acc1[m] = __fmaf_rn(__fmul_rn(ws1, xs), static_cast<float>(s1[m]), acc1[m]);
            }
        }
    }
}

template <int CODE, int MAX_CNT>
__global__ void __launch_bounds__(256) k_expert_iq_w1_sub8_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, const int8_t* __restrict__ zq, const float* __restrict__ zsc,
    int K10, float clamp_scale, float inv_clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = sb_bytes_const(CODE);
    const int it = static_cast<int>(blockIdx.y);
    int cnt;
    int p_single = 0;
    ExpDesc d;
    if constexpr (MAX_CNT == 1) {
        p_single = it_p ? it_p[it] : it;
        d = tab[it_exp[p_single]];
        cnt = 1;
    } else {
        if (it >= *n_it) return;
        d = tab[it_exp[it]];
        cnt = it_cnt[it];
        p_single = it_p[it * MAX_CNT];
    }
    if (d.base == nullptr) return;

    alignas(16) __shared__ int8_t s_xq[MAX_CNT][COLS];
    __shared__ float s_xsc[MAX_CNT][24];
    __shared__ Sub8IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane >> 3, ib = lane & 7, chunk = static_cast<int>(blockIdx.x);
    s_lut.load(tid);

    auto run_epilogue = [&](int p, float h_val) {
        // Use host-precomputed inv_clamp_scale so -freciprocal-math rounds identically for MAX_CNT=1 and MAX_CNT=4.
        const float c = clamp_scale * tanhf(__fmul_rn(h_val, inv_clamp_scale));
        const float r = c > 0.f ? c : 0.f;
        const float v = __fmul_rn(r, r);
        float m = fabsf(v);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x161, 0xf, 0xf, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x162, 0xf, 0xf, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x164, 0xf, 0xf, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x168, 0xf, 0xf, false)));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(m), 0x76543210, 0xfedcba98, false, false)));
#else
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
#endif
        const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        hbuf_aq_ptr(hbuf, p)[chunk * 256 + warp * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) hbuf_as_ptr(hbuf, p)[chunk * 8 + warp] = sc;
    };

    if (MAX_CNT == 1 || cnt == 1) {
        const int tok = p_single / K10;
        if constexpr (MAX_CNT == 1) {
            if (warp < 3) {
                const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
                int2 q2;
                float sc;
                quant8_sub32(v, q2, sc);
                *reinterpret_cast<int2*>(&s_xq[0][warp * 256 + lane * 8]) = q2;
                if ((lane & 3) == 0) s_xsc[0][warp * 8 + (lane >> 2)] = sc;
            }
        } else {
            if (tid < 48) {
                *reinterpret_cast<uint4*>(&s_xq[0][tid * 16]) =
                    *reinterpret_cast<const uint4*>(zq + static_cast<size_t>(tok) * COLS + tid * 16);
            }
            if (tid < 24) s_xsc[0][tid] = zsc[static_cast<size_t>(tok) * 24u + tid];
        }
        __syncthreads();
        const int8_t (&xq1)[1][COLS] = *reinterpret_cast<const int8_t (*)[1][COLS]>(&s_xq[0][0]);
        const float (&xsc1)[1][24] = *reinterpret_cast<const float (*)[1][24]>(&s_xsc[0][0]);
        float my_h = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 256 + warp * 32 + r_in_w * 8 + g * 2;
            const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
            const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
            float a0[1] = {0.0f}, a1[1] = {0.0f};
            #pragma unroll 1
            for (int sbi = 0; sbi < 3; ++sbi) {
                sub8_rw2_acc_sb<CODE, 1, COLS, 24>(row0 + sbi * SBB, row1 + sbi * SBB, ib, s_lut, xq1, xsc1, sbi * 256, sbi * 8 + ib, 1, a0, a1);
            }
            const float v0 = wsum8(a0[0]), v1 = wsum8(a1[0]);
            if (ib == g * 2 + 0) my_h = v0;
            if (ib == g * 2 + 1) my_h = v1;
        }
        run_epilogue(p_single, my_h);
        return;
    }

    if constexpr (MAX_CNT > 1) {
        int ps[MAX_CNT], toks[MAX_CNT];
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) {
            ps[q] = (q < cnt) ? it_p[it * MAX_CNT + q] : 0;
            toks[q] = ps[q] / K10;
        }
        for (int idx = tid; idx < cnt * 48; idx += 256) {
            const int q = idx / 48, c16 = idx - q * 48;
            *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(zq + static_cast<size_t>(toks[q]) * COLS + c16 * 16);
        }
        for (int idx = tid; idx < cnt * 24; idx += 256) {
            const int q = idx / 24, c = idx - q * 24;
            s_xsc[q][c] = zsc[static_cast<size_t>(toks[q]) * 24u + c];
        }
        __syncthreads();
        float my_h[MAX_CNT];
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) my_h[q] = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 256 + warp * 32 + r_in_w * 8 + g * 2;
            const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
            const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
            float a0[MAX_CNT], a1[MAX_CNT];
            #pragma unroll
            for (int q = 0; q < MAX_CNT; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
            #pragma unroll 1
            for (int sbi = 0; sbi < 3; ++sbi) {
                sub8_rw2_acc_sb<CODE, MAX_CNT, COLS, 24>(row0 + sbi * SBB, row1 + sbi * SBB, ib, s_lut, s_xq, s_xsc, sbi * 256, sbi * 8 + ib, cnt, a0, a1);
            }
            #pragma unroll
            for (int q = 0; q < MAX_CNT; ++q) {
                if (q >= cnt) break;
                const float v0 = wsum8(a0[q]), v1 = wsum8(a1[q]);
                if (ib == g * 2 + 0) my_h[q] = v0;
                if (ib == g * 2 + 1) my_h[q] = v1;
            }
        }
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) {
            if (q >= cnt) break;
            run_epilogue(ps[q], my_h[q]);
        }
    }
}

template <int CODE, int MAX_CNT>
__global__ void __launch_bounds__(256) k_expert_iq_w2_sub8_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    constexpr int KT = (MAX_CNT == 1) ? 4096 : 1024;
    constexpr int KSB = KT >> 8, KSC = KT >> 5, K16 = KT >> 4;
    constexpr int SBB = sb_bytes_const(CODE);

    const int it = static_cast<int>(blockIdx.y);
    int cnt, p_single = 0;
    ExpDesc d;
    if constexpr (MAX_CNT == 1) {
        p_single = it_p ? it_p[it] : it;
        d = tab[it_exp[p_single]];
        cnt = 1;
    } else {
        if (it >= *n_it) return;
        d = tab[it_exp[it]];
        cnt = it_cnt[it];
        p_single = it_p[it * MAX_CNT];
    }
    if (d.base == nullptr) return;

    alignas(16) __shared__ int8_t s_xq[MAX_CNT][KT];
    __shared__ float s_xsc[MAX_CNT][KSC];
    __shared__ Sub8IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane >> 3, ib = lane & 7;
    s_lut.load(tid);
    const int r0 = static_cast<int>(blockIdx.x) * 64 + warp * 8 + r_in_w * 2;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    if (MAX_CNT == 1 || cnt == 1) {
        int8_t* s_xq1_raw = &s_xq[0][0];
        float* s_xsc1_raw = &s_xsc[0][0];
        *reinterpret_cast<uint4*>(&s_xq1_raw[tid * 16]) = *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, p_single) + tid * 16);
        if (tid < 128) s_xsc1_raw[tid] = hbuf_as_cptr(hbuf, p_single)[tid];
        __syncthreads();
        const int8_t (&xq1)[1][4096] = *reinterpret_cast<const int8_t (*)[1][4096]>(s_xq1_raw);
        const float (&xsc1)[1][128] = *reinterpret_cast<const float (*)[1][128]>(s_xsc1_raw);
        float a0[1] = {0.0f}, a1[1] = {0.0f};
        #pragma unroll 1
        for (int sbi = 0; sbi < 16; ++sbi) {
            sub8_rw2_acc_sb<CODE, 1, 4096, 128>(row0 + sbi * SBB, row1 + sbi * SBB, ib, s_lut, xq1, xsc1, sbi * 256, sbi * 8 + ib, 1, a0, a1);
        }
        const float v0 = wsum8(a0[0]), v1 = wsum8(a1[0]);
        if (ib == 0) {
            y[static_cast<size_t>(p_single) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(p_single) * ROWS + r0 + 1] = v1;
        }
        return;
    }

    if constexpr (MAX_CNT > 1) {
        int ps[MAX_CNT];
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) ps[q] = (q < cnt) ? it_p[it * MAX_CNT + q] : 0;
        float a0[MAX_CNT], a1[MAX_CNT];
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }
        #pragma unroll 1
        for (int stg = 0; stg < COLS / KT; ++stg) {
            const int k0 = stg * KT, sb0 = stg * KSB;
            if (tid < cnt * K16) {
                const int q = tid >> 6, c16 = tid & (K16 - 1);
                *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) =
                    *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, ps[q]) + k0 + c16 * 16);
            }
            if (tid < cnt * KSC) {
                const int q = tid >> 5, s32 = tid & (KSC - 1);
                s_xsc[q][s32] = hbuf_as_cptr(hbuf, ps[q])[stg * KSC + s32];
            }
            __syncthreads();
            #pragma unroll 1
            for (int u = 0; u < KSB; ++u) {
                const int sbi = sb0 + u;
                sub8_rw2_acc_sb<CODE, MAX_CNT, KT, KSC>(row0 + sbi * SBB, row1 + sbi * SBB, ib, s_lut, s_xq, s_xsc, u * 256, u * 8 + ib, cnt, a0, a1);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int q = 0; q < MAX_CNT; ++q) {
            if (q >= cnt) break;
            const float v0 = wsum8(a0[q]), v1 = wsum8(a1[q]);
            if (ib == 0) {
                y[static_cast<size_t>(ps[q]) * ROWS + r0 + 0] = v0;
                y[static_cast<size_t>(ps[q]) * ROWS + r0 + 1] = v1;
            }
        }
    }
}

// ============================================================================
// 5. Grouped Prefill (T >= 32): Wave32 INT8 WMMA (gfx11/gfx12) & sdot4 (gfx103x)
// ============================================================================
template <int CODE>
constexpr bool is_sub16_code() {
    return CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S ||
           CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16;
}

#if defined(NCX_HAVE_WMMA)
template <int CODE>
__device__ __forceinline__ ncx_ifrag load_iq_ifrag(const uint8_t* sb, int sub16, int hh, float& wsc) {
    float wmin = 0.0f;
#if defined(__GFX12__)
    int w0 = 0, w1 = 0;
    dec8_i8<CODE>(sb, sub16 * 2 + hh, w0, w1, wsc, wmin);
    return ncx_i2{w0, w1};
#else
    (void)hh;
    int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    float wsc2 = 0.0f;
    dec8_i8<CODE>(sb, sub16 * 2 + 0, w0, w1, wsc, wmin);
    dec8_i8<CODE>(sb, sub16 * 2 + 1, w2, w3, wsc2, wmin);
    return ncx_i4{w0, w1, w2, w3};
#endif
}
#endif

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w1_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;

    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u, wl = 0u;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                sm86q::quant128<false>(v, sc, wh, wl);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + ncx_swz_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = d.base + static_cast<size_t>(row) * static_cast<size_t>(3 * SBB);
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
        if constexpr (is_sub16_code<CODE>()) {
            #pragma unroll 1
            for (int sub16 = 0; sub16 < 16; ++sub16) {
                const int k_off = sbi * 256 + sub16 * 16;
                float wsc = 0.0f;
                const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(1);
#endif
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(0);
#endif
                const int ch = k_off >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        } else {
            #pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                float wsc = 0.0f;
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int k_off = sbi * 256 + sub16 * 16;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                }
                const int ch = (sbi * 256 + ib * 32) >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) h[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w2_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = base + static_cast<size_t>(row) * static_cast<size_t>(16 * SBB);

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5, c16 = idx & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
#if defined(__GFX12__)
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
#else
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
#endif
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2, c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 2; ++sl) {
            const int sbi = kt * 2 + sl;
            const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
            if constexpr (is_sub16_code<CODE>()) {
                #pragma unroll 1
                for (int sub16 = 0; sub16 < 16; ++sub16) {
                    const int lk_off = sl * 256 + sub16 * 16;
                    float wsc = 0.0f;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                    const int c4 = lk_off >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            } else {
                #pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                    float wsc = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int sub16 = ib * 2 + t;
                        const int lk_off = sl * 256 + sub16 * 16;
                        const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(1);
#endif
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(0);
#endif
                    }
                    const int c4 = (sl * 256 + ib * 32) >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

// RDNA2 (gfx1030/1031/1032) Zero-Spill Wave32 sdot4 16-Token Fused 128-Row Grouped Prefill for IQ* / R4
template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int COLS = 768, GM = 16, RW = 2;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][24];
    alignas(16) __shared__ float hs[GM][128];
    __shared__ int s_ord[GM];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (tid < cnt) s_ord[tid] = order[s0 + tid];
    __syncthreads();

    for (int q = warp; q < cnt; q += 8) {
        const int tok = s_ord[q] / K10;
        const int8_t* zp = zq + static_cast<size_t>(tok) * 768u;
        const float* sp = zsc + static_cast<size_t>(tok) * 24u;
        *reinterpret_cast<uint4*>(&xs[q][lane * 16]) = *reinterpret_cast<const uint4*>(zp + lane * 16);
        if (lane < 16) {
            *reinterpret_cast<uint4*>(&xs[q][(32 + lane) * 16]) = *reinterpret_cast<const uint4*>(zp + (32 + lane) * 16);
        }
        if (lane < 24) xsc[q][lane] = sp[lane];
    }
    __syncthreads();

    const int chunk = static_cast<int>(blockIdx.x);
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * RW;
        float acc[RW][GM];
        #pragma unroll
        for (int j = 0; j < RW; ++j)
            #pragma unroll
            for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0[RW], w1[RW];
            float ws[RW], wm[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = d.base + (static_cast<size_t>(r0 + j) * 3u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
            }
            const int sc_idx = sbi * 8 + (lane >> 2);
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][sc_idx];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
            }
        }

        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const float v = wsum32(acc[j][q]);
                if (lane == 0) hs[q][warp * 16 + g * RW + j] = v;
            }
        }
    }
    __syncthreads();

    for (int q = warp; q < cnt; q += 8) {
        const int p = s_ord[q];
        const float4 hv = *reinterpret_cast<const float4*>(&hs[q][lane * 4]);
        float v[4] = {
            act_relu2(hv.x, clamp_scale),
            act_relu2(hv.y, clamp_scale),
            act_relu2(hv.z, clamp_scale),
            act_relu2(hv.w, clamp_scale)
        };
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * 4096u + static_cast<size_t>(chunk) * 128u + lane * 4) = wh;
        if (lane == 0) asc[static_cast<size_t>(p) * 32u + static_cast<size_t>(chunk)] = sc;
    }
#endif
}

template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 1024, GM = 16, RW = 2;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][8];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        for (int idx = tid; idx < cnt * 64; idx += 256) {
            const int q = idx >> 6, c16 = idx & 63;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 8) {
            const int q = tid >> 3, c8 = tid & 7;
            xsc[q][c8] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 8 + c8];
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            int w0[RW], w1[RW];
            float ws[RW], wm[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
            }
            const int c8 = sl * 2 + (lane >> 4);
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                const float xl = xsc[q][c8];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll
        for (int q = 0; q < GM; ++q) {
            if (q >= cnt) break;
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

#include "ncx_hip_colw2.cuh"

// ============================================================================
// 6. Host Dispatchers (per-layer compile-time code dispatch -> 0 runtime switch in kernels!)
// ============================================================================
static thread_local int g_iq_layer_c1 = 0;
static thread_local int g_iq_layer_c2 = 0;
static thread_local const uint8_t* const* g_iq_layer_colw2 = nullptr;
static thread_local int g_iq_layer_colw2_dev = -1;

inline void set_layer_codes(int c1, int c2, const uint8_t* const* colw2_ptrs = nullptr) {
    g_iq_layer_c1 = c1;
    g_iq_layer_c2 = c2;
    g_iq_layer_colw2 = colw2_ptrs;
    if (colw2_ptrs != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        g_iq_layer_colw2_dev = dev;
    } else {
        g_iq_layer_colw2_dev = -1;
    }
}

template <int CODE>
inline void launch_w1_one_preq(const ExpDesc* tab, const int* ids, const int* pl, int np, const int8_t* zq, const float* zsc, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_hip_preq<CODE><<<dim3(4096 / 256, np), 256, 0, st>>>(tab, ids, pl, zq, zsc, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w1_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(tab, ids, pl, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const float* hbuf, float* y, cudaStream_t st) {
    k_expert_iq_w2_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(tab, ids, pl, hbuf, y);
}

template <int CODE>
inline void launch_w1_dedup_one(const ExpDesc* tab, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    k_expert_iq_w1_dedup_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_dedup_one(const ExpDesc* tab, int np, const float* hbuf, float* y, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    k_expert_iq_w2_dedup_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, hbuf, y);
}

template <int CODE>
inline void launch_w1_sub8_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const __nv_bfloat16* zb, int K10, float cs, float* hbuf, cudaStream_t st) {
    const float inv_cs = (cs != 0.0f) ? (1.0f / cs) : 0.0f;
    k_expert_iq_w1_sub8_hip<CODE, 1><<<dim3(4096 / 256, np), 256, 0, st>>>(tab, ids, nullptr, pl, nullptr, zb, nullptr, nullptr, K10, cs, inv_cs, hbuf);
}

template <int CODE>
inline void launch_w2_sub8_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const float* hbuf, float* y, cudaStream_t st) {
    k_expert_iq_w2_sub8_hip<CODE, 1><<<dim3(768 / 64, np), 256, 0, st>>>(tab, ids, nullptr, pl, nullptr, hbuf, y);
}

template <int CODE>
inline void launch_w1_sub8_dedup(const ExpDesc* tab, int np, const int8_t* zq, const float* zsc, int K10, float cs, float* hbuf, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    const float inv_cs = (cs != 0.0f) ? (1.0f / cs) : 0.0f;
    k_expert_iq_w1_sub8_hip<CODE, 4><<<dim3(4096 / 256, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, nullptr, zq, zsc, K10, cs, inv_cs, hbuf);
}

template <int CODE>
inline void launch_w2_sub8_dedup(const ExpDesc* tab, int np, const float* hbuf, float* y, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    k_expert_iq_w2_sub8_hip<CODE, 4><<<dim3(768 / 64, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, hbuf, y);
}

#define NCX_HIPIQ_SWITCH_SUB8(CODE_VAR, FN, ...)          \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_S:     FN<DC_IQ1_S>(__VA_ARGS__);     break; \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        default: return false;                            \
    }

template <int CODE>
inline void launch_w1_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const __nv_bfloat16* z, int K10, float* h, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w1_wmma_hip<CODE, 1><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, z, K10, h);
    if (np > 16) k_expert_iq_w1_wmma_hip<CODE, 2><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, z, K10, h);
}

template <int CODE>
inline void launch_w2_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w2_wmma_hip<CODE, 1><<<dim3(768 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, aq, as, y);
    if (np > 16) k_expert_iq_w2_wmma_hip<CODE, 2><<<dim3(768 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, as, y);
}

// 2-bucket grouper for IQ* WMMA grouped prefill: bucket 0 (1..16 pairs -> NT_M=1), bucket 1 (>16 pairs split into chunks of 32 -> NT_M=2).
__global__ void k_group_pairs_iq_bkt2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
    int stride, int* __restrict__ ng2) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s, rem = c;
            while (rem > 16) {
                const int take = min(32, rem);
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng2[0] = n0;
        ng2[1] = n1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

#define NCX_HIPIQ_SWITCH_ALL(CODE_VAR, FN, ...)           \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_S:     FN<DC_IQ1_S>(__VA_ARGS__);     break; \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q4_K:      FN<DC_Q4_K>(__VA_ARGS__);      break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_32: FN<DC_R4_IQ1_32>(__VA_ARGS__); break; \
        default: return false;                            \
    }

#define NCX_HIPIQ_SWITCH_NOWMMA_Q4K(CODE_VAR, FN, ...)    \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_S:     FN<DC_IQ1_S>(__VA_ARGS__);     break; \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_32: FN<DC_R4_IQ1_32>(__VA_ARGS__); break; \
        default: return false;                            \
    }

template <int CODE>
inline void launch_w1_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const int8_t* zq, const float* zsc, int K10, float clamp_scale,
                             int8_t* aq, float* asc, cudaStream_t st) {
    k_expert_iq_w1_r2_hip<CODE><<<dim3(4096 / 128, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, zq, zsc, K10, clamp_scale, aq, asc);
}

template <int CODE>
inline void launch_w2_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    k_expert_iq_w2_r2_hip<CODE><<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
}

// #11918: RDNA2 (gfx103x) 2D 64x64 double-buffered sdot4 grouped MoE prefill (rebased onto v0.2.47 fused W1+act+quant128).
template <int CODE>
constexpr bool iq_has_half_scale_32() {
    return CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S || CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16;
}

template <int CODE, bool COMPACT = false>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_2d_sdot4_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr bool HALF_SC = iq_has_half_scale_32<CODE>();
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;

    __shared__ int s_ord[64];
    __shared__ int s_tok[64];
    __shared__ int32_t sa[2][8][68];
    __shared__ int32_t sw[2][8][68];
    __shared__ float s_asc[2][64];
    __shared__ float s_wsc[2][HALF_SC ? 2 : 1][64];
    alignas(16) __shared__ float hs[64][128];

    const int tid = threadIdx.x;
    const int tm = tid & 15;   // 4 tokens: tm*4 .. tm*4+3
    const int tn = tid >> 4;   // 4 rows:   tn*4 .. tn*4+3
    const int rm = tid >> 2;   // 0..63
    const int rl = tid & 3;    // 0..3 (8 elements per thread)

    if (tid < cnt) {
        const int p = order[s0 + tid];
        s_ord[tid] = p;
        s_tok[tid] = p / K10;
    }
    __syncthreads();

    const int chunk = static_cast<int>(blockIdx.x);
    const int base_row = chunk * 128;

    #pragma unroll 1
    for (int npass = 0; npass < 2; ++npass) {
        const int r_tile = base_row + npass * 64;
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        auto load_tile = [&](int k32, int2& xq_out, float& asc_out, int& w0_out, int& w1_out, float& ws_out) {
            const int sbi = k32 >> 3;
            const int ib = k32 & 7;
            if (rm < cnt) {
                const int tok = s_tok[rm];
                xq_out = *reinterpret_cast<const int2*>(zq + static_cast<size_t>(tok) * 768u + k32 * 32 + rl * 8);
                if (rl == 0) asc_out = zsc[static_cast<size_t>(tok) * 24u + k32];
            } else {
                xq_out = make_int2(0, 0);
                if (rl == 0) asc_out = 0.0f;
            }
            const uint8_t* sb = d.base + (static_cast<size_t>(r_tile + rm) * 3u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
            float wm;
            dec8_i8<CODE>(sb, ib * 4 + rl, w0_out, w1_out, ws_out, wm);
        };
        auto store_tile = [&](int buf, const int2& xq_in, float asc_in, int w0_in, int w1_in, float ws_in) {
            sa[buf][rl * 2 + 0][rm] = xq_in.x;
            sa[buf][rl * 2 + 1][rm] = xq_in.y;
            if (rl == 0) s_asc[buf][rm] = asc_in;
            sw[buf][rl * 2 + 0][rm] = w0_in;
            sw[buf][rl * 2 + 1][rm] = w1_in;
            if constexpr (HALF_SC) {
                if (rl == 0) s_wsc[buf][0][rm] = ws_in;
                if (rl == 2) s_wsc[buf][1][rm] = ws_in;
            } else {
                if (rl == 0) s_wsc[buf][0][rm] = ws_in;
            }
        };

        int2 nxq; float nasc = 0.0f, nws = 0.0f; int nw0 = 0, nw1 = 0;
        load_tile(0, nxq, nasc, nw0, nw1, nws);
        store_tile(0, nxq, nasc, nw0, nw1, nws);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k32 = 0; k32 < 24; ++k32) {
            const int next_buf = buf ^ 1;
            if (k32 + 1 < 24) load_tile(k32 + 1, nxq, nasc, nw0, nw1, nws);

            float asc_r[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) asc_r[i] = s_asc[buf][tm * 4 + i];

            if constexpr (HALF_SC) {
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    int32_t iacc[4][4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int kk = hh * 4 + k;
                        int a[4], b[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a[i] = sa[buf][kk][tm * 4 + i];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) b[j] = sw[buf][kk][tn * 4 + j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ws = s_wsc[buf][hh][tn * 4 + j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                    }
                }
            } else {
                int32_t iacc[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int a[4], b[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = sa[buf][k][tm * 4 + i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) b[j] = sw[buf][k][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float ws = s_wsc[buf][0][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                }
            }
            if (k32 + 1 < 24) {
                store_tile(next_buf, nxq, nasc, nw0, nw1, nws);
                __syncthreads();
                buf = next_buf;
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = tm * 4 + i;
            if (m < cnt) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hs[m][npass * 64 + tn * 4 + j] = act_relu2(acc[i][j], clamp_scale);
                }
            }
        }
        __syncthreads();
    }

    const int warp = tid >> 5, lane = tid & 31;
    for (int q = warp; q < cnt; q += 8) {
        const int p = COMPACT ? (s0 + q) : s_ord[q];
        const float4 hv = *reinterpret_cast<const float4*>(&hs[q][lane * 4]);
        float v[4] = {hv.x, hv.y, hv.z, hv.w};
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * 4096u + static_cast<size_t>(chunk) * 128u + lane * 4) = wh;
        if (lane == 0) asc[static_cast<size_t>(p) * 32u + static_cast<size_t>(chunk)] = sc;
    }
#endif
}

template <int CODE, bool COMPACT = false>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_2d_sdot4_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768;
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr bool HALF_SC = iq_has_half_scale_32<CODE>();
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;

    __shared__ int s_p[64];
    __shared__ int32_t sa[2][8][68];
    __shared__ int32_t sw[2][8][68];
    __shared__ float s_asc[2][64];
    __shared__ float s_wsc[2][HALF_SC ? 2 : 1][64];

    const int tid = threadIdx.x;
    const int tm = tid & 15;
    const int tn = tid >> 4;
    const int rm = tid >> 2;
    const int rl = tid & 3;
    const int r_tile = static_cast<int>(blockIdx.x) * 64;

    if (tid < cnt) s_p[tid] = COMPACT ? (s0 + tid) : order[s0 + tid];
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    auto load_tile = [&](int k32, int2& xq_out, float& asc_out, int& w0_out, int& w1_out, float& ws_out) {
        const int sbi = k32 >> 3;
        const int ib = k32 & 7;
        if (rm < cnt) {
            const int p_src = s_p[rm];
            xq_out = *reinterpret_cast<const int2*>(aq + static_cast<size_t>(p_src) * 4096u + k32 * 32 + rl * 8);
            if (rl == 0) asc_out = asc[static_cast<size_t>(p_src) * 32u + (k32 >> 2)];
        } else {
            xq_out = make_int2(0, 0);
            if (rl == 0) asc_out = 0.0f;
        }
        const uint8_t* sb = base + (static_cast<size_t>(r_tile + rm) * 16u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
        float wm;
        dec8_i8<CODE>(sb, ib * 4 + rl, w0_out, w1_out, ws_out, wm);
    };
    auto store_tile = [&](int buf, const int2& xq_in, float asc_in, int w0_in, int w1_in, float ws_in) {
        sa[buf][rl * 2 + 0][rm] = xq_in.x;
        sa[buf][rl * 2 + 1][rm] = xq_in.y;
        if (rl == 0) s_asc[buf][rm] = asc_in;
        sw[buf][rl * 2 + 0][rm] = w0_in;
        sw[buf][rl * 2 + 1][rm] = w1_in;
        if constexpr (HALF_SC) {
            if (rl == 0) s_wsc[buf][0][rm] = ws_in;
            if (rl == 2) s_wsc[buf][1][rm] = ws_in;
        } else {
            if (rl == 0) s_wsc[buf][0][rm] = ws_in;
        }
    };

    int2 nxq; float nasc = 0.0f, nws = 0.0f; int nw0 = 0, nw1 = 0;
    load_tile(0, nxq, nasc, nw0, nw1, nws);
    store_tile(0, nxq, nasc, nw0, nw1, nws);
    __syncthreads();

    int buf = 0;
    #pragma unroll 1
    for (int k32 = 0; k32 < 128; ++k32) {
        const int next_buf = buf ^ 1;
        if (k32 + 1 < 128) load_tile(k32 + 1, nxq, nasc, nw0, nw1, nws);

        float asc_r[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) asc_r[i] = s_asc[buf][tm * 4 + i];

        if constexpr (HALF_SC) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int32_t iacc[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int kk = hh * 4 + k;
                    int a[4], b[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = sa[buf][kk][tm * 4 + i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) b[j] = sw[buf][kk][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float ws = s_wsc[buf][hh][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                }
            }
        } else {
            int32_t iacc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int a[4], b[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = sa[buf][k][tm * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = sw[buf][k][tn * 4 + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ws = s_wsc[buf][0][tn * 4 + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
            }
        }
        if (k32 + 1 < 128) {
            store_tile(next_buf, nxq, nasc, nw0, nw1, nws);
            __syncthreads();
            buf = next_buf;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = tm * 4 + i;
        if (m < cnt) {
            const int p_dst = s_p[m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[static_cast<size_t>(p_dst) * ROWS + r_tile + tn * 4 + j] = acc[i][j];
            }
        }
    }
#endif
}

template <bool COMPACT>
__global__ void k_group_pairs_r2_bkt2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order, int* __restrict__ p2c,
    int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c, int stride, int* __restrict__ ng2) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    if constexpr (COMPACT) {
        for (int i = tid; i < np; i += blockDim.x) p2c[i] = -1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s, rem = c;
            while (rem > 8) {
                const int take = min(64, rem);
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng2[0] = n0;
        ng2[1] = n1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) {
            const int dst = start[e] + atomicAdd(&fill[e], 1);
            order[dst] = p;
            if constexpr (COMPACT) p2c[p] = dst;
        }
    }
}

template <int CODE>
inline void launch_w1_r2_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                             int stride, const int* ng, int np, const int8_t* zq, const float* zsc, int K10, float clamp_scale,
                             int8_t* aq, float* asc, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 9 + 1;
    k_expert_iq_w1_r2_hip<CODE><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, zq, zsc, K10, clamp_scale, aq, asc);
    if (np > 8) k_expert_iq_w1_2d_sdot4_r2<CODE, false><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, zq, zsc, K10, clamp_scale, aq, asc);
}

template <int CODE>
inline void launch_w2_r2_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                             int stride, const int* ng, int np, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 9 + 1;
    k_expert_iq_w2_r2_hip<CODE><<<dim3(768 / 16, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, aq, as, y);
    if (np > 8) k_expert_iq_w2_2d_sdot4_r2<CODE, false><<<dim3(768 / 64, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, as, y);
}

#include "ncx_hip_iq_wmma_gfx12.cuh"

struct IqGrpBuf {
    int* order = nullptr;
    int* wl = nullptr;
    int* ng = nullptr;
    int cap1 = 0;
    int cap2 = 0;
};
static IqGrpBuf g_iq_grps[16];
inline IqGrpBuf& cur_iq_grp() {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    return g_iq_grps[dev & 15];
}

inline bool try_launch_expert_pairs_iq_hip(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, cudaStream_t st, int mode, int cur_T) {
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (!hip_iq_on || g_iq_layer_c1 == 0 || g_iq_layer_c2 == 0) return false;
    const int c1 = g_iq_layer_c1;
    const int c2 = g_iq_layer_c2;

    // Path A: Grouped Prefill (cur_T >= 32, full W1+W2 pass, sc.aq & sc.as available)
    static const int grp_env = std::getenv("NCX_HIP_IQ_GRP") ? std::atoi(std::getenv("NCX_HIP_IQ_GRP")) : 1;
    if (grp_env != 0 && cur_T >= 32 && mode == 0 && sc.h != nullptr && sc.aq != nullptr && sc.as != nullptr &&
        c1 != DC_Q4_K && c2 != DC_Q4_K) {
        const int gen = hip_grouped_arch_gen();
        if (gen == 11 || gen == 12) {
            auto& gs = cur_iq_grp();
            const int need2 = 512 + (np + 15) / 16;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                const int stride = gs.cap2;
                int* b_e = gs.wl;
                int* b_s = gs.wl + 3 * stride;
                int* b_c = gs.wl + 6 * stride;
                static const int iq_gfx12 = std::getenv("NCX_IQ_GFX12") ? std::atoi(std::getenv("NCX_IQ_GFX12")) : 1;
                if (iq_gfx12 != 0 && gen == 12 && is_iq_fast_gfx12_code(c1) && is_iq_fast_gfx12_code(c2)) {
                    launch_iq_fast_w1_w2_gfx12(c1, c2, tab, d_ids, d_pairs, np, K10, clamp_scale, sc,
                                               gs.order, b_e, b_s, b_c, stride, gs.ng, cur_T, st);
                } else {
                    k_group_pairs_iq_bkt2_hip<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, b_e, b_s, b_c, stride, gs.ng);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c1, launch_w1_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.z, K10, sc.h, st);
                    if (g_probe) g_probe("x_w1");
                    k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c2, launch_w2_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                }
                return true;
            }
        } else if (gen == 10) {
            auto& gs = cur_iq_grp();
            const int need2 = 512 + (np + 7) / 8;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                int8_t* zq = reinterpret_cast<int8_t*>(sc.h);
                float* zsc = sc.h + (((static_cast<size_t>(cur_T) * 768u) + 15u) >> 2);
                k_quant_zb_hip<<<cur_T, 96, 0, st>>>(sc.z, cur_T, zq, zsc);
                static const bool use_2d = !std::getenv("NCX_HIP_IQ_2D") || std::atoi(std::getenv("NCX_HIP_IQ_2D")) != 0;
                if (use_2d) {
                    const int stride = gs.cap2;
                    int* b_e = gs.wl;
                    int* b_s = gs.wl + 3 * stride;
                    int* b_c = gs.wl + 6 * stride;
                    k_group_pairs_r2_bkt2<false><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, nullptr, b_e, b_s, b_c, stride, gs.ng);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c1, launch_w1_r2_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, zq, zsc, K10, clamp_scale, sc.aq, sc.as, st);
                    if (g_probe) g_probe("x_w1");
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c2, launch_w2_r2_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                } else {
                    int* wl_e = gs.wl;
                    int* wl_s = gs.wl + gs.cap2;
                    int* wl_c = gs.wl + 2 * gs.cap2;
                    const int need2_16 = 512 + (np + 15) / 16;
                    k_group_pairs_t<16><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
                    NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2_16, zq, zsc, K10, clamp_scale, sc.aq, sc.as, st);
                    if (g_probe) g_probe("x_w1");
                    NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2_16, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                }
                return true;
            }
        }
    }

    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    const bool colw2_on_dev = (g_iq_layer_colw2 != nullptr && cur_dev == g_iq_layer_colw2_dev && colw2::is_supported_code(c2));

    // Path B: Deduplicated T = 2..8 Verify (1..4 pairs sharing an expert decode weights ONCE)
    // Default ON on RDNA2 (gen == 10), OFF on RDNA3/3.5/4 (override via NCX_HIP_IQ_DEDUP=0|1).
    static const int dedup_env = std::getenv("NCX_HIP_IQ_DEDUP") ? std::atoi(std::getenv("NCX_HIP_IQ_DEDUP")) : -1;
    const bool dedup_on = (dedup_env >= 0) ? (dedup_env != 0) : (hip_grouped_arch_gen() == 10);
    auto& ab = cur_act_buf();
    hipdedup::VerifyScratch* vs = hipdedup::ensure_scratch();
    if (dedup_on && cur_T >= 2 && cur_T <= 8 && np >= 2 && np <= hipdedup::MAX_VP && vs) {
        hipdedup::k_group_verify_hip<<<1, 128, 0, st>>>(
            d_ids, d_pairs, np, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it);
        if (mode != 2) {
            if (is_sub8_iq_code(c1) && ab.zbq && ab.zbsc) {
                k_quant_zb_hip<<<cur_T, 96, 0, st>>>(sc.z, cur_T, ab.zbq, ab.zbsc);
                NCX_HIPIQ_SWITCH_SUB8(c1, launch_w1_sub8_dedup, tab, np, ab.zbq, ab.zbsc, K10, clamp_scale, sc.h, st);
            } else {
                NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_dedup_one, tab, np, sc.z, K10, clamp_scale, sc.h, st);
            }
        }
        if (g_probe) g_probe("x_w1");
        if (mode != 1) {
            if (colw2_on_dev) {
                colw2::launch_w2(c2, tab, g_iq_layer_colw2, d_ids, d_pairs, np, sc.h, sc.y, st);
            } else if (is_sub8_iq_code(c2)) {
                NCX_HIPIQ_SWITCH_SUB8(c2, launch_w2_sub8_dedup, tab, np, sc.h, sc.y, st);
            } else {
                NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_dedup_one, tab, np, sc.h, sc.y, st);
            }
        }
        if (g_probe) g_probe("x_w2");
        return true;
    }

    // Path C: Single-Pair Wave32 DP4A IQ* / R4 Experts (T=1 decode or small fallback)
    // A/B measured: RDNA4 (R9700) wins with pre-quantized zb (-0.095 ms/tok); RDNA3.5 (Strix Halo) wins without (+0.063 ms/tok).
    static const int xpreq_env = std::getenv("NCX_HIP_XPREQ") ? std::atoi(std::getenv("NCX_HIP_XPREQ")) : -1;
    const bool xpreq_on = (xpreq_env >= 0) ? (xpreq_env != 0) : (hip_grouped_arch_gen() >= 12);
    if (mode != 2) {
        if (is_sub8_iq_code(c1) && cur_T >= 1 && cur_T <= 8) {
            NCX_HIPIQ_SWITCH_SUB8(c1, launch_w1_sub8_one, tab, d_ids, d_pairs, np, sc.z, K10, clamp_scale, sc.h, st);
        } else if (xpreq_on && cur_T >= 1 && cur_T <= 8 && ab.zbq && ab.zbsc) {
            k_quant_zb_hip<<<cur_T, 96, 0, st>>>(sc.z, cur_T, ab.zbq, ab.zbsc);
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_one_preq, tab, d_ids, d_pairs, np, ab.zbq, ab.zbsc, K10, clamp_scale, sc.h, st);
        } else {
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_one, tab, d_ids, d_pairs, np, sc.z, K10, clamp_scale, sc.h, st);
        }
    }
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        if (ab.w2_zstat && np > 0) k_w2_zstat_hip<<<np, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, ab.w2_zstat);
        if (colw2_on_dev && cur_T <= 8) {
            colw2::launch_w2(c2, tab, g_iq_layer_colw2, d_ids, d_pairs, np, sc.h, sc.y, st);
        } else if (is_sub8_iq_code(c2) && cur_T >= 1 && cur_T <= 8) {
            NCX_HIPIQ_SWITCH_SUB8(c2, launch_w2_sub8_one, tab, d_ids, d_pairs, np, sc.h, sc.y, st);
        } else {
            NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_one, tab, d_ids, d_pairs, np, sc.h, sc.y, st);
        }
    }
    if (g_probe) g_probe("x_w2");
    return true;
}

// P18: Single-pass HIP GGUF IQ/R4 -> (int8_t wq[N, K], float wsc[N, K/64]) decoder for direct INT8 WMMA prompt GEMM.
template <int CODE>
__global__ void __launch_bounds__(256) k_decode_iq_to_q8_64_hip(
    const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    constexpr int SBB = sb_bytes_const(CODE);
    const int sb_idx = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int w0 = 0, w1 = 0;
    float sc = 0.0f, mn = 0.0f;
    dec8_i8<CODE>(src + static_cast<size_t>(sb_idx) * static_cast<size_t>(SBB), lane, w0, w1, sc, mn);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = static_cast<float>(static_cast<int8_t>((w0 >> (8 * k)) & 0xFF));
        const float b = static_cast<float>(static_cast<int8_t>((w1 >> (8 * k)) & 0xFF));
        if constexpr (CODE == DC_Q4_K) {
            v[k]     = fmaf(sc, a, -mn);
            v[k + 4] = fmaf(sc, b, -mn);
        } else {
            v[k]     = sc * a;
            v[k + 4] = sc * b;
        }
        amax = fmaxf(amax, fmaxf(fabsf(v[k]), fabsf(v[k + 4])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc64 = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint2*>(wq + static_cast<size_t>(sb_idx) * 256u + static_cast<size_t>(lane) * 8u) = make_uint2(p0, p1);
    if ((lane & 7) == 0) wsc[static_cast<size_t>(sb_idx) * 4u + static_cast<size_t>(lane >> 3)] = sc64;
}

template <int CODE>
inline void launch_decode_q8_64_one(const uint8_t* src, int n_sb, int8_t* wq, float* wsc, cudaStream_t st) {
    k_decode_iq_to_q8_64_hip<CODE><<<dim3(static_cast<unsigned>((n_sb + 7) / 8)), 256, 0, st>>>(src, n_sb, wq, wsc);
}

inline bool launch_decode_iq_to_q8_64_hip(int code, const uint8_t* src, int n_sb, int8_t* wq, float* wsc, cudaStream_t st) {
    NCX_HIPIQ_SWITCH_ALL(code, launch_decode_q8_64_one, src, n_sb, wq, wsc, st);
    return true;
}

#undef NCX_HIPIQ_SWITCH_ALL
#undef NCX_HIPIQ_SWITCH_NOWMMA_Q4K
#undef NCX_HIPIQ_SWITCH_SUB8

}  // namespace hipiq
#endif  // STRATA_USE_HIP
