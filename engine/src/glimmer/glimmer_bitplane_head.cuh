#pragma once
// engine/src/glimmer/glimmer_bitplane_head.cuh
// Clean-room MIT Universal 100.000% Exact 2-Stage Bit-Plane LM Head & Fast DFlash-2 Draft Top-16 Scorer.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Supports all 22 quantized GGUF formats (including Q3_K(11), IQ3_S(21), IQ4_XS(23), Q4_K(12),
// Q5_K(13), Q6_K(14), Q8_0(8), NVFP4(40), Q2_K(10), Q4_0/1, Q5_0/1, IQ4_NL, MXFP4, Q2_0, IQ1/2/3).
//
// Architecture:
//   - Load-time repack (`BitplaneHead::build`): decodes exact weights in FP32 on GPU (0 B temp buffer),
//     packs centered 4-bit nibbles `hi_tiled` (uint2[n_tiles * nb32 * 32], ~641 MiB for 202K x 6656),
//     per-32 FP16 scale `d_tiled` (~80 MiB, zero offset term), and exact 8-group Cauchy-Schwarz residual
//     L2 norm `rho_sb` (FP16 rounded UP with 1.005x safety, ~3.1 MiB). Auto-skips if VRAM headroom < 1.5 GiB.
//   - `exact_argmax` (T = 1..64+, CUDA Graph safe):
//       Stage 1: INT8 Tensor Core mma.sync.m16n8k32 over 4-bit `hi_tiled` -> `tile_hi[t][tile]` + `seed_best[t]`.
//       Seed:    exact DP4A dot of `seed_best[t]` against `raw_w` -> tightens `d_max_lo[t]`.
//       Stage 2: exact DP4A dot ONLY on surviving tiles (`tile_hi >= d_max_lo`), lowest-ID tie-break.
//   - `draft_topk16_fast` (T = 15 for DFlash-2, CUDA Graph safe):
//       Fused INT8 Tensor Core m16n8k32 over 4-bit `hi_tiled` + 2-stage ballot-gated Top-16 directly into
//       DFlash-2 candidate buffer (zero logits HBM round-trip).

#include "nc_iq_tables.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::bphead {

// Binary-compatible with strata::glimmer::kernels::DraftCand ({float score; int32_t id;}).
struct Cand {
    float score;
    int32_t id;
};
static_assert(sizeof(Cand) == 8, "Cand must match 8-byte DraftCand layout");

struct __align__(4) Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

inline constexpr int kMaxT = 64;
inline constexpr int kMaxDraftT = 16;
inline constexpr int kRhoGroups = 8;
inline constexpr int kDraftSplits = 256;
inline constexpr float kBoundSafety = 1.005f;

inline bool available(int sm_major, int sm_minor) noexcept {
    (void)sm_minor;
    return sm_major >= 8;
}

inline bool supports_qtype(int qtype) noexcept {
    switch (qtype) {
        case 2: case 3: case 6: case 7: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20:
        case 21: case 22: case 23: case 29:
        case 39: case 40: case 42:
            return true;
        default:
            return false;
    }
}

// Returns true ONLY when the native LM head exceeds the ~4.5 bpw effective footprint of
// 4-bit hi_tiled + FP16 d_tiled (~728.6 MiB for 202048x6656).
// Beneficial for > 4.5 bpw formats (Q5_0, Q5_1, Q8_0, Q5_K, Q6_K — e.g. UD-Q6_K_XL);
// native tc16_wide / cuBLASLt NVFP4 is strictly faster and uses zero extra VRAM for <= 4.5 bpw.
inline bool is_beneficial_for_qtype(int qtype) noexcept {
    switch (qtype) {
        case 6:  // Q5_0 (5.5 bpw)
        case 7:  // Q5_1 (6.0 bpw)
        case 8:  // Q8_0 (8.5 bpw)
        case 13: // Q5_K (5.5 bpw)
        case 14: // Q6_K (6.56 bpw)
            return true;
        default:
            return false;
    }
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define GLIMMER_BPHEAD_SM80 1
#else
#define GLIMMER_BPHEAD_SM80 0
#endif

__host__ __device__ __forceinline__ size_t qtype_row_bytes(int qtype, int K) noexcept {
    if (K <= 0) return 0u;
    switch (qtype) {
        case 2:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;
        case 3:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 20u;
        case 6:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 22u;
        case 7:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 24u;
        case 8:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 34u;
        case 10: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 84u;
        case 11: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;
        case 12: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 144u;
        case 13: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 176u;
        case 14: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 210u;
        case 16: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 66u;
        case 17: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 74u;
        case 18: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 98u;
        case 19: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 50u;
        case 20: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;
        case 21: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;
        case 22: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 82u;
        case 23: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;
        case 29: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 56u;
        case 39: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 17u;
        case 40: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 36u;
        case 42: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 18u;
        default: return 0u;
    }
}

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    return c +
           static_cast<int>(static_cast<int8_t>(a & 0xFF)) * static_cast<int>(static_cast<int8_t>(b & 0xFF)) +
           static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF)) +
           static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF)) +
           static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
#endif
}

// Exact IEEE-754 int32 -> float for |x| <= 2^22 (avoids quarter-rate I2F on GeForce Blackwell).
__device__ __forceinline__ float i32_to_f32_fast(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return static_cast<uint32_t>(float_to_ordered(f)) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return (static_cast<unsigned long long>(float_to_u32_ordered(val)) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

// Fast PRMT+IMAD 4-nibble signed 4-bit -> packed int8x4 unpack (saves ~7 integer ops per MMA operand).
// SEL = 0x1100u unpacks the low 16 bits of pk; SEL = 0x3322u unpacks the high 16 bits directly.
template <uint32_t SEL>
__device__ __forceinline__ uint32_t unpack_s4x4_from_u32(uint32_t pk) {
    const uint32_t spread = __byte_perm(pk, 0u, SEL);
    const uint32_t v = (spread & 0x000F000Fu) | ((spread >> 4) & 0x0F000F00u);
    return v + ((v & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    return unpack_s4x4_from_u32<0x1100u>(static_cast<uint32_t>(p));
}

__device__ __forceinline__ float logit_epilogue(float v, float scale, float softcap) {
    v *= scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

#if GLIMMER_BPHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ uint16_t ld_u16_u(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) return __ldg(reinterpret_cast<const uint16_t*>(p));
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_u(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_u(p)));
}

__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue4m3_half_dev(uint8_t x) {
    if ((x & 0x7Fu) == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

__device__ __forceinline__ void decode_k4_sc_mn(int idx, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (idx < 4) {
        sc = static_cast<uint8_t>(__ldg(sc12 + idx) & 63u);
        mn = static_cast<uint8_t>(__ldg(sc12 + idx + 4) & 63u);
    } else {
        const uint8_t lo = __ldg(sc12 + idx + 4);
        sc = static_cast<uint8_t>((lo & 0x0Fu) | ((__ldg(sc12 + idx - 4) >> 6) << 4));
        mn = static_cast<uint8_t>((lo >> 4) | ((__ldg(sc12 + idx) >> 6) << 4));
    }
}

__device__ __forceinline__ int decode_q3k_sc(const uint8_t* blk, int t) {
    const uint8_t sb_lo = __ldg(blk + 96u + (t & 7));
    const uint8_t sb_hi = __ldg(blk + 104u + (t & 3));
    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
    return (lo4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ uint32_t bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (x & 0x1F1F1F1Fu) | (mk * 7u);
}

__device__ __forceinline__ uint32_t apply_sign4(uint32_t g, uint32_t s4) {
    const uint32_t neg = ((s4 & 1u) ? 0x000000FFu : 0u) |
                         ((s4 & 2u) ? 0x0000FF00u : 0u) |
                         ((s4 & 4u) ? 0x00FF0000u : 0u) |
                         ((s4 & 8u) ? 0xFF000000u : 0u);
    return (g ^ neg) + (neg & 0x01010101u);
}

__device__ __forceinline__ uint32_t unpack_iq4nl_4(uint32_t raw, bool hi) {
    const uint32_t u = (hi ? (raw >> 4) : raw) & 0x0F0F0F0Fu;
    const uint32_t m = u & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) | ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    const uint32_t hi_v = __byte_perm(0x26190D01u, 0x71594535u, sel);
    const uint32_t mask = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~mask) | (hi_v & mask);
}

__device__ __forceinline__ uint32_t unpack_e2m1x2_4(uint32_t raw, bool hi) {
    const uint32_t u = (hi ? (raw >> 4) : raw) & 0x0F0F0F0Fu;
    const uint32_t m = u & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) | ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t mask = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~mask) | (neg & mask);
}

__device__ __forceinline__ uint32_t unpack_q2_0_4(uint8_t byte_val) {
    const uint32_t sel = (static_cast<uint32_t>(byte_val) & 0x03u) |
                         ((static_cast<uint32_t>(byte_val >> 2) & 0x03u) << 4) |
                         ((static_cast<uint32_t>(byte_val >> 4) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(byte_val >> 6) & 0x03u) << 12);
    return __byte_perm(0x020100FFu, 0x020100FFu, sel);
}

// Decode 8 exact FP32 elements of 32-element block `b` for lane quad index `tig` in 0..3:
//   w0[0..3] = elements [tig*4 .. tig*4 + 3]
//   w1[0..3] = elements [16 + tig*4 .. 16 + tig*4 + 3]
template <int QTYPE>
__device__ __forceinline__ void decode_block32_pair4(
    const uint8_t* row_ptr, int b, int tig, float nvfp4_scale,
    float (&w0)[4], float (&w1)[4]) {
    namespace iq = strata::nemochonk::iq;
    if constexpr (QTYPE == 8) { // Q8_0 (34B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const float d = ld_f16_f32(blk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 2u + tig * 4 + j)));
            w1[j] = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 18u + tig * 4 + j)));
        }
    } else if constexpr (QTYPE == 2) { // Q4_0 (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18u;
        const float d = ld_f16_f32(blk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = __ldg(blk + 2u + tig * 4 + j);
            w0[j] = d * static_cast<float>(static_cast<int>(qb & 0x0Fu) - 8);
            w1[j] = d * static_cast<float>(static_cast<int>(qb >> 4) - 8);
        }
    } else if constexpr (QTYPE == 3) { // Q4_1 (20B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 20u;
        const float d = ld_f16_f32(blk);
        const float m = ld_f16_f32(blk + 2u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = __ldg(blk + 4u + tig * 4 + j);
            w0[j] = fmaf(d, static_cast<float>(qb & 0x0Fu), m);
            w1[j] = fmaf(d, static_cast<float>(qb >> 4), m);
        }
    } else if constexpr (QTYPE == 6) { // Q5_0 (22B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 22u;
        const float d = ld_f16_f32(blk);
        const uint32_t qh = ld_u32_u(blk + 2u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tig * 4 + j;
            const uint8_t qb = __ldg(blk + 6u + idx);
            const uint32_t h0 = ((qh >> idx) & 1u) << 4;
            const uint32_t h1 = ((qh >> (idx + 16)) & 1u) << 4;
            w0[j] = d * static_cast<float>(static_cast<int>((qb & 0x0Fu) | h0) - 16);
            w1[j] = d * static_cast<float>(static_cast<int>((qb >> 4) | h1) - 16);
        }
    } else if constexpr (QTYPE == 7) { // Q5_1 (24B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 24u;
        const float d = ld_f16_f32(blk);
        const float m = ld_f16_f32(blk + 2u);
        const uint32_t qh = ld_u32_u(blk + 4u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tig * 4 + j;
            const uint8_t qb = __ldg(blk + 8u + idx);
            const uint32_t h0 = ((qh >> idx) & 1u) << 4;
            const uint32_t h1 = ((qh >> (idx + 16)) & 1u) << 4;
            w0[j] = fmaf(d, static_cast<float>((qb & 0x0Fu) | h0), m);
            w1[j] = fmaf(d, static_cast<float>((qb >> 4) | h1), m);
        }
    } else if constexpr (QTYPE == 20) { // IQ4_NL (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18u;
        const float d = ld_f16_f32(blk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = __ldg(blk + 2u + tig * 4 + j);
            w0[j] = d * static_cast<float>(iq::c_kvalues_iq4nl[qb & 0x0Fu]);
            w1[j] = d * static_cast<float>(iq::c_kvalues_iq4nl[qb >> 4]);
        }
    } else if constexpr (QTYPE == 39) { // MXFP4 (17B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 17u;
        const float d = e8m0_half_dev(__ldg(blk));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = __ldg(blk + 1u + tig * 4 + j);
            w0[j] = d * static_cast<float>(iq::c_kvalues_mxfp4x2[qb & 0x0Fu]);
            w1[j] = d * static_cast<float>(iq::c_kvalues_mxfp4x2[qb >> 4]);
        }
    } else if constexpr (QTYPE == 40) { // NVFP4 (36B / 64)
        const int b64 = b >> 1;
        const int half32 = b & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 36u;
        const int s0 = half32 * 2;
        const int s1 = s0 + 1;
        const float d0 = ue4m3_half_dev(__ldg(blk + s0)) * nvfp4_scale;
        const float d1 = ue4m3_half_dev(__ldg(blk + s1)) * nvfp4_scale;
        const bool hi = (tig >= 2);
        const int off = (tig & 1) * 4;
        const uint8_t* q0 = blk + 4u + s0 * 8 + off;
        const uint8_t* q1 = blk + 4u + s1 * 8 + off;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = __ldg(q0 + j);
            const uint8_t b1 = __ldg(q1 + j);
            w0[j] = d0 * static_cast<float>(iq::c_kvalues_mxfp4x2[hi ? (b0 >> 4) : (b0 & 0x0Fu)]);
            w1[j] = d1 * static_cast<float>(iq::c_kvalues_mxfp4x2[hi ? (b1 >> 4) : (b1 & 0x0Fu)]);
        }
    } else if constexpr (QTYPE == 42) { // Q2_0 (18B / 64)
        const int b64 = b >> 1;
        const int half32 = b & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 18u;
        const float d = ld_f16_f32(blk);
        const uint8_t b0 = __ldg(blk + 2u + half32 * 8 + tig);
        const uint8_t b1 = __ldg(blk + 2u + half32 * 8 + 4 + tig);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = d * static_cast<float>(static_cast<int>((b0 >> (2 * j)) & 3u) - 1);
            w1[j] = d * static_cast<float>(static_cast<int>((b1 >> (2 * j)) & 3u) - 1);
        }
    } else if constexpr (QTYPE == 10) { // Q2_K (84B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int n = ib >> 2;
        const int sh = (ib & 3) * 2;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 84u;
        const float d = ld_f16_f32(blk + 80u);
        const float dmin = ld_f16_f32(blk + 82u);
        const uint8_t scb0 = __ldg(blk + 2 * ib + 0);
        const uint8_t scb1 = __ldg(blk + 2 * ib + 1);
        const float dl0 = d * static_cast<float>(scb0 & 0x0Fu);
        const float ml0 = dmin * static_cast<float>(scb0 >> 4);
        const float dl1 = d * static_cast<float>(scb1 & 0x0Fu);
        const float ml1 = dmin * static_cast<float>(scb1 >> 4);
        const uint8_t* qp0 = blk + 16u + 32 * n + tig * 4;
        const uint8_t* qp1 = qp0 + 16u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = fmaf(dl0, static_cast<float>((__ldg(qp0 + j) >> sh) & 3u), -ml0);
            w1[j] = fmaf(dl1, static_cast<float>((__ldg(qp1 + j) >> sh) & 3u), -ml1);
        }
    } else if constexpr (QTYPE == 11) { // Q3_K (110B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int n = ib >> 2;
        const int s = ib & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 110u;
        const float d_all = ld_f16_f32(blk + 108u);
        const float dl0 = d_all * static_cast<float>(decode_q3k_sc(blk, 8 * n + 2 * s + 0));
        const float dl1 = d_all * static_cast<float>(decode_q3k_sc(blk, 8 * n + 2 * s + 1));
        const int hm_bit = 4 * n + s;
        const int q_sh = 2 * s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int l0 = tig * 4 + j;
            const int l1 = 16 + l0;
            const uint8_t qb0 = __ldg(blk + 32u + 32 * n + l0);
            const uint8_t qb1 = __ldg(blk + 32u + 32 * n + l1);
            const uint8_t hm0 = __ldg(blk + l0);
            const uint8_t hm1 = __ldg(blk + l1);
            const int q0 = ((hm0 >> hm_bit) & 1u) ? static_cast<int>((qb0 >> q_sh) & 3u)
                                                  : (static_cast<int>((qb0 >> q_sh) & 3u) - 4);
            const int q1 = ((hm1 >> hm_bit) & 1u) ? static_cast<int>((qb1 >> q_sh) & 3u)
                                                  : (static_cast<int>((qb1 >> q_sh) & 3u) - 4);
            w0[j] = dl0 * static_cast<float>(q0);
            w1[j] = dl1 * static_cast<float>(q1);
        }
    } else if constexpr (QTYPE == 12) { // Q4_K (144B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 144u;
        const float d = ld_f16_f32(blk);
        const float dmin = ld_f16_f32(blk + 2u);
        uint8_t sc_u = 0, mn_u = 0;
        decode_k4_sc_mn(ib, blk + 4u, sc_u, mn_u);
        const float dl = d * static_cast<float>(sc_u);
        const float ml = dmin * static_cast<float>(mn_u);
        const int pair = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const uint8_t* qp = blk + 16u + 32 * pair;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b0 = __ldg(qp + tig * 4 + j);
            const uint8_t b1 = __ldg(qp + 16 + tig * 4 + j);
            w0[j] = fmaf(dl, static_cast<float>(hi ? (b0 >> 4) : (b0 & 0x0Fu)), -ml);
            w1[j] = fmaf(dl, static_cast<float>(hi ? (b1 >> 4) : (b1 & 0x0Fu)), -ml);
        }
    } else if constexpr (QTYPE == 13) { // Q5_K (176B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 176u;
        const float d = ld_f16_f32(blk);
        const float dmin = ld_f16_f32(blk + 2u);
        uint8_t sc_u = 0, mn_u = 0;
        decode_k4_sc_mn(ib, blk + 4u, sc_u, mn_u);
        const float dl = d * static_cast<float>(sc_u);
        const float ml = dmin * static_cast<float>(mn_u);
        const int pair = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const uint8_t* qp = blk + 48u + 32 * pair;
        const uint8_t* hp = blk + 16u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k0 = tig * 4 + j;
            const int k1 = 16 + k0;
            const uint8_t b0 = __ldg(qp + k0);
            const uint8_t b1 = __ldg(qp + k1);
            const uint8_t q0 = static_cast<uint8_t>((hi ? (b0 >> 4) : (b0 & 0x0Fu)) | (((__ldg(hp + k0) >> ib) & 1u) << 4));
            const uint8_t q1 = static_cast<uint8_t>((hi ? (b1 >> 4) : (b1 & 0x0Fu)) | (((__ldg(hp + k1) >> ib) & 1u) << 4));
            w0[j] = fmaf(dl, static_cast<float>(q0), -ml);
            w1[j] = fmaf(dl, static_cast<float>(q1), -ml);
        }
    } else if constexpr (QTYPE == 14) { // Q6_K (210B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int n = ib >> 2;
        const int q = ib & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 210u;
        const float d_all = ld_f16_f32(blk + 208u);
        const float ds0 = d_all * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + 0)));
        const float ds1 = d_all * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + 1)));
        const uint8_t* ql = blk + 64 * n + 32 * (q & 1);
        const uint8_t* qh = blk + 128 + 32 * n;
        const int lo_sh = (q < 2) ? 0 : 4;
        const int hi_sh = 2 * q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int l0 = tig * 4 + j;
            const int l1 = 16 + l0;
            const int v0 = static_cast<int>(((__ldg(ql + l0) >> lo_sh) & 0x0Fu) | (((__ldg(qh + l0) >> hi_sh) & 3u) << 4)) - 32;
            const int v1 = static_cast<int>(((__ldg(ql + l1) >> lo_sh) & 0x0Fu) | (((__ldg(qh + l1) >> hi_sh) & 3u) << 4)) - 32;
            w0[j] = ds0 * static_cast<float>(v0);
            w1[j] = ds1 * static_cast<float>(v1);
        }
    } else if constexpr (QTYPE == 23) { // IQ4_XS (136B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 136u;
        const float d = ld_f16_f32(blk);
        const uint16_t sh = ld_u16_u(blk + 2u);
        const uint8_t sl_b = __ldg(blk + 4u + (ib >> 1));
        const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float sc = d * static_cast<float>(ls - 32);
        const uint8_t* qp = blk + 8u + ib * 16 + tig * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = __ldg(qp + j);
            w0[j] = sc * static_cast<float>(iq::c_kvalues_iq4nl[qb & 0x0Fu]);
            w1[j] = sc * static_cast<float>(iq::c_kvalues_iq4nl[qb >> 4]);
        }
    } else if constexpr (QTYPE == 21) { // IQ3_S (110B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 110u;
        const float d = ld_f16_f32(blk);
        const uint8_t qh = __ldg(blk + 66u + ib);
        const uint8_t scb = __ldg(blk + 106u + (ib >> 1));
        const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        const float sc = d * (1.0f + 2.0f * static_cast<float>(sc4));
        const uint32_t i0 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 8 + 2 * l0 + sub4)) |
                            (((static_cast<uint32_t>(qh) >> (2 * l0 + sub4)) & 1u) << 8);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 8 + 2 * l1 + sub4)) |
                            (((static_cast<uint32_t>(qh) >> (2 * l1 + sub4)) & 1u) << 8);
        const uint32_t g0 = iq::c_iq3s_grid[i0];
        const uint32_t g1 = iq::c_iq3s_grid[i1];
        const uint8_t sb0 = __ldg(blk + 74u + ib * 4 + l0) >> (4 * sub4);
        const uint8_t sb1 = __ldg(blk + 74u + ib * 4 + l1) >> (4 * sub4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
            const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            w0[j] = ((sb0 >> j) & 1u) ? (-sc * m0) : (sc * m0);
            w1[j] = ((sb1 >> j) & 1u) ? (-sc * m1) : (sc * m1);
        }
    } else if constexpr (QTYPE == 16) { // IQ2_XXS (66B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 66u;
        const float d = ld_f16_f32(blk);
        const uint32_t aux0 = ld_u32_u(blk + 2u + ib * 8);
        const uint32_t aux1 = ld_u32_u(blk + 6u + ib * 8);
        const float sc = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t g0 = iq::c_iq2xxs_grid[(aux0 >> (8 * l0)) & 0xFFu];
        const uint64_t g1 = iq::c_iq2xxs_grid[(aux0 >> (8 * l1)) & 0xFFu];
        const uint32_t w0g = sub4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0);
        const uint32_t w1g = sub4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1);
        const uint8_t s0 = iq::c_ksigns_iq2xs[(aux1 >> (7 * l0)) & 127u] >> (4 * sub4);
        const uint8_t s1 = iq::c_ksigns_iq2xs[(aux1 >> (7 * l1)) & 127u] >> (4 * sub4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = static_cast<float>((w0g >> (8 * j)) & 0xFFu);
            const float m1 = static_cast<float>((w1g >> (8 * j)) & 0xFFu);
            w0[j] = ((s0 >> j) & 1u) ? (-sc * m0) : (sc * m0);
            w1[j] = ((s1 >> j) & 1u) ? (-sc * m1) : (sc * m1);
        }
    } else if constexpr (QTYPE == 17) { // IQ2_XS (74B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 74u;
        const float d = ld_f16_f32(blk);
        const uint8_t scb = __ldg(blk + 66u + ib);
        const float sc0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
        const float sc1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        const uint16_t q0 = ld_u16_u(blk + 2u + (ib * 4 + l0) * 2);
        const uint16_t q1 = ld_u16_u(blk + 2u + (ib * 4 + l1) * 2);
        const uint64_t g0 = iq::c_iq2xs_grid[q0 & 511u];
        const uint64_t g1 = iq::c_iq2xs_grid[q1 & 511u];
        const uint32_t w0g = sub4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0);
        const uint32_t w1g = sub4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1);
        const uint8_t s0 = iq::c_ksigns_iq2xs[q0 >> 9] >> (4 * sub4);
        const uint8_t s1 = iq::c_ksigns_iq2xs[q1 >> 9] >> (4 * sub4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = static_cast<float>((w0g >> (8 * j)) & 0xFFu);
            const float m1 = static_cast<float>((w1g >> (8 * j)) & 0xFFu);
            w0[j] = ((s0 >> j) & 1u) ? (-sc0 * m0) : (sc0 * m0);
            w1[j] = ((s1 >> j) & 1u) ? (-sc1 * m1) : (sc1 * m1);
        }
    } else if constexpr (QTYPE == 22) { // IQ2_S (82B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 82u;
        const float d = ld_f16_f32(blk);
        const uint8_t qh = __ldg(blk + 66u + ib);
        const uint8_t scb = __ldg(blk + 74u + ib);
        const float sc0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
        const float sc1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        const uint32_t idx0 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l0)) |
                              (((static_cast<uint32_t>(qh) >> (2 * l0)) & 3u) << 8);
        const uint32_t idx1 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l1)) |
                              (((static_cast<uint32_t>(qh) >> (2 * l1)) & 3u) << 8);
        const uint64_t g0 = iq::c_iq2s_grid[idx0];
        const uint64_t g1 = iq::c_iq2s_grid[idx1];
        const uint32_t w0g = sub4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0);
        const uint32_t w1g = sub4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1);
        const uint8_t s0 = __ldg(blk + 34u + ib * 4 + l0) >> (4 * sub4);
        const uint8_t s1 = __ldg(blk + 34u + ib * 4 + l1) >> (4 * sub4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = static_cast<float>((w0g >> (8 * j)) & 0xFFu);
            const float m1 = static_cast<float>((w1g >> (8 * j)) & 0xFFu);
            w0[j] = ((s0 >> j) & 1u) ? (-sc0 * m0) : (sc0 * m0);
            w1[j] = ((s1 >> j) & 1u) ? (-sc1 * m1) : (sc1 * m1);
        }
    } else if constexpr (QTYPE == 18) { // IQ3_XXS (98B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 98u;
        const float d = ld_f16_f32(blk);
        const uint32_t aux1 = ld_u32_u(blk + 66u + ib * 4);
        const float sc = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
        const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(blk + 2u + ib * 8 + 2 * l0 + sub4)];
        const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(blk + 2u + ib * 8 + 2 * l1 + sub4)];
        const uint8_t s0 = iq::c_ksigns_iq2xs[(aux1 >> (7 * l0)) & 127u] >> (4 * sub4);
        const uint8_t s1 = iq::c_ksigns_iq2xs[(aux1 >> (7 * l1)) & 127u] >> (4 * sub4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
            const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            w0[j] = ((s0 >> j) & 1u) ? (-sc * m0) : (sc * m0);
            w1[j] = ((s1 >> j) & 1u) ? (-sc * m1) : (sc * m1);
        }
    } else if constexpr (QTYPE == 19) { // IQ1_S (50B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 50u;
        const float d = ld_f16_f32(blk);
        const uint16_t qhv = ld_u16_u(blk + 34u + ib * 2);
        const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
        const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t i0 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l0)) |
                            (((static_cast<uint32_t>(qhv) >> (3 * l0)) & 7u) << 8);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l1)) |
                            (((static_cast<uint32_t>(qhv) >> (3 * l1)) & 7u) << 8);
        const uint64_t g0 = iq::c_iq1s_grid[i0];
        const uint64_t g1 = iq::c_iq1s_grid[i1];
        const uint32_t w0g = sub4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0);
        const uint32_t w1g = sub4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = dl * (static_cast<float>(static_cast<int8_t>((w0g >> (8 * j)) & 0xFFu)) + delta);
            w1[j] = dl * (static_cast<float>(static_cast<int8_t>((w1g >> (8 * j)) & 0xFFu)) + delta);
        }
    } else if constexpr (QTYPE == 29) { // IQ1_M (56B / 256)
        const int sb = b >> 3;
        const int ib = b & 7;
        const int l0 = tig >> 1;
        const int l1 = 2 + l0;
        const int sub4 = tig & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 56u;
        const uint16_t sc0 = ld_u16_u(blk + 48u);
        const uint16_t sc1 = ld_u16_u(blk + 50u);
        const uint16_t sc2 = ld_u16_u(blk + 52u);
        const uint16_t sc3 = ld_u16_u(blk + 54u);
        const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                         ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(scale_u16));
        const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const uint16_t sc_ib = static_cast<uint16_t>(sc_pair >> (6 * (ib & 1)));
        const float dl0 = d * static_cast<float>(2 * (sc_ib & 7u) + 1);
        const float dl1 = d * static_cast<float>(2 * ((sc_ib >> 3) & 7u) + 1);
        const uint8_t qhb0 = __ldg(blk + 32u + 2 * ib + 0);
        const uint8_t qhb1 = __ldg(blk + 32u + 2 * ib + 1);
        const uint32_t i0 = static_cast<uint32_t>(__ldg(blk + 4 * ib + l0)) |
                            ((static_cast<uint32_t>(qhb0) << ((l0 & 1) ? 4 : 8)) & 0x700u);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(blk + 4 * ib + l1)) |
                            ((static_cast<uint32_t>(qhb1) << ((l1 & 1) ? 4 : 8)) & 0x700u);
        const float delta0 = (qhb0 & ((l0 & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const float delta1 = (qhb1 & ((l1 & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const uint64_t g0 = iq::c_iq1s_grid[i0];
        const uint64_t g1 = iq::c_iq1s_grid[i1];
        const uint32_t w0g = sub4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0);
        const uint32_t w1g = sub4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = dl0 * (static_cast<float>(static_cast<int8_t>((w0g >> (8 * j)) & 0xFFu)) + delta0);
            w1[j] = dl1 * (static_cast<float>(static_cast<int8_t>((w1g >> (8 * j)) & 0xFFu)) + delta1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { w0[j] = 0.0f; w1[j] = 0.0f; }
    }
}

// Universal load-time repack: decodes exact FP32 weights on the fly -> centered 4-bit `hi_tiled` +
// per-32 FP16 `d_tiled` (zero offset) + exact 8-group FP64->FP16-rounded-UP Cauchy-Schwarz residual norm `rho_sb`.
template <int QTYPE>
__global__ void __launch_bounds__(256) k_bp_repack_universal(
    const uint8_t* __restrict__ src, size_t row_bytes, float nvfp4_scale,
    uint2* __restrict__ hi_tiled, uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
    int n_in, int n_out) {
#if GLIMMER_BPHEAD_SM80
    const int tile = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                     (static_cast<int>(threadIdx.x) >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    const uint8_t* src0 = src + static_cast<size_t>(v0 ? r0 : 0) * row_bytes;
    const uint8_t* src1 = src + static_cast<size_t>(v1 ? r1 : 0) * row_bytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0;
        double err_sq1 = 0.0;
        const int b_beg = (grp * nb) / kRhoGroups;
        const int b_end = ((grp + 1) * nb) / kRhoGroups;

        for (int b = b_beg; b < b_end; ++b) {
            uint16_t p00 = 0u, p01 = 0u, p10 = 0u, p11 = 0u;

            auto pack_row = [&](bool valid, const uint8_t* rsrc, int row_slot,
                                uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    decode_block32_pair4<QTYPE>(rsrc, b, tig, nvfp4_scale, w0, w1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

                if (!valid) {
                    if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = 0u;
                    plo = 0u;
                    phi = 0u;
                    return;
                }
                const float d32 = fmaxf(-mn * 0.125f, mx * (1.0f / 7.0f));
                const float d_clamped = fminf(d32, 65504.0f);
                __half d_h = __float2half_rn(d_clamped);
                if (d_clamped > 0.0f && __half_as_ushort(d_h) == 0u) d_h = __ushort_as_half(1u);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = __half_as_ushort(d_h);

                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0u, o1 = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= static_cast<uint16_t>((q0 & 0xF) << (4 * j));
                    o1 |= static_cast<uint16_t>((q1 & 0xF) << (4 * j));
                    const double e0 = static_cast<double>(w0[j]) - static_cast<double>(d_q) * static_cast<double>(q0);
                    const double e1 = static_cast<double>(w1[j]) - static_cast<double>(d_q) * static_cast<double>(q1);
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            pack_row(v0, src0, g, p00, p01, err_sq0);
            pack_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[(static_cast<size_t>(tile) * nb + b) * 32u + lane] =
                make_uint2(static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p10) << 16),
                           static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p11) << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[static_cast<size_t>(r0) * kRhoGroups + grp] =
                f32_to_f16_round_up(static_cast<float>(sqrt(err_sq0)) * kBoundSafety);
            if (v1) rho_sb[static_cast<size_t>(r1) * kRhoGroups + grp] =
                f32_to_f16_round_up(static_cast<float>(sqrt(err_sq1)) * kBoundSafety);
        }
    }
#else
    (void)src; (void)row_bytes; (void)nvfp4_scale; (void)hi_tiled; (void)d_tiled;
    (void)rho_sb; (void)n_in; (void)n_out;
#endif
}

// Standalone Q8_1 quantizer fallback used only when caller passes x_q8_1 == nullptr.
__global__ void __launch_bounds__(256) k_bp_quant_f32_q8_1(
    const float* __restrict__ x, Q81Block* __restrict__ y, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n_total) return;
    const float xi = x[i];
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d_raw = amax * (1.0f / 127.0f);
    const float d = (d_raw > 65504.0f) ? 65504.0f : d_raw;
    int8_t q = 0;
    if (d > 0.0f) {
        const int qi = __float2int_rn(xi / d);
        q = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    const int blk = i >> 5;
    const int lane = i & 31;
    y[blk].qs[lane] = q;
    if (lane == 0) {
        const float sc = (fabsf(sum) > 65504.0f) ? copysignf(65504.0f, sum) : sum;
        y[blk].ds = __halves2half2(__float2half_rn(d), __float2half_rn(sc));
    }
}

// Compute exact 8-group L2 norms of quantized activation x_q8_1 and reset per-token accumulators.
// Grid: (T), Block: 256 (8 warps = 1 warp per rho group -> zero atomicAdd!).
__global__ void __launch_bounds__(256) k_bp_prep(
    const Q81Block* __restrict__ xq, int n_in, int T,
    float* __restrict__ x_norm, float* __restrict__ x_norm_sb,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_seed_best,
    unsigned long long* __restrict__ d_best) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + static_cast<size_t>(t) * static_cast<size_t>(nb32);

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    const int b_beg = (grp * nb32) / kRhoGroups;
    const int b_end = ((grp + 1) * nb32) / kRhoGroups;
    double g_sq = 0.0;
    for (int b = b_beg + lane; b < b_end; b += 32) {
        const float dx = __low2float(__ldg(&xt[b].ds));
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int q_sq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int w = __ldg(x4 + j);
            q_sq = dp4a_s8(w, w, q_sq);
        }
        g_sq += static_cast<double>(dx) * static_cast<double>(dx) * static_cast<double>(q_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_sq += __shfl_xor_sync(0xffffffffu, g_sq, off);
    }
    __shared__ double s_grp[kRhoGroups];
    if (lane == 0) {
        s_grp[grp] = g_sq;
        x_norm_sb[static_cast<size_t>(t) * kRhoGroups + grp] = static_cast<float>(sqrt(g_sq));
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) tot += s_grp[g];
        x_norm[t] = static_cast<float>(sqrt(tot));
    }
}

// Stage 1: Unified zero-offset INT8 Tensor Core m16n8k32 screening over 4-bit hi_tiled for T = 1..64.
// Deadlock-safe for arbitrary n_out (non-multiple-of-64 vocab sizes). 0 register spills.
template <int MAX_NTILES>
__global__ void __launch_bounds__(128, (MAX_NTILES <= 4 ? 4 : 2)) k_bp_stage1_tc(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq,
    const float* __restrict__ x_norm_sb, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if GLIMMER_BPHEAD_SM80
    constexpr int kWarps = 4;
    constexpr int kMaxT = MAX_NTILES * 8;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile_base = static_cast<int>(blockIdx.x) * kWarps;
    if (tile_base >= n_tiles) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;

    const int tile = tile_base + warp;
    const bool tile_ok = (tile < n_tiles);
    const int safe_tile = tile_ok ? tile : 0;

    // Bank-conflict-free split layout: thread (g, tig) reads bank (g*4 + tig) = lane (1-way!).
    __shared__ alignas(16) uint32_t s_xq_lo[8][kMaxT][4];
    __shared__ alignas(16) uint32_t s_xq_hi[8][kMaxT][4];
    __shared__ float s_dx[8][kMaxT];
    __shared__ float s_xnorm_sb[kMaxT][kRhoGroups];

    for (int idx = tid; idx < kMaxT * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = (t < T) ? x_norm_sb[static_cast<size_t>(t) * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_ok && (r0 < n_out);
    const bool v1 = tile_ok && (r1 < n_out);

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = hi_tiled + static_cast<size_t>(safe_tile) * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + static_cast<size_t>(safe_tile) * nb32 * 16u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int b_lim = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < kMaxT * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4* dst_lo = reinterpret_cast<uint4*>(s_xq_lo[b][t]);
            uint4* dst_hi = reinterpret_cast<uint4*>(s_xq_hi[b][t]);
            if (t < T && b < b_lim) {
                const Q81Block& blk = xq[static_cast<size_t>(t) * nb32 + (k_blk0 + b)];
                s_dx[b][t] = __low2float(__ldg(&blk.ds));
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                *dst_lo = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                *dst_hi = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
            } else {
                s_dx[b][t] = 0.0f;
                *dst_lo = make_uint4(0u, 0u, 0u, 0u);
                *dst_hi = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_ok) {
            auto run_b = [&](int b) {
                const uint2 pk = __ldg(hi2_base + static_cast<size_t>(k_blk0 + b) * 32u);
                const uint32_t a0 = unpack_s4x4_from_u32<0x1100u>(pk.x);
                const uint32_t a1 = unpack_s4x4_from_u32<0x3322u>(pk.x);
                const uint32_t a2 = unpack_s4x4_from_u32<0x1100u>(pk.y);
                const uint32_t a3 = unpack_s4x4_from_u32<0x3322u>(pk.y);
                const uint16_t* db = dt_base + static_cast<size_t>(k_blk0 + b) * 16u;
                const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));

#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = s_xq_lo[b][tg][tig];
                    const uint32_t b1 = s_xq_hi[b][tg][tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float sx0 = s_dx[b][t0];
                    const float sx1 = s_dx[b][t1];
                    acc[nt][0] = fmaf(dw0 * sx0, i32_to_f32_fast(d[0]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * sx1, i32_to_f32_fast(d[1]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * sx0, i32_to_f32_fast(d[2]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * sx1, i32_to_f32_fast(d[3]), acc[nt][3]);
                }
            };
            if (b_lim == 8) {
#pragma unroll
                for (int b = 0; b < 8; ++b) run_b(b);
            } else {
                for (int b = 0; b < b_lim; ++b) run_b(b);
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;

    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + static_cast<size_t>(r0) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + static_cast<size_t>(r1) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = (tc < T);
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    rad0 = fmaf(r0_g[gg], xn, rad0);
                    rad1 = fmaf(r1_g[gg], xn, rad1);
                }
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const float lo0 = (active && v0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (ap0 + rad0) : -1e38f;
            const float lo1 = (active && v1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (ap1 + rad1) : -1e38f;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? ap0 : -1e38f;
            const float my_ap1 = (active && v1) ? ap1 : -1e38f;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                d_tile_hi[static_cast<size_t>(tc) * static_cast<size_t>(n_tiles) + static_cast<size_t>(tile)] = tile_hi;
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                    atomicMax(d_seed_best + tc, seed_cand);
                }
            }
        }
    }
#else
    (void)hi_tiled; (void)d_tiled; (void)rho_sb; (void)xq; (void)x_norm_sb; (void)n_in; (void)n_out;
    (void)T; (void)d_max_lo; (void)d_tile_hi; (void)d_seed_best;
#endif
}

// Exact DP4A dot product of 1 vocab row against Q8_1 activation (all 32 lanes active, 0 spills).
// Matches exact <w_r, x_q8> so Cauchy-Schwarz bounds hold mathematically for all 22 quant formats.
template <int QTYPE>
__device__ __forceinline__ float exact_dot_row_warp(
    const uint8_t* __restrict__ raw_w, size_t row_bytes, float nvfp4_scale,
    int row, const Q81Block* __restrict__ xt, int nb32, int lane) {
    namespace iq = strata::nemochonk::iq;
    const uint8_t* rsrc = raw_w + static_cast<size_t>(row) * row_bytes;
    float sum = 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#else
#pragma unroll 1
#endif
    for (int b = lane; b < nb32; b += 32) {
        const float dx = __low2float(__ldg(&xt[b].ds));
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);

        if constexpr (QTYPE == 8) { // Q8_0 (34B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 34u;
            const float dw = ld_f16_f32(blk);
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 8; ++j) {
                dot = dp4a_s8(static_cast<int>(ld_u32_u(blk + 2u + j * 4)), __ldg(x4 + j), dot);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 2) { // Q4_0 (18B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 18u;
            const float dw = ld_f16_f32(blk);
            int dot = 0, sumq = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 2u + j * 4);
                const int a0 = __ldg(x4 + j);
                const int a1 = __ldg(x4 + j + 4);
                dot = dp4a_s8(static_cast<int>(raw & 0x0F0F0F0Fu), a0, dot);
                dot = dp4a_s8(static_cast<int>((raw >> 4) & 0x0F0F0F0Fu), a1, dot);
                sumq = dp4a_s8(0x01010101, a0, sumq);
                sumq = dp4a_s8(0x01010101, a1, sumq);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot - 8 * sumq), sum);
        } else if constexpr (QTYPE == 3) { // Q4_1 (20B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 20u;
            const float dw = ld_f16_f32(blk);
            const float mw = ld_f16_f32(blk + 2u);
            int dot = 0, sumq = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 4u + j * 4);
                const int a0 = __ldg(x4 + j);
                const int a1 = __ldg(x4 + j + 4);
                dot = dp4a_s8(static_cast<int>(raw & 0x0F0F0F0Fu), a0, dot);
                dot = dp4a_s8(static_cast<int>((raw >> 4) & 0x0F0F0F0Fu), a1, dot);
                sumq = dp4a_s8(0x01010101, a0, sumq);
                sumq = dp4a_s8(0x01010101, a1, sumq);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), fmaf(mw * dx, static_cast<float>(sumq), sum));
        } else if constexpr (QTYPE == 6) { // Q5_0 (22B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 22u;
            const float dw = ld_f16_f32(blk);
            const uint32_t qh = ld_u32_u(blk + 2u);
            int dot = 0, sumq = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 6u + j * 4);
                const int a0 = __ldg(x4 + j);
                const int a1 = __ldg(x4 + j + 4);
                const uint32_t h0 = (((qh >> (4 * j + 0)) & 1u) << 4) |
                                    (((qh >> (4 * j + 1)) & 1u) << 12) |
                                    (((qh >> (4 * j + 2)) & 1u) << 20) |
                                    (((qh >> (4 * j + 3)) & 1u) << 28);
                const uint32_t h1 = (((qh >> (16 + 4 * j + 0)) & 1u) << 4) |
                                    (((qh >> (16 + 4 * j + 1)) & 1u) << 12) |
                                    (((qh >> (16 + 4 * j + 2)) & 1u) << 20) |
                                    (((qh >> (16 + 4 * j + 3)) & 1u) << 28);
                dot = dp4a_s8(static_cast<int>((raw & 0x0F0F0F0Fu) | h0), a0, dot);
                dot = dp4a_s8(static_cast<int>(((raw >> 4) & 0x0F0F0F0Fu) | h1), a1, dot);
                sumq = dp4a_s8(0x01010101, a0, sumq);
                sumq = dp4a_s8(0x01010101, a1, sumq);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot - 16 * sumq), sum);
        } else if constexpr (QTYPE == 7) { // Q5_1 (24B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 24u;
            const float dw = ld_f16_f32(blk);
            const float mw = ld_f16_f32(blk + 2u);
            const uint32_t qh = ld_u32_u(blk + 4u);
            int dot = 0, sumq = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 8u + j * 4);
                const int a0 = __ldg(x4 + j);
                const int a1 = __ldg(x4 + j + 4);
                const uint32_t h0 = (((qh >> (4 * j + 0)) & 1u) << 4) |
                                    (((qh >> (4 * j + 1)) & 1u) << 12) |
                                    (((qh >> (4 * j + 2)) & 1u) << 20) |
                                    (((qh >> (4 * j + 3)) & 1u) << 28);
                const uint32_t h1 = (((qh >> (16 + 4 * j + 0)) & 1u) << 4) |
                                    (((qh >> (16 + 4 * j + 1)) & 1u) << 12) |
                                    (((qh >> (16 + 4 * j + 2)) & 1u) << 20) |
                                    (((qh >> (16 + 4 * j + 3)) & 1u) << 28);
                dot = dp4a_s8(static_cast<int>((raw & 0x0F0F0F0Fu) | h0), a0, dot);
                dot = dp4a_s8(static_cast<int>(((raw >> 4) & 0x0F0F0F0Fu) | h1), a1, dot);
                sumq = dp4a_s8(0x01010101, a0, sumq);
                sumq = dp4a_s8(0x01010101, a1, sumq);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), fmaf(mw * dx, static_cast<float>(sumq), sum));
        } else if constexpr (QTYPE == 10) { // Q2_K (84B / 256)
            const int sb = b >> 3;
            const int ib = b & 7;
            const int n = ib >> 2;
            const int sh = (ib & 3) * 2;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 84u;
            const float d = ld_f16_f32(blk + 80u);
            const float dmin = ld_f16_f32(blk + 82u);
            const uint8_t scb0 = __ldg(blk + 2 * ib + 0);
            const uint8_t scb1 = __ldg(blk + 2 * ib + 1);
            const uint8_t* qp = blk + 16u + 32 * n;
            int dot0 = 0, sum0 = 0, dot1 = 0, sum1 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const int a0 = __ldg(x4 + j);
                const int a1 = __ldg(x4 + j + 4);
                const uint32_t w0 = (ld_u32_u(qp + j * 4) >> sh) & 0x03030303u;
                const uint32_t w1 = (ld_u32_u(qp + 16 + j * 4) >> sh) & 0x03030303u;
                dot0 = dp4a_s8(static_cast<int>(w0), a0, dot0);
                sum0 = dp4a_s8(0x01010101, a0, sum0);
                dot1 = dp4a_s8(static_cast<int>(w1), a1, dot1);
                sum1 = dp4a_s8(0x01010101, a1, sum1);
            }
            const int d_term = static_cast<int>(scb0 & 0x0Fu) * dot0 + static_cast<int>(scb1 & 0x0Fu) * dot1;
            const int m_term = static_cast<int>(scb0 >> 4) * sum0 + static_cast<int>(scb1 >> 4) * sum1;
            sum = fmaf(dx, d * static_cast<float>(d_term) - dmin * static_cast<float>(m_term), sum);
        } else if constexpr (QTYPE == 11) { // Q3_K (110B / 256)
            const int sb = b >> 3;
            const int ib = b & 7;
            const int n = ib >> 2;
            const int s = ib & 3;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 110u;
            const float d_all = ld_f16_f32(blk + 108u);
            const int sc0 = decode_q3k_sc(blk, 8 * n + 2 * s + 0);
            const int sc1 = decode_q3k_sc(blk, 8 * n + 2 * s + 1);
            const int hm_bit = 4 * n + s;
            const int q_sh = 2 * s;
            int dot0 = 0, dot1 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t qsw0 = ld_u32_u(blk + 32u + 32 * n + j * 4);
                const uint32_t hmw0 = ld_u32_u(blk + j * 4);
                const uint32_t lo0 = (qsw0 >> q_sh) & 0x03030303u;
                const uint32_t hb0 = (hmw0 >> hm_bit) & 0x01010101u;
                const int qv0 = static_cast<int>(lo0 | (((~hb0) & 0x01010101u) * 0xFCu));
                dot0 = dp4a_s8(qv0, __ldg(x4 + j), dot0);

                const uint32_t qsw1 = ld_u32_u(blk + 32u + 32 * n + 16 + j * 4);
                const uint32_t hmw1 = ld_u32_u(blk + 16 + j * 4);
                const uint32_t lo1 = (qsw1 >> q_sh) & 0x03030303u;
                const uint32_t hb1 = (hmw1 >> hm_bit) & 0x01010101u;
                const int qv1 = static_cast<int>(lo1 | (((~hb1) & 0x01010101u) * 0xFCu));
                dot1 = dp4a_s8(qv1, __ldg(x4 + j + 4), dot1);
            }
            sum = fmaf(d_all * dx, static_cast<float>(sc0 * dot0 + sc1 * dot1), sum);
        } else if constexpr (QTYPE == 12 || QTYPE == 13) { // Q4_K (144B) / Q5_K (176B)
            constexpr bool IS_Q5K = (QTYPE == 13);
            constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
            const int sb = b >> 3;
            const int ib = b & 7;
            const int pair = ib >> 1;
            const int sh = 4 * (ib & 1);
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * kBlkBytes;
            const float d_all = ld_f16_f32(blk);
            const float m_all = ld_f16_f32(blk + 2u);
            uint8_t sc_u = 0, mn_u = 0;
            decode_k4_sc_mn(ib, blk + 4u, sc_u, mn_u);
            const float d_sub = d_all * static_cast<float>(sc_u);
            const float m_sub = m_all * static_cast<float>(mn_u);
            const uint8_t* qs = blk + (IS_Q5K ? 48u : 16u) + 32 * pair;
            int dot = 0, sumq = 0;
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint32_t wv = (ld_u32_u(qs + j * 4) >> sh) & 0x0F0F0F0Fu;
                if constexpr (IS_Q5K) {
                    wv |= ((ld_u32_u(blk + 16u + j * 4) >> ib) & 0x01010101u) << 4;
                }
                const int ax = __ldg(x4 + j);
                dot = dp4a_s8(static_cast<int>(wv), ax, dot);
                sumq = dp4a_s8(0x01010101, ax, sumq);
            }
            sum = fmaf(d_sub * dx, static_cast<float>(dot), fmaf(-m_sub * dx, static_cast<float>(sumq), sum));
        } else if constexpr (QTYPE == 14) { // Q6_K (210B / 256)
            const int sb = b >> 3;
            const int ib = b & 7;
            const int n = ib >> 2;
            const int q = ib & 3;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 210u;
            const float d_all = ld_f16_f32(blk + 208u);
            const int sc0 = static_cast<int>(static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + 0)));
            const int sc1 = static_cast<int>(static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + 1)));
            const uint8_t* ql = blk + 64 * n + 32 * (q & 1);
            const uint8_t* qh = blk + 128 + 32 * n;
            const int lo_sh = (q < 2) ? 0 : 4;
            const int hi_sh = 2 * q;
            int dot0 = 0, dot1 = 0;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint32_t u0 = ((ld_u32_u(ql + j * 4) >> lo_sh) & 0x0F0F0F0Fu) |
                                    (((ld_u32_u(qh + j * 4) >> hi_sh) & 0x03030303u) << 4);
                const uint32_t u1 = ((ld_u32_u(ql + 16 + j * 4) >> lo_sh) & 0x0F0F0F0Fu) |
                                    (((ld_u32_u(qh + 16 + j * 4) >> hi_sh) & 0x03030303u) << 4);
                dot0 = dp4a_s8(static_cast<int>(bias32_bytes(u0)), __ldg(x4 + j), dot0);
                dot1 = dp4a_s8(static_cast<int>(bias32_bytes(u1)), __ldg(x4 + j + 4), dot1);
            }
            sum = fmaf(d_all * dx, static_cast<float>(sc0 * dot0 + sc1 * dot1), sum);
        } else if constexpr (QTYPE == 20) { // IQ4_NL (18B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 18u;
            const float dw = ld_f16_f32(blk);
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 2u + j * 4);
                dot = dp4a_s8(static_cast<int>(unpack_iq4nl_4(raw, false)), __ldg(x4 + j), dot);
                dot = dp4a_s8(static_cast<int>(unpack_iq4nl_4(raw, true)), __ldg(x4 + j + 4), dot);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 23) { // IQ4_XS (136B / 256)
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 136u;
            const float d = ld_f16_f32(blk);
            const uint16_t sh = ld_u16_u(blk + 2u);
            const uint8_t sl_b = __ldg(blk + 4u + (ib >> 1));
            const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qp = blk + 8u + ib * 16;
            int dot = 0;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(qp + j * 4);
                dot = dp4a_s8(static_cast<int>(unpack_iq4nl_4(raw, false)), __ldg(x4 + j), dot);
                dot = dp4a_s8(static_cast<int>(unpack_iq4nl_4(raw, true)), __ldg(x4 + j + 4), dot);
            }
            sum = fmaf(dl * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 21) { // IQ3_S (110B / 256)
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 110u;
            const float d = ld_f16_f32(blk);
            const uint8_t qh = __ldg(blk + 66u + ib);
            const uint8_t scb = __ldg(blk + 106u + (ib >> 1));
            const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
            const float db = d * (1.0f + 2.0f * static_cast<float>(sc4));
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint32_t i0 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 8 + 2 * l)) |
                                    (((static_cast<uint32_t>(qh) >> (2 * l)) & 1u) << 8);
                const uint32_t i1 = static_cast<uint32_t>(__ldg(blk + 2u + ib * 8 + 2 * l + 1)) |
                                    (((static_cast<uint32_t>(qh) >> (2 * l + 1)) & 1u) << 8);
                const uint8_t sbyte = __ldg(blk + 74u + ib * 4 + l);
                dot = dp4a_s8(static_cast<int>(apply_sign4(iq::c_iq3s_grid[i0], sbyte & 0x0Fu)), __ldg(x4 + 2 * l), dot);
                dot = dp4a_s8(static_cast<int>(apply_sign4(iq::c_iq3s_grid[i1], sbyte >> 4)), __ldg(x4 + 2 * l + 1), dot);
            }
            sum = fmaf(db * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 39) { // MXFP4 (17B / 32)
            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 17u;
            const float dw = e8m0_half_dev(__ldg(blk));
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = ld_u32_u(blk + 1u + j * 4);
                dot = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(raw, false)), __ldg(x4 + j), dot);
                dot = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(raw, true)), __ldg(x4 + j + 4), dot);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 40) { // NVFP4 (36B / 64)
            const int b64 = b >> 1;
            const int half32 = b & 1;
            const uint8_t* blk = rsrc + static_cast<size_t>(b64) * 36u;
            const int s0 = half32 * 2;
            const int s1 = s0 + 1;
            const float d0 = ue4m3_half_dev(__ldg(blk + s0));
            const float d1 = ue4m3_half_dev(__ldg(blk + s1));
            const uint32_t r00 = ld_u32_u(blk + 4u + s0 * 8 + 0);
            const uint32_t r01 = ld_u32_u(blk + 4u + s0 * 8 + 4);
            const uint32_t r10 = ld_u32_u(blk + 4u + s1 * 8 + 0);
            const uint32_t r11 = ld_u32_u(blk + 4u + s1 * 8 + 4);
            int dot0 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r00, false)), __ldg(x4 + 0), 0);
            dot0 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r01, false)), __ldg(x4 + 1), dot0);
            dot0 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r00, true)),  __ldg(x4 + 2), dot0);
            dot0 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r01, true)),  __ldg(x4 + 3), dot0);
            int dot1 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r10, false)), __ldg(x4 + 4), 0);
            dot1 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r11, false)), __ldg(x4 + 5), dot1);
            dot1 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r10, true)),  __ldg(x4 + 6), dot1);
            dot1 = dp4a_s8(static_cast<int>(unpack_e2m1x2_4(r11, true)),  __ldg(x4 + 7), dot1);
            sum = fmaf(d0 * dx, static_cast<float>(dot0), fmaf(d1 * dx, static_cast<float>(dot1), sum));
        } else if constexpr (QTYPE == 42) { // Q2_0 (18B / 64)
            const int b64 = b >> 1;
            const int half32 = b & 1;
            const uint8_t* blk = rsrc + static_cast<size_t>(b64) * 18u;
            const float dw = ld_f16_f32(blk);
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int j = 0; j < 8; ++j) {
                const uint8_t qb = __ldg(blk + 2u + half32 * 8 + j);
                dot = dp4a_s8(static_cast<int>(unpack_q2_0_4(qb)), __ldg(x4 + j), dot);
            }
            sum = fmaf(dw * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 16) { // IQ2_XXS
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 66u;
            const float d = ld_f16_f32(blk);
            const uint32_t aux0 = ld_u32_u(blk + 2u + ib * 8);
            const uint32_t aux1 = ld_u32_u(blk + 6u + ib * 8);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t s = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                dot = dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g), s & 0x0Fu)), __ldg(x4 + 2 * l), dot);
                dot = dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g >> 32), s >> 4)), __ldg(x4 + 2 * l + 1), dot);
            }
            sum = fmaf(db * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 17) { // IQ2_XS
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 74u;
            const float d = ld_f16_f32(blk);
            const uint8_t scb = __ldg(blk + 66u + ib);
            const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            int dot0 = 0, dot1 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint16_t q16 = ld_u16_u(blk + 2u + (ib * 4 + l) * 2);
                const uint64_t g = iq::c_iq2xs_grid[q16 & 511u];
                const uint8_t s = iq::c_ksigns_iq2xs[q16 >> 9];
                const int v = dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g >> 32), s >> 4)), __ldg(x4 + 2 * l + 1),
                                      dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g), s & 0x0Fu)), __ldg(x4 + 2 * l), 0));
                if (l < 2) dot0 += v; else dot1 += v;
            }
            sum = fmaf(db0 * dx, static_cast<float>(dot0), fmaf(db1 * dx, static_cast<float>(dot1), sum));
        } else if constexpr (QTYPE == 22) { // IQ2_S
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 82u;
            const float d = ld_f16_f32(blk);
            const uint8_t qh = __ldg(blk + 66u + ib);
            const uint8_t scb = __ldg(blk + 74u + ib);
            const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            int dot0 = 0, dot1 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l)) |
                                     (((static_cast<uint32_t>(qh) >> (2 * l)) & 3u) << 8);
                const uint64_t g = iq::c_iq2s_grid[idx];
                const uint8_t s = __ldg(blk + 34u + ib * 4 + l);
                const int v = dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g >> 32), s >> 4)), __ldg(x4 + 2 * l + 1),
                                      dp4a_s8(static_cast<int>(apply_sign4(static_cast<uint32_t>(g), s & 0x0Fu)), __ldg(x4 + 2 * l), 0));
                if (l < 2) dot0 += v; else dot1 += v;
            }
            sum = fmaf(db0 * dx, static_cast<float>(dot0), fmaf(db1 * dx, static_cast<float>(dot1), sum));
        } else if constexpr (QTYPE == 18) { // IQ3_XXS
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 98u;
            const float d = ld_f16_f32(blk);
            const uint32_t aux1 = ld_u32_u(blk + 66u + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
            int dot = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(blk + 2u + ib * 8 + 2 * l)];
                const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(blk + 2u + ib * 8 + 2 * l + 1)];
                const uint8_t s = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                dot = dp4a_s8(static_cast<int>(apply_sign4(g0, s & 0x0Fu)), __ldg(x4 + 2 * l), dot);
                dot = dp4a_s8(static_cast<int>(apply_sign4(g1, s >> 4)), __ldg(x4 + 2 * l + 1), dot);
            }
            sum = fmaf(db * dx, static_cast<float>(dot), sum);
        } else if constexpr (QTYPE == 19) { // IQ1_S
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 50u;
            const float d = ld_f16_f32(blk);
            const uint16_t qhv = ld_u16_u(blk + 34u + ib * 2);
            const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
            const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
            int dot = 0, sumq = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l)) |
                                      (((static_cast<uint32_t>(qhv) >> (3 * l)) & 7u) << 8);
                const uint64_t gp = iq::c_iq1s_grid[gidx];
                const int a0 = __ldg(x4 + 2 * l);
                const int a1 = __ldg(x4 + 2 * l + 1);
                dot = dp4a_s8(static_cast<int>(static_cast<uint32_t>(gp)), a0, dot);
                dot = dp4a_s8(static_cast<int>(static_cast<uint32_t>(gp >> 32)), a1, dot);
                sumq = dp4a_s8(0x01010101, a0, sumq);
                sumq = dp4a_s8(0x01010101, a1, sumq);
            }
            sum = fmaf(dl * dx, static_cast<float>(dot) + delta * static_cast<float>(sumq), sum);
        } else if constexpr (QTYPE == 29) { // IQ1_M
            const int sb = b >> 3;
            const int ib = b & 7;
            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 56u;
            const uint16_t sc0 = ld_u16_u(blk + 48u);
            const uint16_t sc1 = ld_u16_u(blk + 50u);
            const uint16_t sc2 = ld_u16_u(blk + 52u);
            const uint16_t sc3 = ld_u16_u(blk + 54u);
            const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                             ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = __half2float(__ushort_as_half(scale_u16));
            const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const uint16_t sc_ib = static_cast<uint16_t>(sc_pair >> (6 * (ib & 1)));
            const float dl0 = d * static_cast<float>(2 * (sc_ib & 7u) + 1);
            const float dl1 = d * static_cast<float>(2 * ((sc_ib >> 3) & 7u) + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int l = 0; l < 4; ++l) {
                const int hf = l >> 1;
                const uint8_t qhb = __ldg(blk + 32u + 2 * ib + hf);
                const uint32_t gidx = static_cast<uint32_t>(__ldg(blk + 4 * ib + l)) |
                                      ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
                const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                const uint64_t gp = iq::c_iq1s_grid[gidx];
                const int a0 = __ldg(x4 + 2 * l);
                const int a1 = __ldg(x4 + 2 * l + 1);
                int dot = dp4a_s8(static_cast<int>(static_cast<uint32_t>(gp)), a0, 0);
                dot = dp4a_s8(static_cast<int>(static_cast<uint32_t>(gp >> 32)), a1, dot);
                int sumq = dp4a_s8(0x01010101, a0, 0);
                sumq = dp4a_s8(0x01010101, a1, sumq);
                sum = fmaf((hf ? dl1 : dl0) * dx, static_cast<float>(dot) + delta * static_cast<float>(sumq), sum);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if constexpr (QTYPE == 40) sum *= nvfp4_scale;
    return sum;
}

template <int QTYPE>
__global__ void __launch_bounds__(32) k_bp_eval_seed(
    const uint8_t* __restrict__ raw_w, size_t row_bytes, float nvfp4_scale,
    const Q81Block* __restrict__ xq, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + static_cast<size_t>(t) * static_cast<size_t>(nb32);
    const float val = exact_dot_row_warp<QTYPE>(raw_w, row_bytes, nvfp4_scale, row, xt, nb32, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

template <int QTYPE>
__global__ void __launch_bounds__(128, 1) k_bp_stage2_tiles(
    const uint8_t* __restrict__ raw_w, size_t row_bytes, float nvfp4_scale,
    const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
#if GLIMMER_BPHEAD_SM80
    const int t = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_warps = static_cast<int>(gridDim.x) * 4;

    const float final_lo = ordered_to_float(d_max_lo[t]);
    const float* th = d_tile_hi + static_cast<size_t>(t) * static_cast<size_t>(n_tiles);
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + static_cast<size_t>(t) * static_cast<size_t>(nb32);

    unsigned long long best = 0ull;
#pragma unroll 1
    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (th[tile] < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
#pragma unroll 1
        for (int row = r0; row < r_end; ++row) {
            const float val = exact_dot_row_warp<QTYPE>(raw_w, row_bytes, nvfp4_scale, row, xt, nb32, lane);
            if (lane == 0 && isfinite(val)) {
                const unsigned long long cand = pack_val_row(val, row);
                if (cand > best) best = cand;
            }
        }
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
#else
    (void)raw_w; (void)row_bytes; (void)nvfp4_scale; (void)xq; (void)n_in; (void)n_out;
    (void)n_tiles; (void)d_max_lo; (void)d_tile_hi; (void)d_best;
#endif
}

__global__ void __launch_bounds__(64) k_bp_extract_ids(
    const unsigned long long* __restrict__ d_best, int T, int n_out, int32_t* __restrict__ out_ids) {
    const int t = static_cast<int>(threadIdx.x);
    if (t < T) {
        const unsigned long long pk = d_best[t];
        const int32_t row = (pk != 0ull)
            ? static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFull))
            : 0;
        out_ids[t] = (row >= 0 && row < n_out) ? row : 0;
    }
}

// ---- Fused DFlash-2 Draft Top-16 Fast Scorer (4-bit hi_tiled INT8 TC + ballot-gated Top-16) ----

template <int MAX_NTILES>
__global__ void __launch_bounds__(128, 4) k_bp_draft_topk16_s1(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled,
    const Q81Block* __restrict__ xq, int n_in, int n_out, int T,
    float logit_scale, float logit_softcap,
    Cand* __restrict__ part_cands, uint8_t* __restrict__ part_cnt) {
#if GLIMMER_BPHEAD_SM80
    constexpr int kWarps = 4;
    constexpr int kMaxT = MAX_NTILES * 8;
    const int split = static_cast<int>(blockIdx.x);
    const int n_tiles = (n_out + 15) >> 4;
    const int tiles_per_split = (n_tiles + kDraftSplits - 1) / kDraftSplits;
    const int tile_beg = split * tiles_per_split;
    const int tile_end = min(n_tiles, tile_beg + tiles_per_split);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;

    // Bank-conflict-free split layout: thread (g, tig) reads bank (g*4 + tig) = lane (1-way!).
    __shared__ alignas(16) uint32_t s_xq_lo[8][kMaxT][4];
    __shared__ alignas(16) uint32_t s_xq_hi[8][kMaxT][4];
    __shared__ float s_dx[8][kMaxT];
    __shared__ Cand s_cand[kWarps][kMaxT][16];
    __shared__ uint8_t s_cnt[kWarps][kMaxT];
    __shared__ float s_thresh[kWarps][kMaxT];
    __shared__ int32_t s_last_id[kWarps][kMaxT];

    for (int idx = tid; idx < kWarps * kMaxT * 16; idx += 128) {
        const int w = idx / (kMaxT * 16);
        const int rem = idx - w * (kMaxT * 16);
        const int t = rem >> 4;
        const int k = rem & 15;
        s_cand[w][t][k] = {neg_inf_f32(), 0};
    }
    for (int idx = tid; idx < kWarps * kMaxT; idx += 128) {
        const int w = idx / kMaxT;
        const int t = idx - w * kMaxT;
        s_cnt[w][t] = 0u;
        s_thresh[w][t] = neg_inf_f32();
        s_last_id[w][t] = 0x7FFFFFFF;
    }
    __syncthreads();

    auto insert_warp_cand = [&](int tc, float cv, int32_t ci) {
        Cand* wc = s_cand[warp][tc];
        const int cur_n = static_cast<int>(s_cnt[warp][tc]);
        int pos = cur_n;
        if (cur_n < 16) {
            s_cnt[warp][tc] = static_cast<uint8_t>(cur_n + 1);
        } else {
            pos = 16;
        }
        while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
            if (pos < 16) wc[pos] = wc[pos - 1];
            --pos;
        }
        if (pos < 16) wc[pos] = {cv, ci};
        if (s_cnt[warp][tc] == 16u) {
            s_thresh[warp][tc] = wc[15].score;
            s_last_id[warp][tc] = wc[15].id;
        }
    };

    for (int tile_base = tile_beg; tile_base < tile_end; tile_base += kWarps) {
        const int tile = tile_base + warp;
        const bool tile_ok = (tile < tile_end);
        const int safe_tile = tile_ok ? tile : 0;

        float acc[MAX_NTILES][4];
#pragma unroll
        for (int nt = 0; nt < MAX_NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        const uint2* hi2_base = hi_tiled + static_cast<size_t>(safe_tile) * nb32 * 32u + lane;
        const uint16_t* dt_base = d_tiled + static_cast<size_t>(safe_tile) * nb32 * 16u;

        for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
            const int b_lim = min(8, nb32 - k_blk0);
            for (int idx = tid; idx < kMaxT * 8; idx += 128) {
                const int t = idx >> 3;
                const int b = idx & 7;
                uint4* dst_lo = reinterpret_cast<uint4*>(s_xq_lo[b][t]);
                uint4* dst_hi = reinterpret_cast<uint4*>(s_xq_hi[b][t]);
                if (t < T && b < b_lim) {
                    const Q81Block& blk = xq[static_cast<size_t>(t) * nb32 + (k_blk0 + b)];
                    s_dx[b][t] = __low2float(__ldg(&blk.ds));
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    *dst_lo = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                    *dst_hi = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
                } else {
                    s_dx[b][t] = 0.0f;
                    *dst_lo = make_uint4(0u, 0u, 0u, 0u);
                    *dst_hi = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (tile_ok) {
                auto run_b = [&](int b) {
                    const uint2 pk = __ldg(hi2_base + static_cast<size_t>(k_blk0 + b) * 32u);
                    const uint32_t a0 = unpack_s4x4_from_u32<0x1100u>(pk.x);
                    const uint32_t a1 = unpack_s4x4_from_u32<0x3322u>(pk.x);
                    const uint32_t a2 = unpack_s4x4_from_u32<0x1100u>(pk.y);
                    const uint32_t a3 = unpack_s4x4_from_u32<0x3322u>(pk.y);
                    const uint16_t* db = dt_base + static_cast<size_t>(k_blk0 + b) * 16u;
                    const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));

#pragma unroll
                    for (int nt = 0; nt < MAX_NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = s_xq_lo[b][tg][tig];
                        const uint32_t b1 = s_xq_hi[b][tg][tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        const float sx0 = s_dx[b][t0];
                        const float sx1 = s_dx[b][t1];
                        acc[nt][0] = fmaf(dw0 * sx0, i32_to_f32_fast(d[0]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * sx1, i32_to_f32_fast(d[1]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * sx0, i32_to_f32_fast(d[2]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * sx1, i32_to_f32_fast(d[3]), acc[nt][3]);
                    }
                };
                if (b_lim == 8) {
#pragma unroll
                    for (int b = 0; b < 8; ++b) run_b(b);
                } else {
                    for (int b = 0; b < b_lim; ++b) run_b(b);
                }
            }
            __syncthreads();
        }

        if (tile_ok) {
            const int32_t r0 = (tile << 4) + g;
            const int32_t r1 = r0 + 8;
            const bool v0 = (r0 < n_out);
            const bool v1 = (r1 < n_out);
#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const int ts[2] = {t0, t1};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tc = ts[c];
                    const bool active = (tc < T);
                    const float sc0 = (active && v0) ? logit_epilogue(acc[nt][c], logit_scale, logit_softcap) : neg_inf_f32();
                    const float sc1 = (active && v1) ? logit_epilogue(acc[nt][2 + c], logit_scale, logit_softcap) : neg_inf_f32();
                    const uint8_t cur_cnt = active ? s_cnt[warp][tc] : 16u;
                    const float cur_th = active ? s_thresh[warp][tc] : neg_inf_f32();
                    const int32_t cur_lid = active ? s_last_id[warp][tc] : 0;

                    const bool h0 = active && v0 && !isnan(sc0) &&
                                    (cur_cnt < 16u || sc0 > cur_th || (sc0 == cur_th && r0 < cur_lid));
                    const bool h1 = active && v1 && !isnan(sc1) &&
                                    (cur_cnt < 16u || sc1 > cur_th || (sc1 == cur_th && r1 < cur_lid));
                    unsigned int mask = __ballot_sync(0xffffffffu, h0 || h1);
                    while (mask) {
                        const int src = __ffs(mask) - 1;
                        mask &= mask - 1u;
                        const int src_tc = __shfl_sync(0xffffffffu, tc, src);
                        const int src_h0 = __shfl_sync(0xffffffffu, h0 ? 1 : 0, src);
                        const int src_h1 = __shfl_sync(0xffffffffu, h1 ? 1 : 0, src);
                        const float src_sc0 = __shfl_sync(0xffffffffu, sc0, src);
                        const float src_sc1 = __shfl_sync(0xffffffffu, sc1, src);
                        const int32_t src_r0 = __shfl_sync(0xffffffffu, r0, src);
                        const int32_t src_r1 = __shfl_sync(0xffffffffu, r1, src);
                        if (lane == 0) {
                            if (src_h0) {
                                const uint8_t ncur = s_cnt[warp][src_tc];
                                const float th = s_thresh[warp][src_tc];
                                const int32_t lid = s_last_id[warp][src_tc];
                                if (ncur < 16u || src_sc0 > th || (src_sc0 == th && src_r0 < lid)) {
                                    insert_warp_cand(src_tc, src_sc0, src_r0);
                                }
                            }
                            if (src_h1) {
                                const uint8_t ncur = s_cnt[warp][src_tc];
                                const float th = s_thresh[warp][src_tc];
                                const int32_t lid = s_last_id[warp][src_tc];
                                if (ncur < 16u || src_sc1 > th || (src_sc1 == th && src_r1 < lid)) {
                                    insert_warp_cand(src_tc, src_sc1, src_r1);
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        }
    }
    __syncthreads();

    // Merge 4 per-warp sorted Top-16 lists per token into part_cands[(tc * kDraftSplits + split) * 16 + 0..15].
    for (int tc = warp; tc < T; tc += kWarps) {
        const int my_cnt = (lane < kWarps) ? static_cast<int>(s_cnt[lane][tc]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < kWarps) && (ptr < my_cnt);
        Cand cur = cur_valid ? s_cand[lane][tc][0] : Cand{neg_inf_f32(), 0};
        Cand* dst = part_cands + (static_cast<size_t>(tc) * kDraftSplits + split) * 16u;
        uint8_t merged = 0u;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int32_t bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                if (bval) {
                    dst[k] = {bv, bi};
                    ++merged;
                } else {
                    dst[k] = {neg_inf_f32(), 0};
                }
            }
            const int win_w = __shfl_sync(0xffffffffu, bw, 0);
            const int win_ok = __shfl_sync(0xffffffffu, bval, 0);
            if (win_ok && cur_valid && lane == win_w) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? s_cand[lane][tc][ptr] : Cand{neg_inf_f32(), 0};
            }
        }
        if (lane == 0) part_cnt[static_cast<size_t>(tc) * kDraftSplits + split] = merged;
    }
#else
    (void)hi_tiled; (void)d_tiled; (void)xq; (void)n_in; (void)n_out; (void)T;
    (void)logit_scale; (void)logit_softcap; (void)part_cands; (void)part_cnt;
#endif
}

// Stage 2: 256-way parallel merge of sorted split Top-16 lists into final [T, 16] candidates.
// Grid: (T), Block: 256 (1 thread per split). 0 register spills.
template <typename CntT>
__global__ void __launch_bounds__(256) k_bp_draft_topk16_s2(
    const Cand* __restrict__ part_cands, const uint8_t* __restrict__ part_cnt,
    Cand* __restrict__ out_cands, CntT* __restrict__ out_cnt, int n_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const Cand* my_list = part_cands + (static_cast<size_t>(row) * kDraftSplits + tid) * 16u;
    const int my_cnt = static_cast<int>(part_cnt[static_cast<size_t>(row) * kDraftSplits + tid]);
    int ptr = 0;
    bool cur_valid = (ptr < my_cnt);
    Cand cur = cur_valid ? my_list[0] : Cand{neg_inf_f32(), 0};

    __shared__ int s_wval[8];
    __shared__ float s_wscore[8];
    __shared__ int32_t s_wid[8];
    __shared__ int s_wsrc[8];
    __shared__ int s_win_tid;
    __shared__ int s_win_ok;

    int valid_n = 0;
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        int bval = cur_valid ? 1 : 0;
        float bv = cur.score;
        int32_t bi = cur.id;
        int bs = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                bval = oval; bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) {
            s_wval[warp] = bval;
            s_wscore[warp] = bv;
            s_wid[warp] = bi;
            s_wsrc[warp] = bs;
        }
        __syncthreads();
        if (warp == 0) {
            int gv = (lane < 8) ? s_wval[lane] : 0;
            float gs = (lane < 8) ? s_wscore[lane] : neg_inf_f32();
            int32_t gi = (lane < 8) ? s_wid[lane] : 0;
            int gt = (lane < 8) ? s_wsrc[lane] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const float os = __shfl_xor_sync(0xffffffffu, gs, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                const int ot = __shfl_xor_sync(0xffffffffu, gt, off);
                if (ov && (!gv || os > gs || (os == gs && oi < gi))) {
                    gv = ov; gs = os; gi = oi; gt = ot;
                }
            }
            if (lane == 0) {
                const bool ok = (gv != 0 && gi >= 0 && gi < n_out && !isnan(gs));
                out_cands[static_cast<size_t>(row) * 16u + k] = ok ? Cand{gs, gi} : Cand{neg_inf_f32(), 0};
                if (ok) ++valid_n;
                s_win_ok = gv;
                s_win_tid = gt;
            }
        }
        __syncthreads();
        if (s_win_ok && cur_valid && tid == s_win_tid) {
            ++ptr;
            cur_valid = (ptr < my_cnt);
            cur = cur_valid ? my_list[ptr] : Cand{neg_inf_f32(), 0};
        }
    }
    if (tid == 0 && out_cnt != nullptr) {
        out_cnt[row] = static_cast<CntT>(valid_n);
    }
}

#undef GLIMMER_BPHEAD_SM80

} // namespace detail

class BitplaneHead {
public:
    BitplaneHead() = default;
    ~BitplaneHead() { reset(); }
    BitplaneHead(const BitplaneHead&) = delete;
    BitplaneHead& operator=(const BitplaneHead&) = delete;

    static size_t estimate_bytes(int n_in, int n_out) noexcept {
        if (n_in <= 0 || n_out <= 0 || (n_in & 31) != 0) return 0u;
        const size_t n_tiles = static_cast<size_t>((n_out + 15) >> 4);
        const size_t nb32 = static_cast<size_t>(n_in >> 5);
        size_t total = 0u;
        total += n_tiles * nb32 * 32u * sizeof(uint2);                       // hi_tiled
        total += n_tiles * nb32 * 16u * sizeof(uint16_t);                    // d_tiled
        total += static_cast<size_t>(n_out) * kRhoGroups * sizeof(uint16_t); // rho_sb
        total += static_cast<size_t>(kMaxT) * sizeof(float);                 // d_x_norm
        total += static_cast<size_t>(kMaxT) * kRhoGroups * sizeof(float);    // d_x_norm_sb
        total += static_cast<size_t>(kMaxT) * sizeof(int32_t);               // d_max_lo
        total += static_cast<size_t>(kMaxT) * n_tiles * sizeof(float);       // d_tile_hi
        total += static_cast<size_t>(kMaxT) * sizeof(unsigned long long);    // d_seed_best
        total += static_cast<size_t>(kMaxT) * sizeof(unsigned long long);    // d_best
        total += static_cast<size_t>(kMaxT) * nb32 * sizeof(Q81Block);       // d_x_q8_1 fallback
        total += static_cast<size_t>(kMaxDraftT) * kDraftSplits * 16u * sizeof(Cand);    // d_topk_part
        total += static_cast<size_t>(kMaxDraftT) * kDraftSplits * sizeof(uint8_t);       // d_topk_cnt
        return total;
    }

    void reset() {
        if (dev_ >= 0 && any_alloc_) {
            int prev = 0;
            const bool switched = (cudaGetDevice(&prev) == cudaSuccess && prev != dev_);
            if (switched) (void)cudaSetDevice(dev_);
            if (hi_tiled_ && !shared_) cudaFree(hi_tiled_);
            if (d_tiled_ && !shared_)  cudaFree(d_tiled_);
            if (rho_sb_ && !shared_)   cudaFree(rho_sb_);
            if (d_x_norm_)    cudaFree(d_x_norm_);
            if (d_x_norm_sb_) cudaFree(d_x_norm_sb_);
            if (d_max_lo_)    cudaFree(d_max_lo_);
            if (d_tile_hi_)   cudaFree(d_tile_hi_);
            if (d_seed_best_) cudaFree(d_seed_best_);
            if (d_best_)      cudaFree(d_best_);
            if (d_x_q8_1_)    cudaFree(d_x_q8_1_);
            if (d_topk_part_) cudaFree(d_topk_part_);
            if (d_topk_cnt_)  cudaFree(d_topk_cnt_);
            if (switched) (void)cudaSetDevice(prev);
        }
        hi_tiled_ = nullptr;
        d_tiled_ = nullptr;
        rho_sb_ = nullptr;
        d_x_norm_ = nullptr;
        d_x_norm_sb_ = nullptr;
        d_max_lo_ = nullptr;
        d_tile_hi_ = nullptr;
        d_seed_best_ = nullptr;
        d_best_ = nullptr;
        d_x_q8_1_ = nullptr;
        d_topk_part_ = nullptr;
        d_topk_cnt_ = nullptr;
        qtype_ = 0;
        n_in_ = 0;
        n_out_ = 0;
        n_tiles_ = 0;
        nb32_ = 0;
        nvfp4_scale_ = 1.0f;
        total_bytes_ = 0u;
        dev_ = -1;
        any_alloc_ = false;
        ready_ = false;
        shared_ = false;
    }

    bool build(int qtype, const void* d_raw_w, int n_in, int n_out,
               float nvfp4_scale = 1.0f,
               size_t min_headroom_bytes = (1536ull << 20),
               cudaStream_t stream = nullptr) {
        reset();
        if (!d_raw_w || !supports_qtype(qtype) || n_in < 256 || (n_in & 31) != 0 || n_out <= 0) return false;
        const size_t rb = detail::qtype_row_bytes(qtype, n_in);
        if (rb == 0u) return false;

        int dev = 0;
        int sm_maj = 0, sm_min = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sm_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sm_min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (!available(sm_maj, sm_min)) return false;

        const size_t need_bytes = estimate_bytes(n_in, n_out);
        size_t free_b = 0u, total_b = 0u;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_b < need_bytes + min_headroom_bytes) {
            return false;
        }

        dev_ = dev;
        any_alloc_ = true;
        qtype_ = qtype;
        n_in_ = n_in;
        n_out_ = n_out;
        n_tiles_ = (n_out + 15) >> 4;
        nb32_ = n_in >> 5;
        nvfp4_scale_ = (qtype == 40) ? nvfp4_scale : 1.0f;

        const size_t hi_bytes = static_cast<size_t>(n_tiles_) * nb32_ * 32u * sizeof(uint2);
        const size_t d_bytes  = static_cast<size_t>(n_tiles_) * nb32_ * 16u * sizeof(uint16_t);
        const size_t rho_bytes = static_cast<size_t>(n_out_) * kRhoGroups * sizeof(uint16_t);

        const bool alloc_ok =
            cudaMalloc(&hi_tiled_, hi_bytes) == cudaSuccess &&
            cudaMalloc(&d_tiled_, d_bytes) == cudaSuccess &&
            cudaMalloc(&rho_sb_, rho_bytes) == cudaSuccess &&
            cudaMalloc(&d_x_norm_, static_cast<size_t>(kMaxT) * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_x_norm_sb_, static_cast<size_t>(kMaxT) * kRhoGroups * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_max_lo_, static_cast<size_t>(kMaxT) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_tile_hi_, static_cast<size_t>(kMaxT) * n_tiles_ * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_seed_best_, static_cast<size_t>(kMaxT) * sizeof(unsigned long long)) == cudaSuccess &&
            cudaMalloc(&d_best_, static_cast<size_t>(kMaxT) * sizeof(unsigned long long)) == cudaSuccess &&
            cudaMalloc(&d_x_q8_1_, static_cast<size_t>(kMaxT) * nb32_ * sizeof(Q81Block)) == cudaSuccess &&
            cudaMalloc(&d_topk_part_, static_cast<size_t>(kMaxDraftT) * kDraftSplits * 16u * sizeof(Cand)) == cudaSuccess &&
            cudaMalloc(&d_topk_cnt_, static_cast<size_t>(kMaxDraftT) * kDraftSplits * sizeof(uint8_t)) == cudaSuccess;

        if (!alloc_ok) {
            (void)cudaGetLastError();
            reset();
            return false;
        }

        const unsigned grid = static_cast<unsigned>((n_tiles_ + 7) / 8);
        const uint8_t* src = static_cast<const uint8_t*>(d_raw_w);

#define GLIMMER_BP_REPACK_CASE(QT) \
    case QT: \
        detail::k_bp_repack_universal<QT><<<grid, 256, 0, stream>>>( \
            src, rb, nvfp4_scale_, hi_tiled_, d_tiled_, rho_sb_, n_in_, n_out_); \
        break

        switch (qtype) {
            GLIMMER_BP_REPACK_CASE(2);
            GLIMMER_BP_REPACK_CASE(3);
            GLIMMER_BP_REPACK_CASE(6);
            GLIMMER_BP_REPACK_CASE(7);
            GLIMMER_BP_REPACK_CASE(8);
            GLIMMER_BP_REPACK_CASE(10);
            GLIMMER_BP_REPACK_CASE(11);
            GLIMMER_BP_REPACK_CASE(12);
            GLIMMER_BP_REPACK_CASE(13);
            GLIMMER_BP_REPACK_CASE(14);
            GLIMMER_BP_REPACK_CASE(16);
            GLIMMER_BP_REPACK_CASE(17);
            GLIMMER_BP_REPACK_CASE(18);
            GLIMMER_BP_REPACK_CASE(19);
            GLIMMER_BP_REPACK_CASE(20);
            GLIMMER_BP_REPACK_CASE(21);
            GLIMMER_BP_REPACK_CASE(22);
            GLIMMER_BP_REPACK_CASE(23);
            GLIMMER_BP_REPACK_CASE(29);
            GLIMMER_BP_REPACK_CASE(39);
            GLIMMER_BP_REPACK_CASE(40);
            GLIMMER_BP_REPACK_CASE(42);
            default:
                reset();
                return false;
        }
#undef GLIMMER_BP_REPACK_CASE

        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            reset();
            return false;
        }

        total_bytes_ = need_bytes;
        ready_ = true;
        return true;
    }

    // The planes of `o` (which must outlive this one) with work buffers of its own: for a second engine on the same weights.
    bool share(const BitplaneHead& o) {
        reset();
        if (!o.ready_ || cudaSetDevice(o.dev_) != cudaSuccess) return false;
        dev_ = o.dev_;
        any_alloc_ = true;
        shared_ = true;
        qtype_ = o.qtype_;
        n_in_ = o.n_in_;
        n_out_ = o.n_out_;
        n_tiles_ = o.n_tiles_;
        nb32_ = o.nb32_;
        nvfp4_scale_ = o.nvfp4_scale_;
        hi_tiled_ = o.hi_tiled_;
        d_tiled_ = o.d_tiled_;
        rho_sb_ = o.rho_sb_;
        auto get = [&](auto*& p, size_t n) {
            total_bytes_ += n * sizeof(*p);
            return cudaMalloc(&p, n * sizeof(*p)) == cudaSuccess;
        };
        const size_t t = static_cast<size_t>(kMaxT);
        const bool ok = get(d_x_norm_, t) && get(d_x_norm_sb_, t * kRhoGroups) && get(d_max_lo_, t) &&
                        get(d_tile_hi_, t * n_tiles_) && get(d_seed_best_, t) && get(d_best_, t) && get(d_x_q8_1_, t * nb32_) &&
                        get(d_topk_part_, static_cast<size_t>(kMaxDraftT) * kDraftSplits * 16u) &&
                        get(d_topk_cnt_, static_cast<size_t>(kMaxDraftT) * kDraftSplits);
        if (!ok) {
            (void)cudaGetLastError();
            reset();
            return false;
        }
        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }
    size_t bytes() const noexcept { return total_bytes_; }
    int qtype() const noexcept { return qtype_; }
    int n_in() const noexcept { return n_in_; }
    int n_out() const noexcept { return n_out_; }

    // 100.000% Exact 2-Stage Greedy Argmax for T = 1..64+ (CUDA Graph capturable!).
    bool exact_argmax(const void* raw_w, int raw_qtype, float raw_nvfp4_scale,
                      const float* x_f32, const void* x_q8_1, int T,
                      int32_t* d_out_ids, cudaStream_t stream) const {
        if (!ready_ || !raw_w || !d_out_ids || T < 1) return false;
        if (raw_qtype != qtype_) return false;
        if (raw_qtype == 40 && std::fabs(raw_nvfp4_scale - nvfp4_scale_) > 1e-6f) return false;
        if (!x_q8_1 && !x_f32) return false;

        if (T > kMaxT) {
            const size_t q8_row_bytes = static_cast<size_t>(nb32_) * sizeof(Q81Block);
            for (int t0 = 0; t0 < T; t0 += kMaxT) {
                const int nt = (std::min)(kMaxT, T - t0);
                const float* xf = x_f32 ? (x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(n_in_)) : nullptr;
                const void* xq = x_q8_1
                    ? static_cast<const void*>(static_cast<const uint8_t*>(x_q8_1) + static_cast<size_t>(t0) * q8_row_bytes)
                    : nullptr;
                if (!exact_argmax(raw_w, raw_qtype, raw_nvfp4_scale, xf, xq, nt, d_out_ids + t0, stream)) {
                    return false;
                }
            }
            return true;
        }

        const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
        if (!xq) {
            const int n_total = T * n_in_;
            detail::k_bp_quant_f32_q8_1<<<static_cast<unsigned>((n_total + 255) / 256), 256, 0, stream>>>(
                x_f32, d_x_q8_1_, n_total);
            xq = d_x_q8_1_;
        }

        detail::k_bp_prep<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            xq, n_in_, T, d_x_norm_, d_x_norm_sb_, d_max_lo_, d_seed_best_, d_best_);

        const unsigned grid_s1 = static_cast<unsigned>((n_tiles_ + 3) / 4);
        if (T <= 8) {
            detail::k_bp_stage1_tc<1><<<grid_s1, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, rho_sb_, xq, d_x_norm_sb_, n_in_, n_out_, T,
                d_max_lo_, d_tile_hi_, d_seed_best_);
        } else if (T <= 16) {
            detail::k_bp_stage1_tc<2><<<grid_s1, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, rho_sb_, xq, d_x_norm_sb_, n_in_, n_out_, T,
                d_max_lo_, d_tile_hi_, d_seed_best_);
        } else if (T <= 32) {
            detail::k_bp_stage1_tc<4><<<grid_s1, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, rho_sb_, xq, d_x_norm_sb_, n_in_, n_out_, T,
                d_max_lo_, d_tile_hi_, d_seed_best_);
        } else {
            detail::k_bp_stage1_tc<8><<<grid_s1, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, rho_sb_, xq, d_x_norm_sb_, n_in_, n_out_, T,
                d_max_lo_, d_tile_hi_, d_seed_best_);
        }

        const size_t rb = detail::qtype_row_bytes(raw_qtype, n_in_);
        const uint8_t* raw_u8 = static_cast<const uint8_t*>(raw_w);
        const float eff_nvfp4 = (raw_qtype == 40) ? raw_nvfp4_scale : 1.0f;
        const dim3 grid_s2(32u, static_cast<unsigned>(T));

#define GLIMMER_BP_EXACT_CASE(QT) \
    case QT: \
        detail::k_bp_eval_seed<QT><<<static_cast<unsigned>(T), 32, 0, stream>>>( \
            raw_u8, rb, eff_nvfp4, xq, n_in_, n_out_, d_seed_best_, d_max_lo_, d_best_); \
        detail::k_bp_stage2_tiles<QT><<<grid_s2, 128, 0, stream>>>( \
            raw_u8, rb, eff_nvfp4, xq, n_in_, n_out_, n_tiles_, d_max_lo_, d_tile_hi_, d_best_); \
        break

        switch (raw_qtype) {
            GLIMMER_BP_EXACT_CASE(2);
            GLIMMER_BP_EXACT_CASE(3);
            GLIMMER_BP_EXACT_CASE(6);
            GLIMMER_BP_EXACT_CASE(7);
            GLIMMER_BP_EXACT_CASE(8);
            GLIMMER_BP_EXACT_CASE(10);
            GLIMMER_BP_EXACT_CASE(11);
            GLIMMER_BP_EXACT_CASE(12);
            GLIMMER_BP_EXACT_CASE(13);
            GLIMMER_BP_EXACT_CASE(14);
            GLIMMER_BP_EXACT_CASE(16);
            GLIMMER_BP_EXACT_CASE(17);
            GLIMMER_BP_EXACT_CASE(18);
            GLIMMER_BP_EXACT_CASE(19);
            GLIMMER_BP_EXACT_CASE(20);
            GLIMMER_BP_EXACT_CASE(21);
            GLIMMER_BP_EXACT_CASE(22);
            GLIMMER_BP_EXACT_CASE(23);
            GLIMMER_BP_EXACT_CASE(29);
            GLIMMER_BP_EXACT_CASE(39);
            GLIMMER_BP_EXACT_CASE(40);
            GLIMMER_BP_EXACT_CASE(42);
            default:
                return false;
        }
#undef GLIMMER_BP_EXACT_CASE

        detail::k_bp_extract_ids<<<1, 64, 0, stream>>>(d_best_, T, n_out_, d_out_ids);
        return cudaGetLastError() == cudaSuccess;
    }

    // Fast speculative DFlash-2 draft Top-16 over 4-bit hi_tiled via INT8 TC (overload for int* count).
    bool draft_topk16_fast(const float* x_f32, const void* x_q8_1, int T,
                           float logit_scale, float logit_softcap,
                           void* d_cands_out, int* d_cand_cnt_out,
                           cudaStream_t stream) const {
        return draft_topk16_impl<int>(x_f32, x_q8_1, T, logit_scale, logit_softcap,
                                      d_cands_out, d_cand_cnt_out, stream);
    }

    // Fast speculative DFlash-2 draft Top-16 over 4-bit hi_tiled via INT8 TC (overload for uint8_t* count).
    bool draft_topk16_fast(const float* x_f32, const void* x_q8_1, int T,
                           float logit_scale, float logit_softcap,
                           void* d_cands_out, uint8_t* d_cand_cnt_out,
                           cudaStream_t stream) const {
        return draft_topk16_impl<uint8_t>(x_f32, x_q8_1, T, logit_scale, logit_softcap,
                                          d_cands_out, d_cand_cnt_out, stream);
    }

private:
    template <typename CntT>
    bool draft_topk16_impl(const float* x_f32, const void* x_q8_1, int T,
                           float logit_scale, float logit_softcap,
                           void* d_cands_out, CntT* d_cand_cnt_out,
                           cudaStream_t stream) const {
        if (!ready_ || !d_cands_out || T < 1) return false;
        if (!x_q8_1 && !x_f32) return false;

        if (T > kMaxDraftT) {
            const size_t q8_row_bytes = static_cast<size_t>(nb32_) * sizeof(Q81Block);
            auto* out_c = static_cast<Cand*>(d_cands_out);
            for (int t0 = 0; t0 < T; t0 += kMaxDraftT) {
                const int nt = (std::min)(kMaxDraftT, T - t0);
                const float* xf = x_f32 ? (x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(n_in_)) : nullptr;
                const void* xq = x_q8_1
                    ? static_cast<const void*>(static_cast<const uint8_t*>(x_q8_1) + static_cast<size_t>(t0) * q8_row_bytes)
                    : nullptr;
                CntT* cnt_p = d_cand_cnt_out ? (d_cand_cnt_out + t0) : nullptr;
                if (!draft_topk16_impl<CntT>(xf, xq, nt, logit_scale, logit_softcap,
                                             out_c + static_cast<size_t>(t0) * 16u, cnt_p, stream)) {
                    return false;
                }
            }
            return true;
        }

        const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
        if (!xq) {
            const int n_total = T * n_in_;
            detail::k_bp_quant_f32_q8_1<<<static_cast<unsigned>((n_total + 255) / 256), 256, 0, stream>>>(
                x_f32, d_x_q8_1_, n_total);
            xq = d_x_q8_1_;
        }

        if (T <= 8) {
            detail::k_bp_draft_topk16_s1<1><<<kDraftSplits, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, xq, n_in_, n_out_, T, logit_scale, logit_softcap,
                d_topk_part_, d_topk_cnt_);
        } else {
            detail::k_bp_draft_topk16_s1<2><<<kDraftSplits, 128, 0, stream>>>(
                hi_tiled_, d_tiled_, xq, n_in_, n_out_, T, logit_scale, logit_softcap,
                d_topk_part_, d_topk_cnt_);
        }
        detail::k_bp_draft_topk16_s2<CntT><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            d_topk_part_, d_topk_cnt_, static_cast<Cand*>(d_cands_out), d_cand_cnt_out, n_out_);
        return cudaGetLastError() == cudaSuccess;
    }

    int dev_ = -1;
    bool any_alloc_ = false;
    bool ready_ = false;
    bool shared_ = false;
    int qtype_ = 0;
    int n_in_ = 0;
    int n_out_ = 0;
    int n_tiles_ = 0;
    int nb32_ = 0;
    float nvfp4_scale_ = 1.0f;
    size_t total_bytes_ = 0u;

    uint2* hi_tiled_ = nullptr;
    uint16_t* d_tiled_ = nullptr;
    uint16_t* rho_sb_ = nullptr;
    float* d_x_norm_ = nullptr;
    float* d_x_norm_sb_ = nullptr;
    int32_t* d_max_lo_ = nullptr;
    float* d_tile_hi_ = nullptr;
    unsigned long long* d_seed_best_ = nullptr;
    unsigned long long* d_best_ = nullptr;
    Q81Block* d_x_q8_1_ = nullptr;
    Cand* d_topk_part_ = nullptr;
    uint8_t* d_topk_cnt_ = nullptr;
};

} // namespace strata::glimmer::bphead
