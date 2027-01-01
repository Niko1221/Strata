#pragma once
// engine/src/glimmer/glimmer_tiled_iq_inplace.cuh
// Clean-room MIT Zero-Extra-VRAM (+0.0 MiB) Lossless In-Place 16-Row MMA-Tiled Kernels for:
//   - Q5_K    (qtype=13, 2,816 B / 16x256 = 88 x 32B sectors)
//   - IQ3_S   (qtype=21, 1,760 B / 16x256 = 55 x 32B sectors)
//   - IQ3_XXS (qtype=18, 1,568 B / 16x256 = 49 x 32B sectors)
//   - IQ2_S   (qtype=22, 1,312 B / 16x256 = 41 x 32B sectors)
//   - IQ2_XS  (qtype=17, 1,184 B / 16x256 = 37 x 32B sectors)
// Plus Fused Q6_K FFN Gate+Up->SwiGLU->Q8_1 & Fused Q6_K Q+Gate / QKVG (T=1..64)!
//
// Solves tight-VRAM (12-16 GB) Ampere (#12453), Ada, and Blackwell (#12548) cliffs when
// evictable R4 shadow doesn't fit, AND unlocks zero-overhead 16-row tiled TC/GEMV across
// sm_75, sm_80, sm_86, sm_89, and sm_120.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors

#include "glimmer_tiled_sm86.cuh"
#include "nc_iq_tables.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::glimmer::tiled_ext {

// Extended TiledKind values (stored in GpuMatrix::sm86_tiled_kind alongside tiled86::kQ4K..kR4).
enum ExtTiledKind : int {
    kQ5K    = 7,  // in-place d_ptr (2,816 B / 16x256, 0 B overhead)
    kIQ3S   = 8,  // in-place d_ptr (1,760 B / 16x256, 0 B overhead)
    kIQ3XXS = 9,  // in-place d_ptr (1,568 B / 16x256, 0 B overhead)
    kIQ2S   = 10, // in-place d_ptr (1,312 B / 16x256, 0 B overhead)
    kIQ2XS  = 11, // in-place d_ptr (1,184 B / 16x256, 0 B overhead)
};

inline bool is_ext_inplace_tiled(int kind) noexcept {
    return kind >= kQ5K && kind <= kIQ2XS;
}

inline bool is_any_inplace_tiled(int kind) noexcept {
    return tiled86::is_inplace_tiled(kind) || is_ext_inplace_tiled(kind);
}

inline int any_tiled_kind_for_qtype(int qtype) noexcept {
    const int base = tiled86::tiled_kind_for_qtype(qtype);
    if (base != tiled86::kNone) return base;
    switch (qtype) {
    case 13: return kQ5K;
    case 21: return kIQ3S;
    case 18: return kIQ3XXS;
    case 22: return kIQ2S;
    case 17: return kIQ2XS;
    default: return tiled86::kNone;
    }
}

struct alignas(16) Q5KTiledChunk {
    uint4 meta[16];     //  256 B: exact row 0..15 GGUF Q5_K 16B headers (dm + 12B scales)
    uint4 qh[32];       //  512 B: lane=g*4+tig -> {r0_qh_lo4B, r0_qh_hi4B, r1_qh_lo4B, r1_qh_hi4B}
    uint4 qs[4][32];    // 2048 B: j=0..3, lane=g*4+tig -> {r0_qs_lo4B, r0_qs_hi4B, r1_qs_lo4B, r1_qs_hi4B}
};
static_assert(sizeof(Q5KTiledChunk) == 2816, "Q5KTiledChunk must equal 16 * 176 B (0 B overhead)");

struct alignas(16) IQ3STiledChunk {
    uint16_t d_f16[16]; //   32 B
    uint32_t scales[16];//   64 B: exact 4B scales per row
    uint2    qh[16];    //  128 B: exact 8B qh per row
    uint4    signs[32]; //  512 B: lane=g*4+tig -> {r0_s[0..3], r0_s[4..7], r1_s[0..3], r1_s[4..7]} (byte=lo4|(hi4<<4))
    uint4    qs[2][32]; // 1024 B: n=0..1 (ib=4*n+0..3), lane=g*4+tig -> {r0_lo, r0_hi, r1_lo, r1_hi}
};
static_assert(sizeof(IQ3STiledChunk) == 1760, "IQ3STiledChunk must equal 16 * 110 B (0 B overhead)");

struct alignas(16) IQ3XXSTiledChunk {
    uint16_t d_f16[16]; //   32 B
    uint4    sas[2][16];//  512 B: sas[0][row]={sas0..3}, sas[1][row]={sas4..7}
    uint4    qs[2][32]; // 1024 B: n=0..1 (ib=4*n+0..3), lane=g*4+tig -> {r0_lo, r0_hi, r1_lo, r1_hi}
};
static_assert(sizeof(IQ3XXSTiledChunk) == 1568, "IQ3XXSTiledChunk must equal 16 * 98 B (0 B overhead)");

struct alignas(16) IQ2STiledChunk {
    uint16_t d_f16[16]; //   32 B
    uint2    scales[16];//  128 B: 8B scales per row
    uint2    qh[16];    //  128 B: 8B qh per row
    uint4    qs[2][32]; // 1024 B: n=0..1 (ib=4*n+0..3), lane=g*4+tig -> {r0_q, r0_sgn, r1_q, r1_sgn}
};
static_assert(sizeof(IQ2STiledChunk) == 1312, "IQ2STiledChunk must equal 16 * 82 B (0 B overhead)");

struct alignas(16) IQ2XSTiledChunk {
    uint16_t d_f16[16]; //   32 B
    uint2    scales[16];//  128 B: 8B scales per row
    uint4    qs[2][32]; // 1024 B: n=0..1 (ib=4*n+0..3), lane=g*4+tig -> {r0_qw01, r0_qw23, r1_qw01, r1_qw23}
};
static_assert(sizeof(IQ2XSTiledChunk) == 1184, "IQ2XSTiledChunk must equal 16 * 74 B (0 B overhead)");

inline size_t any_tiled_chunk_bytes(int kind) noexcept {
    if (tiled86::is_inplace_tiled(kind) || kind == tiled86::kR4) {
        return tiled86::tiled_chunk_bytes(kind);
    }
    switch (kind) {
    case kQ5K:    return sizeof(Q5KTiledChunk);
    case kIQ3S:   return sizeof(IQ3STiledChunk);
    case kIQ3XXS: return sizeof(IQ3XXSTiledChunk);
    case kIQ2S:   return sizeof(IQ2STiledChunk);
    case kIQ2XS:  return sizeof(IQ2XSTiledChunk);
    default:      return 0u;
    }
}

namespace detail {

using strata::glimmer::tc16::Q81Block;
using strata::glimmer::tc16::mma_s8_m16n8k16;
using strata::glimmer::tc16::mma_s8_m16n8k32;
using strata::glimmer::tc16::tc16_dp4a;
using strata::glimmer::tc16::bias32_bytes;
using strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4;
using strata::glimmer::tc16::wide::tc16_i32_to_f32;
using strata::glimmer::tiled86::detail::decode_k4_pair;
using strata::glimmer::tiled86::detail::q81_write_warp_t86;
using strata::glimmer::tiled86::detail::stage_act_1s;

__device__ __forceinline__ uint16_t ld_u16_ua(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_ua(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

// Branchless carry-free 2's-complement negation of 4 packed non-zero positive int8 bytes by 4-bit sign mask.
// Precondition: every byte of mag4 is in [1, 127]. Bit k of s4 negates byte k.
__device__ __forceinline__ uint32_t apply_sign4_i8x4(uint32_t mag4, uint32_t s4) {
    const uint32_t b = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t neg = b * 0xFFu;
    return (mag4 ^ neg) + b;
}

// ============================================================================
// 1. Load-Time Lossless GPU Repackers (+0.0 MiB extra VRAM)
// ============================================================================

__global__ void __launch_bounds__(32) k_repack_q5k_to_tiled(
    const uint8_t* __restrict__ src, Q5KTiledChunk* __restrict__ dst, int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const size_t row_bytes = static_cast<size_t>(chunks) * 176u;
    Q5KTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];

    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* b = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(chunk) * 176u;
            out.meta[lane] = make_uint4(ld_u32_ua(b + 0), ld_u32_ua(b + 4), ld_u32_ua(b + 8), ld_u32_ua(b + 12));
        } else {
            out.meta[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint8_t* b0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(chunk) * 176u) : nullptr;
    const uint8_t* b1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * row_bytes + static_cast<size_t>(chunk) * 176u) : nullptr;

    out.qh[lane] = make_uint4(
        b0 ? ld_u32_ua(b0 + 16 + tig * 4)      : 0u,
        b0 ? ld_u32_ua(b0 + 16 + 16 + tig * 4) : 0u,
        b1 ? ld_u32_ua(b1 + 16 + tig * 4)      : 0u,
        b1 ? ld_u32_ua(b1 + 16 + 16 + tig * 4) : 0u);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qoff = 48 + j * 32;
        out.qs[j][lane] = make_uint4(
            b0 ? ld_u32_ua(b0 + qoff + tig * 4)      : 0u,
            b0 ? ld_u32_ua(b0 + qoff + 16 + tig * 4) : 0u,
            b1 ? ld_u32_ua(b1 + qoff + tig * 4)      : 0u,
            b1 ? ld_u32_ua(b1 + qoff + 16 + tig * 4) : 0u);
    }
}

__global__ void __launch_bounds__(32) k_repack_iq3s_to_tiled(
    const uint8_t* __restrict__ src, IQ3STiledChunk* __restrict__ dst, int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const size_t row_bytes = static_cast<size_t>(chunks) * 110u;
    IQ3STiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];

    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* b = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(chunk) * 110u;
            out.d_f16[lane]  = ld_u16_ua(b);
            out.scales[lane] = ld_u32_ua(b + 106);
            out.qh[lane]     = make_uint2(ld_u32_ua(b + 66), ld_u32_ua(b + 70));
        } else {
            out.d_f16[lane]  = 0u;
            out.scales[lane] = 0u;
            out.qh[lane]     = make_uint2(0u, 0u);
        }
    }

    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint8_t* b0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(chunk) * 110u) : nullptr;
    const uint8_t* b1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * row_bytes + static_cast<size_t>(chunk) * 110u) : nullptr;

    auto pack_signs4 = [&](const uint8_t* b, int ib0) -> uint32_t {
        if (!b) return 0u;
        uint32_t res = 0u;
        const int sb_idx = tig >> 1; // 0..1 -> byte 0 or 1 in 4B signs[ib]
        const int shift  = (tig & 1) * 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint8_t* sp = b + 74 + (ib0 + s) * 4;
            const uint32_t slo = (sp[sb_idx] >> shift) & 0xFu;
            const uint32_t shi = (sp[2 + sb_idx] >> shift) & 0xFu;
            res |= (slo | (shi << 4)) << (8 * s);
        }
        return res;
    };
    out.signs[lane] = make_uint4(pack_signs4(b0, 0), pack_signs4(b0, 4), pack_signs4(b1, 0), pack_signs4(b1, 4));

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        auto pack_qs4 = [&](const uint8_t* b, int hi_off) -> uint32_t {
            if (!b) return 0u;
            uint32_t res = 0u;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = 4 * n + s;
                res |= static_cast<uint32_t>(b[2 + ib * 8 + hi_off + tig]) << (8 * s);
            }
            return res;
        };
        out.qs[n][lane] = make_uint4(pack_qs4(b0, 0), pack_qs4(b0, 4), pack_qs4(b1, 0), pack_qs4(b1, 4));
    }
}

__global__ void __launch_bounds__(32) k_repack_iq3xxs_to_tiled(
    const uint8_t* __restrict__ src, IQ3XXSTiledChunk* __restrict__ dst, int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const size_t row_bytes = static_cast<size_t>(chunks) * 98u;
    IQ3XXSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];

    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* b = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(chunk) * 98u;
            out.d_f16[lane]  = ld_u16_ua(b);
            out.sas[0][lane] = make_uint4(ld_u32_ua(b + 66), ld_u32_ua(b + 70), ld_u32_ua(b + 74), ld_u32_ua(b + 78));
            out.sas[1][lane] = make_uint4(ld_u32_ua(b + 82), ld_u32_ua(b + 86), ld_u32_ua(b + 90), ld_u32_ua(b + 94));
        } else {
            out.d_f16[lane]  = 0u;
            out.sas[0][lane] = make_uint4(0u, 0u, 0u, 0u);
            out.sas[1][lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint8_t* b0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(chunk) * 98u) : nullptr;
    const uint8_t* b1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * row_bytes + static_cast<size_t>(chunk) * 98u) : nullptr;

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        auto pack_qs4 = [&](const uint8_t* b, int hi_off) -> uint32_t {
            if (!b) return 0u;
            uint32_t res = 0u;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = 4 * n + s;
                res |= static_cast<uint32_t>(b[2 + ib * 8 + hi_off + tig]) << (8 * s);
            }
            return res;
        };
        out.qs[n][lane] = make_uint4(pack_qs4(b0, 0), pack_qs4(b0, 4), pack_qs4(b1, 0), pack_qs4(b1, 4));
    }
}

__global__ void __launch_bounds__(32) k_repack_iq2s_to_tiled(
    const uint8_t* __restrict__ src, IQ2STiledChunk* __restrict__ dst, int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const size_t row_bytes = static_cast<size_t>(chunks) * 82u;
    IQ2STiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];

    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* b = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(chunk) * 82u;
            out.d_f16[lane]  = ld_u16_ua(b);
            out.qh[lane]     = make_uint2(ld_u32_ua(b + 66), ld_u32_ua(b + 70));
            out.scales[lane] = make_uint2(ld_u32_ua(b + 74), ld_u32_ua(b + 78));
        } else {
            out.d_f16[lane]  = 0u;
            out.qh[lane]     = make_uint2(0u, 0u);
            out.scales[lane] = make_uint2(0u, 0u);
        }
    }

    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint8_t* b0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(chunk) * 82u) : nullptr;
    const uint8_t* b1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * row_bytes + static_cast<size_t>(chunk) * 82u) : nullptr;

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        auto pack_b4 = [&](const uint8_t* b, int base_off) -> uint32_t {
            if (!b) return 0u;
            uint32_t res = 0u;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = 4 * n + s;
                res |= static_cast<uint32_t>(b[base_off + ib * 4 + tig]) << (8 * s);
            }
            return res;
        };
        out.qs[n][lane] = make_uint4(pack_b4(b0, 2), pack_b4(b0, 34), pack_b4(b1, 2), pack_b4(b1, 34));
    }
}

__global__ void __launch_bounds__(32) k_repack_iq2xs_to_tiled(
    const uint8_t* __restrict__ src, IQ2XSTiledChunk* __restrict__ dst, int n_in, int n_out) {
    const int chunks = n_in >> 8;
    const int tile = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, tig = lane & 3;
    const size_t row_bytes = static_cast<size_t>(chunks) * 74u;
    IQ2XSTiledChunk& out = dst[static_cast<size_t>(tile) * chunks + chunk];

    if (lane < 16) {
        const int r = tile * 16 + lane;
        if (r < n_out) {
            const uint8_t* b = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(chunk) * 74u;
            out.d_f16[lane]  = ld_u16_ua(b);
            out.scales[lane] = make_uint2(ld_u32_ua(b + 66), ld_u32_ua(b + 70));
        } else {
            out.d_f16[lane]  = 0u;
            out.scales[lane] = make_uint2(0u, 0u);
        }
    }

    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint8_t* b0 = (r0 < n_out) ? (src + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(chunk) * 74u) : nullptr;
    const uint8_t* b1 = (r1 < n_out) ? (src + static_cast<size_t>(r1) * row_bytes + static_cast<size_t>(chunk) * 74u) : nullptr;

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        auto pack_w2 = [&](const uint8_t* b, int s_base) -> uint32_t {
            if (!b) return 0u;
            const int ib0 = 4 * n + s_base;
            const int ib1 = ib0 + 1;
            const uint32_t w0 = ld_u16_ua(b + 2 + ib0 * 8 + tig * 2);
            const uint32_t w1 = ld_u16_ua(b + 2 + ib1 * 8 + tig * 2);
            return w0 | (w1 << 16);
        };
        out.qs[n][lane] = make_uint4(pack_w2(b0, 0), pack_w2(b0, 2), pack_w2(b1, 0), pack_w2(b1, 2));
    }
}

// ============================================================================
// 2. Direct-__ldg 16-Row MMA Chunk Step Decoders (0 Weight SMEM, sm_75+)
// ============================================================================

template <int NTILES>
__device__ __forceinline__ void q6k_tiled_chunk_mma(
    const tiled86::Q6KTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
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
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void q5k_tiled_chunk_mma(
    const Q5KTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    const float  (&sxs)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint4 m0v = __ldg(&wc.meta[g]);
    const uint4 m1v = __ldg(&wc.meta[g + 8]);
    const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
    const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
    const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
    const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);
    const uint4 qhv = __ldg(&wc.qh[lane]);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 qv = __ldg(&wc.qs[j][lane]);
        float sc0_lo, mn0_lo, sc0_hi, mn0_hi;
        float sc1_lo, mn1_lo, sc1_hi, mn1_hi;
        decode_k4_pair(m0v.y, m0v.z, m0v.w, j, sc0_lo, mn0_lo, sc0_hi, mn0_hi);
        decode_k4_pair(m1v.y, m1v.z, m1v.w, j, sc1_lo, mn1_lo, sc1_hi, mn1_hi);

        const uint32_t hsh_lo = static_cast<uint32_t>(2 * j);
        const uint32_t hsh_hi = hsh_lo + 1u;

        // Lo-32 subblock (b = 2*j): 5-bit unsigned weights in [0..31] fit cleanly in int8_t!
        {
            const int b = 2 * j;
            const uint32_t a0 = (qv.x & 0x0F0F0F0Fu) | (((qhv.x >> hsh_lo) & 0x01010101u) << 4);
            const uint32_t a2 = (qv.y & 0x0F0F0F0Fu) | (((qhv.y >> hsh_lo) & 0x01010101u) << 4);
            const uint32_t a1 = (qv.z & 0x0F0F0F0Fu) | (((qhv.z >> hsh_lo) & 0x01010101u) << 4);
            const uint32_t a3 = (qv.w & 0x0F0F0F0Fu) | (((qhv.w >> hsh_lo) & 0x01010101u) << 4);
            const float dw0 = d0_f * sc0_lo, dw1 = d1_f * sc1_lo;
            const float mb0 = m0_f * mn0_lo, mb1 = m1_f * mn1_lo;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t dm[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(dm, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float sx0 = sxs[b][t0],       sx1 = sxs[b][t0 + 1];
                acc[nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(dm[0]), fmaf(mb0, sx0, acc[nt][0]));
                acc[nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(dm[1]), fmaf(mb0, sx1, acc[nt][1]));
                acc[nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(dm[2]), fmaf(mb1, sx0, acc[nt][2]));
                acc[nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(dm[3]), fmaf(mb1, sx1, acc[nt][3]));
            }
        }
        // Hi-32 subblock (b = 2*j + 1)
        {
            const int b = 2 * j + 1;
            const uint32_t a0 = ((qv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> hsh_hi) & 0x01010101u) << 4);
            const uint32_t a2 = ((qv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> hsh_hi) & 0x01010101u) << 4);
            const uint32_t a1 = ((qv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> hsh_hi) & 0x01010101u) << 4);
            const uint32_t a3 = ((qv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> hsh_hi) & 0x01010101u) << 4);
            const float dw0 = d0_f * sc0_hi, dw1 = d1_f * sc1_hi;
            const float mb0 = m0_f * mn0_hi, mb1 = m1_f * mn1_hi;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sxq[tg][b * 32 + 16 + tig * 4]);
                int32_t dm[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(dm, a0, a1, a2, a3, b0, b1);
                const half2 hdx = *reinterpret_cast<const half2*>(&sdx[b][t0]);
                const float dx0 = __low2float(hdx), dx1 = __high2float(hdx);
                const float sx0 = sxs[b][t0],       sx1 = sxs[b][t0 + 1];
                acc[nt][0] = fmaf(dw0 * dx0, tc16_i32_to_f32(dm[0]), fmaf(mb0, sx0, acc[nt][0]));
                acc[nt][1] = fmaf(dw0 * dx1, tc16_i32_to_f32(dm[1]), fmaf(mb0, sx1, acc[nt][1]));
                acc[nt][2] = fmaf(dw1 * dx0, tc16_i32_to_f32(dm[2]), fmaf(mb1, sx0, acc[nt][2]));
                acc[nt][3] = fmaf(dw1 * dx1, tc16_i32_to_f32(dm[3]), fmaf(mb1, sx1, acc[nt][3]));
            }
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)sxs; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq3s_tiled_chunk_mma(
    const IQ3STiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const uint32_t sc0 = __ldg(&wc.scales[g]), sc1 = __ldg(&wc.scales[g + 8]);
    const uint2 qh0 = __ldg(&wc.qh[g]), qh1 = __ldg(&wc.qh[g + 8]);
    const uint4 sgv = __ldg(&wc.signs[lane]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
        const uint32_t qh0_w = (n == 0) ? qh0.x : qh0.y;
        const uint32_t qh1_w = (n == 0) ? qh1.x : qh1.y;
        const uint32_t sg0_w = (n == 0) ? sgv.x : sgv.y;
        const uint32_t sg1_w = (n == 0) ? sgv.z : sgv.w;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t sh8 = static_cast<uint32_t>(8 * s);
            const uint32_t hb0 = (qh0_w >> sh8) & 0xFFu;
            const uint32_t hb1 = (qh1_w >> sh8) & 0xFFu;
            const uint32_t hb_lo_sh = static_cast<uint32_t>(8 - tig);
            const uint32_t hb_hi_sh = static_cast<uint32_t>(4 - tig);

            const uint32_t idx0_0 = ((qv.x >> sh8) & 0xFFu) | ((hb0 << hb_lo_sh) & 256u);
            const uint32_t idx0_1 = ((qv.y >> sh8) & 0xFFu) | ((hb0 << hb_hi_sh) & 256u);
            const uint32_t idx1_0 = ((qv.z >> sh8) & 0xFFu) | ((hb1 << hb_lo_sh) & 256u);
            const uint32_t idx1_1 = ((qv.w >> sh8) & 0xFFu) | ((hb1 << hb_hi_sh) & 256u);

            const uint32_t sg0_b = (sg0_w >> sh8) & 0xFFu;
            const uint32_t sg1_b = (sg1_w >> sh8) & 0xFFu;
            const uint32_t a0 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx0_0]), sg0_b & 0xFu);
            const uint32_t a2 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx0_1]), sg0_b >> 4);
            const uint32_t a1 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx1_0]), sg1_b & 0xFu);
            const uint32_t a3 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx1_1]), sg1_b >> 4);

            const float dw0 = d0 * static_cast<float>(1u + 2u * ((sc0 >> (4 * b)) & 0xFu));
            const float dw1 = d1 * static_cast<float>(1u + 2u * ((sc1 >> (4 * b)) & 0xFu));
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
__device__ __forceinline__ void iq3xxs_tiled_chunk_mma(
    const IQ3XXSTiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float d0 = 0.5f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = 0.5f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const int sgn_sh_lo = 7 * (tig >> 1);
    const int sgn_sh_hi = 7 * (2 + (tig >> 1));
    const int nib_sh    = (tig & 1) * 4;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
        const uint4 sas0_v = __ldg(&wc.sas[n][g]);
        const uint4 sas1_v = __ldg(&wc.sas[n][g + 8]);
        const uint32_t sas0_a[4] = {sas0_v.x, sas0_v.y, sas0_v.z, sas0_v.w};
        const uint32_t sas1_a[4] = {sas1_v.x, sas1_v.y, sas1_v.z, sas1_v.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t sh8 = static_cast<uint32_t>(8 * s);
            const uint32_t aux0 = sas0_a[s], aux1 = sas1_a[s];

            const uint32_t sg0_0 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> sgn_sh_lo) & 127u]) >> nib_sh) & 0xFu;
            const uint32_t sg0_1 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> sgn_sh_hi) & 127u]) >> nib_sh) & 0xFu;
            const uint32_t sg1_0 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> sgn_sh_lo) & 127u]) >> nib_sh) & 0xFu;
            const uint32_t sg1_1 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> sgn_sh_hi) & 127u]) >> nib_sh) & 0xFu;

            // c_iq3xxs_grid holds {4,12,20,28,36,44,52,62}; (>> 1) & 0x7F7F7F7F gives exact {2,6,10,14,18,22,26,31} with d*0.5.
            const uint32_t a0 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.x >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg0_0);
            const uint32_t a2 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.y >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg0_1);
            const uint32_t a1 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.z >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg1_0);
            const uint32_t a3 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.w >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg1_1);

            const float dw0 = d0 * static_cast<float>(1u + 2u * (aux0 >> 28));
            const float dw1 = d1 * static_cast<float>(1u + 2u * (aux1 >> 28));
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

// IQ2_S & IQ2_XS share the 1-LUT-per-lane + 1-cycle warp-shuffle distribution into mma_s8_m16n8k16!
template <int NTILES>
__device__ __forceinline__ void iq2_subblock_mma_shfl(
    uint32_t w0_lo, uint32_t w0_hi, uint32_t w1_lo, uint32_t w1_hi,
    float d0, float d1, uint32_t sc0_b, uint32_t sc1_b, int b,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int src_lo = (g << 2) | (tig >> 1);
    const int src_hi = (g << 2) | (2 + (tig >> 1));
    const bool take_hi = (tig & 1) != 0;

    const uint32_t w0_lo_0 = __shfl_sync(0xffffffffu, w0_lo, src_lo);
    const uint32_t w0_hi_0 = __shfl_sync(0xffffffffu, w0_hi, src_lo);
    const uint32_t w1_lo_0 = __shfl_sync(0xffffffffu, w1_lo, src_lo);
    const uint32_t w1_hi_0 = __shfl_sync(0xffffffffu, w1_hi, src_lo);
    const uint32_t w0_lo_1 = __shfl_sync(0xffffffffu, w0_lo, src_hi);
    const uint32_t w0_hi_1 = __shfl_sync(0xffffffffu, w0_hi, src_hi);
    const uint32_t w1_lo_1 = __shfl_sync(0xffffffffu, w1_lo, src_hi);
    const uint32_t w1_hi_1 = __shfl_sync(0xffffffffu, w1_hi, src_hi);

    const uint32_t a0_0 = take_hi ? w0_hi_0 : w0_lo_0;
    const uint32_t a1_0 = take_hi ? w1_hi_0 : w1_lo_0;
    const uint32_t a0_1 = take_hi ? w0_hi_1 : w0_lo_1;
    const uint32_t a1_1 = take_hi ? w1_hi_1 : w1_lo_1;

    const float dw0_0 = d0 * static_cast<float>(1u + 2u * (sc0_b & 0xFu));
    const float dw0_1 = d0 * static_cast<float>(1u + 2u * (sc0_b >> 4));
    const float dw1_0 = d1 * static_cast<float>(1u + 2u * (sc1_b & 0xFu));
    const float dw1_1 = d1 * static_cast<float>(1u + 2u * (sc1_b >> 4));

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
#else
    (void)w0_lo; (void)w0_hi; (void)w1_lo; (void)w1_hi; (void)d0; (void)d1; (void)sc0_b; (void)sc1_b;
    (void)b; (void)sxq; (void)sdx; (void)acc; (void)g; (void)tig;
#endif
}

template <int NTILES>
__device__ __forceinline__ void iq2s_tiled_chunk_mma(
    const IQ2STiledChunk& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float d0 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const uint2 sc0 = __ldg(&wc.scales[g]), sc1 = __ldg(&wc.scales[g + 8]);
    const uint2 qh0 = __ldg(&wc.qh[g]),     qh1 = __ldg(&wc.qh[g + 8]);
    const uint32_t qh_sh = static_cast<uint32_t>(8 - 2 * tig);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
        const uint32_t sc0_w = (n == 0) ? sc0.x : sc0.y;
        const uint32_t sc1_w = (n == 0) ? sc1.x : sc1.y;
        const uint32_t qh0_w = (n == 0) ? qh0.x : qh0.y;
        const uint32_t qh1_w = (n == 0) ? qh1.x : qh1.y;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t sh8 = static_cast<uint32_t>(8 * s);
            const uint32_t idx0 = ((qv.x >> sh8) & 0xFFu) | ((((qh0_w >> sh8) & 0xFFu) << qh_sh) & 0x300u);
            const uint32_t idx1 = ((qv.z >> sh8) & 0xFFu) | ((((qh1_w >> sh8) & 0xFFu) << qh_sh) & 0x300u);
            const uint64_t g0 = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx0]);
            const uint64_t g1 = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx1]);
            const uint32_t sgn0 = (qv.y >> sh8) & 0xFFu;
            const uint32_t sgn1 = (qv.w >> sh8) & 0xFFu;
            const uint32_t w0_lo = apply_sign4_i8x4(static_cast<uint32_t>(g0), sgn0 & 0xFu);
            const uint32_t w0_hi = apply_sign4_i8x4(static_cast<uint32_t>(g0 >> 32), sgn0 >> 4);
            const uint32_t w1_lo = apply_sign4_i8x4(static_cast<uint32_t>(g1), sgn1 & 0xFu);
            const uint32_t w1_hi = apply_sign4_i8x4(static_cast<uint32_t>(g1 >> 32), sgn1 >> 4);
            iq2_subblock_mma_shfl<NTILES>(
                w0_lo, w0_hi, w1_lo, w1_hi, d0, d1,
                (sc0_w >> sh8) & 0xFFu, (sc1_w >> sh8) & 0xFFu,
                b, sxq, sdx, acc, g, tig);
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const float d0 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
    const float d1 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
    const uint2 sc0 = __ldg(&wc.scales[g]), sc1 = __ldg(&wc.scales[g + 8]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 qv = __ldg(&wc.qs[n][lane]);
        const uint32_t sc0_w = (n == 0) ? sc0.x : sc0.y;
        const uint32_t sc1_w = (n == 0) ? sc1.x : sc1.y;
        const uint32_t q0_pair[2] = {qv.x, qv.y};
        const uint32_t q1_pair[2] = {qv.z, qv.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = 4 * n + s;
            const uint32_t sh8 = static_cast<uint32_t>(8 * s);
            const uint32_t qw0 = (q0_pair[s >> 1] >> ((s & 1) * 16)) & 0xFFFFu;
            const uint32_t qw1 = (q1_pair[s >> 1] >> ((s & 1) * 16)) & 0xFFFFu;
            const uint64_t g0 = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw0 & 511u]);
            const uint64_t g1 = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw1 & 511u]);
            const uint32_t sgn0 = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw0 >> 9]);
            const uint32_t sgn1 = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw1 >> 9]);
            const uint32_t w0_lo = apply_sign4_i8x4(static_cast<uint32_t>(g0), sgn0 & 0xFu);
            const uint32_t w0_hi = apply_sign4_i8x4(static_cast<uint32_t>(g0 >> 32), sgn0 >> 4);
            const uint32_t w1_lo = apply_sign4_i8x4(static_cast<uint32_t>(g1), sgn1 & 0xFu);
            const uint32_t w1_hi = apply_sign4_i8x4(static_cast<uint32_t>(g1 >> 32), sgn1 >> 4);
            iq2_subblock_mma_shfl<NTILES>(
                w0_lo, w0_hi, w1_lo, w1_hi, d0, d1,
                (sc0_w >> sh8) & 0xFFu, (sc1_w >> sh8) & 0xFFu,
                b, sxq, sdx, acc, g, tig);
        }
    }
#else
    (void)wc; (void)sxq; (void)sdx; (void)acc; (void)lane; (void)g; (void)tig;
#endif
}

template <int KIND, typename ChunkT, int NTILES>
__device__ __forceinline__ void ext_chunk_mma_dispatch(
    const ChunkT& wc,
    const int8_t (&sxq)[NTILES * 8][272],
    const __half (&sdx)[8][NTILES * 8],
    const float  (&sxs)[8][NTILES * 8],
    float (&acc)[NTILES][4], int lane, int g, int tig) {
    if constexpr (KIND == tiled86::kQ6K) {
        q6k_tiled_chunk_mma<NTILES>(wc, sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kQ5K) {
        q5k_tiled_chunk_mma<NTILES>(wc, sxq, sdx, sxs, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ3S) {
        iq3s_tiled_chunk_mma<NTILES>(wc, sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ3XXS) {
        iq3xxs_tiled_chunk_mma<NTILES>(wc, sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ2S) {
        iq2s_tiled_chunk_mma<NTILES>(wc, sxq, sdx, acc, lane, g, tig);
    } else if constexpr (KIND == kIQ2XS) {
        iq2xs_tiled_chunk_mma<NTILES>(wc, sxq, sdx, acc, lane, g, tig);
    }
}

// ============================================================================
// 3. Unified Single-Matrix TC (Direct / Split-K), Fused Pair, Fused FFN_GU->Q8_1
// ============================================================================

template <int KIND, typename ChunkT, int NWARPS, int NTILES, bool SPLIT_K>
__global__ void __launch_bounds__(NWARPS * 32) k_ext_tiled_tc(
    const ChunkT* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr bool NEED_XS = (KIND == kQ5K);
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
    const ChunkT* w_tile = weights + static_cast<size_t>(tile_ok ? tile : 0) * chunks;
    for (int chunk = c0; chunk < c1; ++chunk) {
        stage_act_1s<BN, NEED_XS>(xq_tile, chunk, tid, NTHREADS, nb32, T_cur, sxq, sdx, NEED_XS ? sxs : nullptr);
        __syncthreads();
        if (tile_ok) ext_chunk_mma_dispatch<KIND, ChunkT, NTILES>(w_tile[chunk], sxq, sdx, sxs, acc, lane, g, tig);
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

template <int KIND, typename ChunkT, int NTILE_M, int NW_K, int NTILES>
__global__ void __launch_bounds__(NTILE_M * NW_K * 32) k_ext_tiled_multi_intra_sk(
    const ChunkT* __restrict__ w0, float* __restrict__ y0, int n0,
    const ChunkT* __restrict__ w1, float* __restrict__ y1, int n1,
    const ChunkT* __restrict__ w2, float* __restrict__ y2, int n2,
    const ChunkT* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* __restrict__ xq, int n_in, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    constexpr int NTHREADS = NTILE_M * NW_K * 32;
    constexpr bool NEED_XS = (KIND == kQ5K);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int tm = warp % NTILE_M, kw = warp / NTILE_M;
    const int g_tile = static_cast<int>(blockIdx.x) * NTILE_M + tm;
    const int g_row_base = g_tile * 16;

    const ChunkT* w_mat = nullptr;
    float* y_mat = nullptr;
    int l_tile = 0, n_mat = 0;
    if (g_row_base < n0) {
        w_mat = w0; y_mat = y0; l_tile = g_tile; n_mat = n0;
    } else if (g_row_base < n0 + n1) {
        w_mat = w1; y_mat = y1; l_tile = (g_row_base - n0) >> 4; n_mat = n1;
    } else if (g_row_base < n0 + n1 + n2) {
        w_mat = w2; y_mat = y2; l_tile = (g_row_base - n0 - n1) >> 4; n_mat = n2;
    } else if (g_row_base < n0 + n1 + n2 + n3) {
        w_mat = w3; y_mat = y3; l_tile = (g_row_base - n0 - n1 - n2) >> 4; n_mat = n3;
    }

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    __shared__ union {
        struct {
            alignas(16) int8_t sxq[NW_K][BN][272];
            alignas(16) __half sdx[NW_K][8][BN];
            alignas(16) float  sxs[NW_K][8][BN];
        } act;
        float red[NTILE_M][NW_K][BN][16];
    } u;

    float acc[NTILES][4] = {};
    const ChunkT* w_tile = (w_mat != nullptr) ? (w_mat + static_cast<size_t>(l_tile) * chunks) : nullptr;
    for (int c_base = 0; c_base < chunks; c_base += NW_K) {
#pragma unroll
        for (int k = 0; k < NW_K; ++k) {
            const int ch = c_base + k;
            if (ch < chunks) {
                stage_act_1s<BN, NEED_XS>(xq_tile, ch, tid, NTHREADS, nb32, T_cur,
                                          u.act.sxq[k], u.act.sdx[k], NEED_XS ? u.act.sxs[k] : nullptr);
            }
        }
        __syncthreads();
        const int ch = c_base + kw;
        if (w_tile != nullptr && ch < chunks) {
            ext_chunk_mma_dispatch<KIND, ChunkT, NTILES>(
                w_tile[ch], u.act.sxq[kw], u.act.sdx[kw], u.act.sxs[kw], acc, lane, g, tig);
        }
        __syncthreads();
    }
    if (w_mat != nullptr) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            u.red[tm][kw][t0][g]         = acc[nt][0];
            u.red[tm][kw][t0 + 1][g]     = acc[nt][1];
            u.red[tm][kw][t0][g + 8]     = acc[nt][2];
            u.red[tm][kw][t0 + 1][g + 8] = acc[nt][3];
        }
    }
    __syncthreads();
    if (w_mat != nullptr && kw == 0) {
        const int total = T_cur * 16;
        for (int idx = lane; idx < total; idx += 32) {
            const int tk = idx >> 4, lr = idx & 15;
            const int rr = l_tile * 16 + lr;
            if (rr < n_mat) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < NW_K; ++k) sum += u.red[tm][k][tk][lr];
                y_mat[static_cast<size_t>(t_base + tk) * n_mat + rr] = sum;
            }
        }
    }
#else
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
    (void)xq; (void)n_in; (void)T;
#endif
}

template <int KIND, typename ChunkT, int NTILES>
__global__ void __launch_bounds__(128) k_ext_tiled_ffn_gu_q8_1(
    const ChunkT* __restrict__ wg, const ChunkT* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    constexpr bool NEED_XS = (KIND == kQ5K);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int is_u = warp >> 1;
    const int half16 = warp & 1;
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
    const ChunkT* w_tile = (is_u ? wu : wg) + static_cast<size_t>(tile) * chunks;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        stage_act_1s<BN, NEED_XS>(xq_tile, chunk, tid, 128, nb32, T_cur,
                                  u.act.sxq, u.act.sdx, NEED_XS ? u.act.sxs : nullptr);
        __syncthreads();
        ext_chunk_mma_dispatch<KIND, ChunkT, NTILES>(
            w_tile[chunk], u.act.sxq, u.act.sdx, u.act.sxs, acc, lane, g, tig);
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
// 4. Vectorized T=1..3 DP4A GEMV on Zero-VRAM In-Place Tiled Chunks
//    1 warp processes 1 16-row tile (g = lane>>2 in 0..7 -> rows g & g+8, tig = lane&3 -> 4-byte lanes),
//    reducing across tig=0..3 via 2 warp shuffles! Zero weight SMEM, 100% coalesced 32B L2 sectors!
// ============================================================================
template <int KIND, typename ChunkT, int NC>
__device__ __forceinline__ void ext_gemv_chunk_dp4a(
    const ChunkT& wc, const Q81Block* __restrict__ xq_chunk, int nb32, int nc_actual,
    float (&acc0)[NC], float (&acc1)[NC], int lane, int g, int tig) {
    if constexpr (KIND == kQ5K) {
        const uint4 m0v = __ldg(&wc.meta[g]), m1v = __ldg(&wc.meta[g + 8]);
        const half2 dm0 = *reinterpret_cast<const half2*>(&m0v.x);
        const half2 dm1 = *reinterpret_cast<const half2*>(&m1v.x);
        const float d0_f = __low2float(dm0), m0_f = -__high2float(dm0);
        const float d1_f = __low2float(dm1), m1_f = -__high2float(dm1);
        const uint4 qhv = __ldg(&wc.qh[lane]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 qv = __ldg(&wc.qs[j][lane]);
            float sc0_lo, mn0_lo, sc0_hi, mn0_hi, sc1_lo, mn1_lo, sc1_hi, mn1_hi;
            decode_k4_pair(m0v.y, m0v.z, m0v.w, j, sc0_lo, mn0_lo, sc0_hi, mn0_hi);
            decode_k4_pair(m1v.y, m1v.z, m1v.w, j, sc1_lo, mn1_lo, sc1_hi, mn1_hi);
            const uint32_t hl = static_cast<uint32_t>(2 * j), hh = hl + 1u;
            const uint32_t a0_lo = (qv.x & 0x0F0F0F0Fu) | (((qhv.x >> hl) & 0x01010101u) << 4);
            const uint32_t a0_hi = (qv.y & 0x0F0F0F0Fu) | (((qhv.y >> hl) & 0x01010101u) << 4);
            const uint32_t a1_lo = (qv.z & 0x0F0F0F0Fu) | (((qhv.z >> hl) & 0x01010101u) << 4);
            const uint32_t a1_hi = (qv.w & 0x0F0F0F0Fu) | (((qhv.w >> hl) & 0x01010101u) << 4);
            const uint32_t b0_lo = ((qv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> hh) & 0x01010101u) << 4);
            const uint32_t b0_hi = ((qv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> hh) & 0x01010101u) << 4);
            const uint32_t b1_lo = ((qv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> hh) & 0x01010101u) << 4);
            const uint32_t b1_hi = ((qv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> hh) & 0x01010101u) << 4);
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t >= nc_actual) break;
                const Q81Block& xl = xq_chunk[static_cast<size_t>(t) * nb32 + 2 * j];
                const half2 dsl = __ldg(&xl.ds);
                const float dxl = __low2float(dsl), sxl = __high2float(dsl) * 0.25f;
                const int xl0 = __ldg(reinterpret_cast<const int*>(xl.qs) + tig);
                const int xl1 = __ldg(reinterpret_cast<const int*>(xl.qs) + 4 + tig);
                const int dl0 = tc16_dp4a(static_cast<int>(a0_hi), xl1, tc16_dp4a(static_cast<int>(a0_lo), xl0, 0));
                const int dl1 = tc16_dp4a(static_cast<int>(a1_hi), xl1, tc16_dp4a(static_cast<int>(a1_lo), xl0, 0));
                acc0[t] = fmaf(d0_f * sc0_lo * dxl, static_cast<float>(dl0), fmaf(m0_f * mn0_lo, sxl, acc0[t]));
                acc1[t] = fmaf(d1_f * sc1_lo * dxl, static_cast<float>(dl1), fmaf(m1_f * mn1_lo, sxl, acc1[t]));

                const Q81Block& xh = xq_chunk[static_cast<size_t>(t) * nb32 + 2 * j + 1];
                const half2 dsh = __ldg(&xh.ds);
                const float dxh = __low2float(dsh), sxh = __high2float(dsh) * 0.25f;
                const int xh0 = __ldg(reinterpret_cast<const int*>(xh.qs) + tig);
                const int xh1 = __ldg(reinterpret_cast<const int*>(xh.qs) + 4 + tig);
                const int dh0 = tc16_dp4a(static_cast<int>(b0_hi), xh1, tc16_dp4a(static_cast<int>(b0_lo), xh0, 0));
                const int dh1 = tc16_dp4a(static_cast<int>(b1_hi), xh1, tc16_dp4a(static_cast<int>(b1_lo), xh0, 0));
                acc0[t] = fmaf(d0_f * sc0_hi * dxh, static_cast<float>(dh0), fmaf(m0_f * mn0_hi, sxh, acc0[t]));
                acc1[t] = fmaf(d1_f * sc1_hi * dxh, static_cast<float>(dh1), fmaf(m1_f * mn1_hi, sxh, acc1[t]));
            }
        }
    } else if constexpr (KIND == kIQ3S) {
        const float d0 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1 = __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
        const uint32_t sc0 = __ldg(&wc.scales[g]), sc1 = __ldg(&wc.scales[g + 8]);
        const uint2 qh0 = __ldg(&wc.qh[g]), qh1 = __ldg(&wc.qh[g + 8]);
        const uint4 sgv = __ldg(&wc.signs[lane]);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = __ldg(&wc.qs[n][lane]);
            const uint32_t qh0_w = (n == 0) ? qh0.x : qh0.y;
            const uint32_t qh1_w = (n == 0) ? qh1.x : qh1.y;
            const uint32_t sg0_w = (n == 0) ? sgv.x : sgv.y;
            const uint32_t sg1_w = (n == 0) ? sgv.z : sgv.w;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int b = 4 * n + s;
                const uint32_t sh8 = static_cast<uint32_t>(8 * s);
                const uint32_t hb0 = (qh0_w >> sh8) & 0xFFu, hb1 = (qh1_w >> sh8) & 0xFFu;
                const uint32_t idx0_0 = ((qv.x >> sh8) & 0xFFu) | ((hb0 << (8 - tig)) & 256u);
                const uint32_t idx0_1 = ((qv.y >> sh8) & 0xFFu) | ((hb0 << (4 - tig)) & 256u);
                const uint32_t idx1_0 = ((qv.z >> sh8) & 0xFFu) | ((hb1 << (8 - tig)) & 256u);
                const uint32_t idx1_1 = ((qv.w >> sh8) & 0xFFu) | ((hb1 << (4 - tig)) & 256u);
                const uint32_t sg0_b = (sg0_w >> sh8) & 0xFFu, sg1_b = (sg1_w >> sh8) & 0xFFu;
                const uint32_t a0 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx0_0]), sg0_b & 0xFu);
                const uint32_t a2 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx0_1]), sg0_b >> 4);
                const uint32_t a1 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx1_0]), sg1_b & 0xFu);
                const uint32_t a3 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx1_1]), sg1_b >> 4);
                const float dw0 = d0 * static_cast<float>(1u + 2u * ((sc0 >> (4 * b)) & 0xFu));
                const float dw1 = d1 * static_cast<float>(1u + 2u * ((sc1 >> (4 * b)) & 0xFu));
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    if (t >= nc_actual) break;
                    const Q81Block& xb = xq_chunk[static_cast<size_t>(t) * nb32 + b];
                    const float dx = __low2float(__ldg(&xb.ds));
                    const int x0 = __ldg(reinterpret_cast<const int*>(xb.qs) + tig);
                    const int x1 = __ldg(reinterpret_cast<const int*>(xb.qs) + 4 + tig);
                    const int d_0 = tc16_dp4a(static_cast<int>(a2), x1, tc16_dp4a(static_cast<int>(a0), x0, 0));
                    const int d_1 = tc16_dp4a(static_cast<int>(a3), x1, tc16_dp4a(static_cast<int>(a1), x0, 0));
                    acc0[t] = fmaf(dw0 * dx, static_cast<float>(d_0), acc0[t]);
                    acc1[t] = fmaf(dw1 * dx, static_cast<float>(d_1), acc1[t]);
                }
            }
        }
    } else if constexpr (KIND == kIQ3XXS) {
        const float d0 = 0.5f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1 = 0.5f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
        const int sgn_sh_lo = 7 * (tig >> 1), sgn_sh_hi = 7 * (2 + (tig >> 1)), nib_sh = (tig & 1) * 4;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = __ldg(&wc.qs[n][lane]);
            const uint4 sas0_v = __ldg(&wc.sas[n][g]), sas1_v = __ldg(&wc.sas[n][g + 8]);
            const uint32_t sas0_a[4] = {sas0_v.x, sas0_v.y, sas0_v.z, sas0_v.w};
            const uint32_t sas1_a[4] = {sas1_v.x, sas1_v.y, sas1_v.z, sas1_v.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int b = 4 * n + s;
                const uint32_t sh8 = static_cast<uint32_t>(8 * s);
                const uint32_t aux0 = sas0_a[s], aux1 = sas1_a[s];
                const uint32_t sg0_0 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> sgn_sh_lo) & 127u]) >> nib_sh) & 0xFu;
                const uint32_t sg0_1 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> sgn_sh_hi) & 127u]) >> nib_sh) & 0xFu;
                const uint32_t sg1_0 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> sgn_sh_lo) & 127u]) >> nib_sh) & 0xFu;
                const uint32_t sg1_1 = (__ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> sgn_sh_hi) & 127u]) >> nib_sh) & 0xFu;
                const uint32_t a0 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.x >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg0_0);
                const uint32_t a2 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.y >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg0_1);
                const uint32_t a1 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.z >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg1_0);
                const uint32_t a3 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qv.w >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sg1_1);
                const float dw0 = d0 * static_cast<float>(1u + 2u * (aux0 >> 28));
                const float dw1 = d1 * static_cast<float>(1u + 2u * (aux1 >> 28));
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    if (t >= nc_actual) break;
                    const Q81Block& xb = xq_chunk[static_cast<size_t>(t) * nb32 + b];
                    const float dx = __low2float(__ldg(&xb.ds));
                    const int x0 = __ldg(reinterpret_cast<const int*>(xb.qs) + tig);
                    const int x1 = __ldg(reinterpret_cast<const int*>(xb.qs) + 4 + tig);
                    const int d_0 = tc16_dp4a(static_cast<int>(a2), x1, tc16_dp4a(static_cast<int>(a0), x0, 0));
                    const int d_1 = tc16_dp4a(static_cast<int>(a3), x1, tc16_dp4a(static_cast<int>(a1), x0, 0));
                    acc0[t] = fmaf(dw0 * dx, static_cast<float>(d_0), acc0[t]);
                    acc1[t] = fmaf(dw1 * dx, static_cast<float>(d_1), acc1[t]);
                }
            }
        }
    } else if constexpr (KIND == kIQ2S || KIND == kIQ2XS) {
        const float d0 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g])));
        const float d1 = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[g + 8])));
        const uint2 sc0 = __ldg(&wc.scales[g]), sc1 = __ldg(&wc.scales[g + 8]);
        const int half16 = tig >> 1; // 0 for l=0,1 (lo-16), 1 for l=2,3 (hi-16)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = __ldg(&wc.qs[n][lane]);
            const uint32_t sc0_w = (n == 0) ? sc0.x : sc0.y;
            const uint32_t sc1_w = (n == 0) ? sc1.x : sc1.y;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int b = 4 * n + s;
                const uint32_t sh8 = static_cast<uint32_t>(8 * s);
                uint32_t w0_lo, w0_hi, w1_lo, w1_hi;
                if constexpr (KIND == kIQ2S) {
                    const uint2 qh0 = __ldg(&wc.qh[g]), qh1 = __ldg(&wc.qh[g + 8]);
                    const uint32_t qh0_w = (n == 0) ? qh0.x : qh0.y;
                    const uint32_t qh1_w = (n == 0) ? qh1.x : qh1.y;
                    const uint32_t qh_sh = static_cast<uint32_t>(8 - 2 * tig);
                    const uint32_t idx0 = ((qv.x >> sh8) & 0xFFu) | ((((qh0_w >> sh8) & 0xFFu) << qh_sh) & 0x300u);
                    const uint32_t idx1 = ((qv.z >> sh8) & 0xFFu) | ((((qh1_w >> sh8) & 0xFFu) << qh_sh) & 0x300u);
                    const uint64_t g0 = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx0]);
                    const uint64_t g1 = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx1]);
                    const uint32_t sgn0 = (qv.y >> sh8) & 0xFFu, sgn1 = (qv.w >> sh8) & 0xFFu;
                    w0_lo = apply_sign4_i8x4(static_cast<uint32_t>(g0), sgn0 & 0xFu);
                    w0_hi = apply_sign4_i8x4(static_cast<uint32_t>(g0 >> 32), sgn0 >> 4);
                    w1_lo = apply_sign4_i8x4(static_cast<uint32_t>(g1), sgn1 & 0xFu);
                    w1_hi = apply_sign4_i8x4(static_cast<uint32_t>(g1 >> 32), sgn1 >> 4);
                } else {
                    const uint32_t q0_pair[2] = {qv.x, qv.y}, q1_pair[2] = {qv.z, qv.w};
                    const uint32_t qw0 = (q0_pair[s >> 1] >> ((s & 1) * 16)) & 0xFFFFu;
                    const uint32_t qw1 = (q1_pair[s >> 1] >> ((s & 1) * 16)) & 0xFFFFu;
                    const uint64_t g0 = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw0 & 511u]);
                    const uint64_t g1 = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw1 & 511u]);
                    const uint32_t sgn0 = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw0 >> 9]);
                    const uint32_t sgn1 = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw1 >> 9]);
                    w0_lo = apply_sign4_i8x4(static_cast<uint32_t>(g0), sgn0 & 0xFu);
                    w0_hi = apply_sign4_i8x4(static_cast<uint32_t>(g0 >> 32), sgn0 >> 4);
                    w1_lo = apply_sign4_i8x4(static_cast<uint32_t>(g1), sgn1 & 0xFu);
                    w1_hi = apply_sign4_i8x4(static_cast<uint32_t>(g1 >> 32), sgn1 >> 4);
                }
                const uint32_t sc0_b = (sc0_w >> sh8) & 0xFFu, sc1_b = (sc1_w >> sh8) & 0xFFu;
                const float dw0 = d0 * static_cast<float>(1u + 2u * (half16 ? (sc0_b >> 4) : (sc0_b & 0xFu)));
                const float dw1 = d1 * static_cast<float>(1u + 2u * (half16 ? (sc1_b >> 4) : (sc1_b & 0xFu)));
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    if (t >= nc_actual) break;
                    const Q81Block& xb = xq_chunk[static_cast<size_t>(t) * nb32 + b];
                    const float dx = __low2float(__ldg(&xb.ds));
                    const int x0 = __ldg(reinterpret_cast<const int*>(xb.qs) + 2 * tig);
                    const int x1 = __ldg(reinterpret_cast<const int*>(xb.qs) + 2 * tig + 1);
                    const int d_0 = tc16_dp4a(static_cast<int>(w0_hi), x1, tc16_dp4a(static_cast<int>(w0_lo), x0, 0));
                    const int d_1 = tc16_dp4a(static_cast<int>(w1_hi), x1, tc16_dp4a(static_cast<int>(w1_lo), x0, 0));
                    acc0[t] = fmaf(dw0 * dx, static_cast<float>(d_0), acc0[t]);
                    acc1[t] = fmaf(dw1 * dx, static_cast<float>(d_1), acc1[t]);
                }
            }
        }
    }
}

template <int KIND, typename ChunkT, int NC>
__global__ void __launch_bounds__(128) k_ext_tiled_gemv(
    const ChunkT* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int nc_actual) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    if (tile * 16 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const ChunkT* w_tile = weights + static_cast<size_t>(tile) * chunks;
    float acc0[NC] = {}, acc1[NC] = {};
    for (int ch = 0; ch < chunks; ++ch) {
        ext_gemv_chunk_dp4a<KIND, ChunkT, NC>(w_tile[ch], xq + ch * 8, nb32, nc_actual, acc0, acc1, lane, g, tig);
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t >= nc_actual) break;
        float v0 = acc0[t], v1 = acc1[t];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        if (tig == 0) {
            if (r0 < n_out) y[static_cast<size_t>(t) * n_out + r0] = v0;
            if (r1 < n_out) y[static_cast<size_t>(t) * n_out + r1] = v1;
        }
    }
}

// T=1..3 Fused Q6_K Tiled FFN Gate + Up -> SwiGLU -> Q8_1 (1 CTA = 32 output channels = 1 Q8_1 block!)
template <int NC>
__global__ void __launch_bounds__(128) k_q6k_tiled_ffn_gu_gemv(
    const tiled86::Q6KTiledChunk* __restrict__ wg, const tiled86::Q6KTiledChunk* __restrict__ wu,
    const Q81Block* __restrict__ xq, float* __restrict__ out_f32, Q81Block* __restrict__ out_q8,
    int n_in, int n_out, int nc_actual, bool write_q8) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int is_u = warp >> 1;
    const int half16 = warp & 1;
    const int tile = static_cast<int>(blockIdx.x) * 2 + half16;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const tiled86::Q6KTiledChunk* w_tile = (is_u ? wu : wg) + static_cast<size_t>(tile) * chunks;

    float acc0[NC] = {}, acc1[NC] = {};
    for (int ch = 0; ch < chunks; ++ch) {
        const tiled86::Q6KTiledChunk& wc = w_tile[ch];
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
                    const int q_id = p + 2 * hi, b = 4 * n + q_id;
                    const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
                    const float dw0_0 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g]));
                    const float dw1_0 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 0][g + 8]));
                    const float dw0_1 = d0 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g]));
                    const float dw1_1 = d1 * static_cast<float>(__ldg(&wc.sc[2 * b + 1][g + 8]));
                    const int a0_0 = static_cast<int>(bias32_bytes((hi ? ((qlv.x >> 4) & 0x0F0F0F0Fu) : (qlv.x & 0x0F0F0F0Fu)) | (((qhv.x >> qh_sh) & 0x03030303u) << 4)));
                    const int a1_0 = static_cast<int>(bias32_bytes((hi ? ((qlv.z >> 4) & 0x0F0F0F0Fu) : (qlv.z & 0x0F0F0F0Fu)) | (((qhv.z >> qh_sh) & 0x03030303u) << 4)));
                    const int a0_1 = static_cast<int>(bias32_bytes((hi ? ((qlv.y >> 4) & 0x0F0F0F0Fu) : (qlv.y & 0x0F0F0F0Fu)) | (((qhv.y >> qh_sh) & 0x03030303u) << 4)));
                    const int a1_1 = static_cast<int>(bias32_bytes((hi ? ((qlv.w >> 4) & 0x0F0F0F0Fu) : (qlv.w & 0x0F0F0F0Fu)) | (((qhv.w >> qh_sh) & 0x03030303u) << 4)));
#pragma unroll
                    for (int t = 0; t < NC; ++t) {
                        if (t >= nc_actual) break;
                        const Q81Block& xb = xq[static_cast<size_t>(t) * nb32 + ch * 8 + b];
                        const float dx = __low2float(__ldg(&xb.ds));
                        const int x0 = __ldg(reinterpret_cast<const int*>(xb.qs) + tig);
                        const int x1 = __ldg(reinterpret_cast<const int*>(xb.qs) + 4 + tig);
                        acc0[t] = fmaf(dw0_1 * dx, static_cast<float>(tc16_dp4a(a0_1, x1, 0)),
                                       fmaf(dw0_0 * dx, static_cast<float>(tc16_dp4a(a0_0, x0, 0)), acc0[t]));
                        acc1[t] = fmaf(dw1_1 * dx, static_cast<float>(tc16_dp4a(a1_1, x1, 0)),
                                       fmaf(dw1_0 * dx, static_cast<float>(tc16_dp4a(a1_0, x0, 0)), acc1[t]));
                    }
                }
            }
        }
    }
    __shared__ float s_gu[2][NC][32];
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t >= nc_actual) break;
        float v0 = acc0[t], v1 = acc1[t];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        if (tig == 0) {
            s_gu[is_u][t][half16 * 16 + g]     = v0;
            s_gu[is_u][t][half16 * 16 + g + 8] = v1;
        }
    }
    __syncthreads();
    const int nb_out = n_out >> 5;
    for (int t = warp; t < nc_actual; t += 4) {
        const float gv = s_gu[0][t][lane], uv = s_gu[1][t][lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        if (write_q8 && out_q8) {
            q81_write_warp_t86(v, lane, out_q8 + static_cast<size_t>(t) * nb_out + blockIdx.x);
        } else if (out_f32) {
            out_f32[static_cast<size_t>(t) * n_out + static_cast<size_t>(blockIdx.x) * 32 + lane] = v;
        }
    }
}

template <int KIND, typename ChunkT>
inline bool launch_ext_tiled_tc_impl(
    const void* W, const void* X_q8_1, float* Y, float* part_buf, size_t part_floats,
    int K, int N, int T, int sm_count, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || N <= 0 || T <= 0 || T > 64 || (K & 255) != 0) return false;
    const auto* w = static_cast<const ChunkT*>(W);
    const auto* xq = static_cast<const Q81Block*>(X_q8_1);
    const int chunks = K >> 8;
    const int n_tiles = (N + 15) >> 4;
    const unsigned gx4 = static_cast<unsigned>((n_tiles + 3) >> 2);
    const unsigned gy16 = static_cast<unsigned>((T + 15) >> 4);
    const int target_ctas = (sm_count >= 120) ? (sm_count * 2) : (sm_count * 3);
    const bool sk_aligned = part_buf != nullptr && ((N & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(part_buf) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    int sk = 1;
    if (sk_aligned && static_cast<int>(gx4) < target_ctas && chunks >= 16) {
        const int want = (target_ctas + static_cast<int>(gx4) - 1) / std::max(1, static_cast<int>(gx4));
        const int max_by_k = std::max(1, chunks / 8);
        const int max_by_mem = static_cast<int>(part_floats / std::max<size_t>(1u, static_cast<size_t>(T) * static_cast<size_t>(N)));
        sk = std::min({want, max_by_k, max_by_mem, 8});
        if (sk < 2) sk = 1;
    }
    if (sk > 1) {
        if (T <= 8) {
            k_ext_tiled_tc<KIND, ChunkT, 4, 1, true><<<dim3(gx4, static_cast<unsigned>(sk), 1u), 128, 0, s>>>(w, xq, part_buf, K, N, T, sk);
        } else {
            k_ext_tiled_tc<KIND, ChunkT, 4, 2, true><<<dim3(gx4, static_cast<unsigned>(sk), gy16), 128, 0, s>>>(w, xq, part_buf, K, N, T, sk);
        }
        const int total4 = T * (N >> 2);
        k_tc16_splitk_reduce_f4<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, s>>>(part_buf, Y, N, T, sk);
        return cudaGetLastError() == cudaSuccess;
    }
    if (T <= 8) {
        k_ext_tiled_tc<KIND, ChunkT, 4, 1, false><<<dim3(gx4, 1u), 128, 0, s>>>(w, xq, Y, K, N, T, 1);
    } else {
        k_ext_tiled_tc<KIND, ChunkT, 4, 2, false><<<dim3(gx4, gy16), 128, 0, s>>>(w, xq, Y, K, N, T, 1);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, typename ChunkT>
inline bool launch_ext_tiled_multi_impl(
    const void* W0, float* Y0, int n0,
    const void* W1, float* Y1, int n1,
    const void* W2, float* Y2, int n2,
    const void* W3, float* Y3, int n3,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    const int n_tot = n0 + n1 + n2 + n3;
    if (!W0 || !Y0 || !X_q8_1 || K <= 0 || (K & 255) != 0 || n_tot <= 0 || T <= 0 || T > 64) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    const unsigned gx64 = static_cast<unsigned>((n_tot + 63) / 64);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    if (T <= 8) {
        k_ext_tiled_multi_intra_sk<KIND, ChunkT, 4, 2, 1><<<dim3(gx64, 1u), 256, 0, s>>>(
            static_cast<const ChunkT*>(W0), Y0, n0, static_cast<const ChunkT*>(W1), Y1, n1,
            static_cast<const ChunkT*>(W2), Y2, n2, static_cast<const ChunkT*>(W3), Y3, n3,
            static_cast<const Q81Block*>(X_q8_1), K, T);
    } else {
        k_ext_tiled_multi_intra_sk<KIND, ChunkT, 4, 2, 2><<<dim3(gx64, gy16), 256, 0, s>>>(
            static_cast<const ChunkT*>(W0), Y0, n0, static_cast<const ChunkT*>(W1), Y1, n1,
            static_cast<const ChunkT*>(W2), Y2, n2, static_cast<const ChunkT*>(W3), Y3, n3,
            static_cast<const Q81Block*>(X_q8_1), K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, typename ChunkT>
inline bool launch_ext_tiled_ffn_gu_impl(
    const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1, int K, int N, int T, cudaStream_t s) {
    if (!Wg || !Wu || !X_q8_1 || !Y_q8_1 || K <= 0 || (K & 255) != 0 || N <= 0 || (N & 31) != 0 || T <= 0 || T > 64) return false;
    const unsigned gx32 = static_cast<unsigned>(N >> 5);
    const unsigned gy16 = static_cast<unsigned>((T + 15) >> 4);
    if (T <= 8) {
        k_ext_tiled_ffn_gu_q8_1<KIND, ChunkT, 1><<<dim3(gx32, 1u), 128, 0, s>>>(
            static_cast<const ChunkT*>(Wg), static_cast<const ChunkT*>(Wu),
            static_cast<const Q81Block*>(X_q8_1), static_cast<Q81Block*>(Y_q8_1), K, N, T);
    } else {
        k_ext_tiled_ffn_gu_q8_1<KIND, ChunkT, 2><<<dim3(gx32, gy16), 128, 0, s>>>(
            static_cast<const ChunkT*>(Wg), static_cast<const ChunkT*>(Wu),
            static_cast<const Q81Block*>(X_q8_1), static_cast<Q81Block*>(Y_q8_1), K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int KIND, typename ChunkT>
inline bool launch_ext_tiled_gemv_impl(
    const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    if (!W || !X_q8_1 || !Y || K <= 0 || (K & 255) != 0 || N <= 0 || T <= 0 || T > 3) return false;
    const unsigned grid = static_cast<unsigned>((((N + 15) >> 4) + 3) >> 2);
    if (T == 1) k_ext_tiled_gemv<KIND, ChunkT, 1><<<grid, 128, 0, s>>>(static_cast<const ChunkT*>(W), static_cast<const Q81Block*>(X_q8_1), Y, K, N, 1);
    else if (T == 2) k_ext_tiled_gemv<KIND, ChunkT, 2><<<grid, 128, 0, s>>>(static_cast<const ChunkT*>(W), static_cast<const Q81Block*>(X_q8_1), Y, K, N, 2);
    else k_ext_tiled_gemv<KIND, ChunkT, 3><<<grid, 128, 0, s>>>(static_cast<const ChunkT*>(W), static_cast<const Q81Block*>(X_q8_1), Y, K, N, 3);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace detail

// ---- Public Launch API ----

inline bool repack_ext_to_tiled(int kind, const void* src, void* dst, int K, int N, cudaStream_t s) {
    if (!src || !dst || K <= 0 || (K & 255) != 0 || N <= 0 || (N & 15) != 0) return false;
    const dim3 grid(static_cast<unsigned>(N >> 4), static_cast<unsigned>(K >> 8));
    switch (kind) {
    case kQ5K:    detail::k_repack_q5k_to_tiled<<<grid, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<Q5KTiledChunk*>(dst), K, N); break;
    case kIQ3S:   detail::k_repack_iq3s_to_tiled<<<grid, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ3STiledChunk*>(dst), K, N); break;
    case kIQ3XXS: detail::k_repack_iq3xxs_to_tiled<<<grid, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ3XXSTiledChunk*>(dst), K, N); break;
    case kIQ2S:   detail::k_repack_iq2s_to_tiled<<<grid, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ2STiledChunk*>(dst), K, N); break;
    case kIQ2XS:  detail::k_repack_iq2xs_to_tiled<<<grid, 32, 0, s>>>(static_cast<const uint8_t*>(src), static_cast<IQ2XSTiledChunk*>(dst), K, N); break;
    default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ext_tiled_tc(
    int kind, const void* W, const void* X_q8_1, float* Y, float* part_buf, size_t part_floats,
    int K, int N, int T, int sm_count, cudaStream_t s) {
    switch (kind) {
    case kQ5K:    return detail::launch_ext_tiled_tc_impl<kQ5K, Q5KTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, sm_count, s);
    case kIQ3S:   return detail::launch_ext_tiled_tc_impl<kIQ3S, IQ3STiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, sm_count, s);
    case kIQ3XXS: return detail::launch_ext_tiled_tc_impl<kIQ3XXS, IQ3XXSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, sm_count, s);
    case kIQ2S:   return detail::launch_ext_tiled_tc_impl<kIQ2S, IQ2STiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, sm_count, s);
    case kIQ2XS:  return detail::launch_ext_tiled_tc_impl<kIQ2XS, IQ2XSTiledChunk>(W, X_q8_1, Y, part_buf, part_floats, K, N, T, sm_count, s);
    default: return false;
    }
}

inline bool launch_any_tiled_ffn_gu_tc(
    int kind, const void* Wg, const void* Wu, const void* X_q8_1, void* Y_q8_1, int K, int N, int T, cudaStream_t s) {
    if (kind == tiled86::kQ6K) {
        return detail::launch_ext_tiled_ffn_gu_impl<tiled86::kQ6K, tiled86::Q6KTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    }
    if (tiled86::is_inplace_tiled(kind)) {
        return tiled86::launch_tiled_ffn_gu_tc(kind, Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    }
    switch (kind) {
    case kQ5K:    return detail::launch_ext_tiled_ffn_gu_impl<kQ5K, Q5KTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kIQ3S:   return detail::launch_ext_tiled_ffn_gu_impl<kIQ3S, IQ3STiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kIQ3XXS: return detail::launch_ext_tiled_ffn_gu_impl<kIQ3XXS, IQ3XXSTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kIQ2S:   return detail::launch_ext_tiled_ffn_gu_impl<kIQ2S, IQ2STiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    case kIQ2XS:  return detail::launch_ext_tiled_ffn_gu_impl<kIQ2XS, IQ2XSTiledChunk>(Wg, Wu, X_q8_1, Y_q8_1, K, N, T, s);
    default: return false;
    }
}

inline bool launch_any_tiled_multi_tc(
    int kind,
    const void* W0, float* Y0, int n0,
    const void* W1, float* Y1, int n1,
    const void* W2, float* Y2, int n2,
    const void* W3, float* Y3, int n3,
    const void* X_q8_1, int K, int T, cudaStream_t s) {
    if (kind == tiled86::kQ4K) {
        return tiled86::launch_q4k_tiled_multi_tc(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    }
    if (kind == tiled86::kQ6K) {
        return detail::launch_ext_tiled_multi_impl<tiled86::kQ6K, tiled86::Q6KTiledChunk>(
            W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    }
    switch (kind) {
    case kQ5K:    return detail::launch_ext_tiled_multi_impl<kQ5K, Q5KTiledChunk>(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    case kIQ3S:   return detail::launch_ext_tiled_multi_impl<kIQ3S, IQ3STiledChunk>(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    case kIQ3XXS: return detail::launch_ext_tiled_multi_impl<kIQ3XXS, IQ3XXSTiledChunk>(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    case kIQ2S:   return detail::launch_ext_tiled_multi_impl<kIQ2S, IQ2STiledChunk>(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    case kIQ2XS:  return detail::launch_ext_tiled_multi_impl<kIQ2XS, IQ2XSTiledChunk>(W0, Y0, n0, W1, Y1, n1, W2, Y2, n2, W3, Y3, n3, X_q8_1, K, T, s);
    default:
        if (W2 == nullptr && W3 == nullptr && tiled86::is_inplace_tiled(kind)) {
            return tiled86::launch_tiled_pair_tc(kind, W0, Y0, n0, W1, Y1, n1, X_q8_1, K, T, s);
        }
        return false;
    }
}

inline bool launch_ext_tiled_gemv(
    int kind, const void* W, const void* X_q8_1, float* Y, int K, int N, int T, cudaStream_t s) {
    switch (kind) {
    case kQ5K:    return detail::launch_ext_tiled_gemv_impl<kQ5K, Q5KTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ3S:   return detail::launch_ext_tiled_gemv_impl<kIQ3S, IQ3STiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ3XXS: return detail::launch_ext_tiled_gemv_impl<kIQ3XXS, IQ3XXSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ2S:   return detail::launch_ext_tiled_gemv_impl<kIQ2S, IQ2STiledChunk>(W, X_q8_1, Y, K, N, T, s);
    case kIQ2XS:  return detail::launch_ext_tiled_gemv_impl<kIQ2XS, IQ2XSTiledChunk>(W, X_q8_1, Y, K, N, T, s);
    default: return false;
    }
}

inline bool launch_q6k_tiled_ffn_gu_gemv(
    const void* Wg, const void* Wu, const void* X_q8_1, float* out_f32, void* out_q8_1,
    int K, int N, int T, bool write_q8, cudaStream_t s) {
    if (!Wg || !Wu || !X_q8_1 || K <= 0 || (K & 255) != 0 || N <= 0 || (N & 31) != 0 || T <= 0 || T > 3) return false;
    const unsigned grid = static_cast<unsigned>(N >> 5);
    if (T == 1) detail::k_q6k_tiled_ffn_gu_gemv<1><<<grid, 128, 0, s>>>(static_cast<const tiled86::Q6KTiledChunk*>(Wg), static_cast<const tiled86::Q6KTiledChunk*>(Wu), static_cast<const detail::Q81Block*>(X_q8_1), out_f32, static_cast<detail::Q81Block*>(out_q8_1), K, N, 1, write_q8);
    else if (T == 2) detail::k_q6k_tiled_ffn_gu_gemv<2><<<grid, 128, 0, s>>>(static_cast<const tiled86::Q6KTiledChunk*>(Wg), static_cast<const tiled86::Q6KTiledChunk*>(Wu), static_cast<const detail::Q81Block*>(X_q8_1), out_f32, static_cast<detail::Q81Block*>(out_q8_1), K, N, 2, write_q8);
    else detail::k_q6k_tiled_ffn_gu_gemv<3><<<grid, 128, 0, s>>>(static_cast<const tiled86::Q6KTiledChunk*>(Wg), static_cast<const tiled86::Q6KTiledChunk*>(Wu), static_cast<const detail::Q81Block*>(X_q8_1), out_f32, static_cast<detail::Q81Block*>(out_q8_1), K, N, 3, write_q8);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace strata::glimmer::tiled_ext
