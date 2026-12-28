// Strata's own prompt GEMM for the Hy4-Flash GGUF engine (clean-room: written from FORMAT-SPEC.md, act_format.hpp
// (rule E) and the call contracts of prompt_gemm.hpp; no third-party kernel source was read).
//
// Shape of the computation. For each weight matrix z (w_rows x w_cols, in GGUF Q4_K / Q6_K / Q8_0 blocks, read in
// place and never past its end) and each activation row r in [bounds[z], bounds[z+1]):
//     dst[ids[r] * ld_dst + j] = sum over the 32-value activation blocks b of
//         Q8_0 : d_w * d_a * isum_b
//         Q4_K : (d * sc_j) * d_a * isum_b  -  (dmin * m_j) * s_a           (j = the 32-value sub-block)
//         Q6_K : d_a * ( (d * sc_lo) * isum_lo + (d * sc_hi) * isum_hi )     (two 16-value halves)
// with isum the EXACT int32 sum of weight-quant x activation-quant over the block (int8 tensor-core mma on sm_80+,
// dp4a on sm_61..sm_79), and the float scales applied in fp32 in one fixed order (block 0, 1, 2, ...): every output
// element runs the same instruction sequence whatever tile, configuration, path or batch it lands in, so a row's bits
// do not depend on its batch-mates.
//
// Tile: BM weight rows x BN activation rows; each CTA walks K in stages of 256 values (8 activation blocks), staging
//  - the weight rows' raw GGUF bytes into shared memory (Q4_K / Q6_K as they are, Q8_0 re-packed so that each block's
//    quants are 4-byte aligned), plus per-(row, block) float factors decoded from the block headers,
//  - the activation rows' blocks (d, s, 32 quants) into shared memory.
// The mma fragments are then built from the shared copies (nibble / 6-bit expansion happens in registers).
#include "prompt_gemm.hpp"
#include "pgemm_tc_legacy.cuh"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "own/act_format.hpp"

namespace strata::hy4_flash::pgemm {

namespace {

namespace iqtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

__device__ __forceinline__ std::uint32_t ksigns8_pg(std::uint32_t v) {
    v &= 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
}

__device__ __forceinline__ std::uint32_t sgn4_pg(std::uint32_t g, std::uint32_t b) {
    const std::uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return __vadd4(g ^ (lo * 255u), lo);
}

__device__ __forceinline__ std::uint32_t rd32_s(const std::uint32_t* wr, int byte_off) {
    const int w = byte_off >> 2;
    return (byte_off & 2) ? ((wr[w] >> 16) | (wr[w + 1] << 16)) : wr[w];
}

__device__ __forceinline__ int q3k_scale_pg(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

using own::ActBlock;

constexpr int kStageBlocks = 8;   // activation blocks (32 values) per stage
constexpr int kActWords = 10;     // words per activation block: d, s, 8 quant words
constexpr int kAsw = 84;          // activation row stride in shared words (8 blocks x 10 + 4: conflict-free fragments)

constexpr __host__ __device__ int kBlockBytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ5_K:    return 176;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_XS:  return 74;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ4_NL:  return 18;
        case kTypeIQ3_S:   return 110;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ4_XS:  return 136;
        case kTypeMXFP4:   return 17;
        case kTypeNVFP4:   return 36;
        case kTypeQ1_0:    return 18;
        default:           return 0;
    }
}
constexpr __host__ __device__ int kBlockElems(int type) {
    return (type == kTypeQ8_0 || type == kTypeIQ4_NL || type == kTypeMXFP4) ? 32
         : (type == kTypeNVFP4 ? 64 : (type == kTypeQ1_0 ? 128 : 256));
}
// bytes of one stage (256 elements) of one weight row, and the shared row stride in words
constexpr __host__ __device__ int kStageBytes(int type) {
    return (256 / kBlockElems(type)) * kBlockBytes(type);
}
constexpr __host__ __device__ int kWsw(int type) {
    if (type == kTypeQ6_K) return 60;
    const int nuw = (kStageBytes(type) + 3) / 4;
    return (nuw + 3) & ~3;
}
constexpr __host__ __device__ bool kIsHalf16(int type) {
    return type == kTypeQ6_K || type == kTypeQ3_K || type == kTypeIQ2_XS || type == kTypeIQ2_S || type == kTypeNVFP4;
}
constexpr __host__ __device__ bool kHasMin32(int type) {
    return type == kTypeQ4_K || type == kTypeQ5_K;
}
constexpr __host__ __device__ int kGridBytes(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 256 * 8;
        case kTypeIQ3_XXS: return 256 * 4;
        case kTypeIQ3_S:   return 512 * 4;
        case kTypeIQ2_XS:  return 512 * 8 + 128;
        case kTypeIQ2_S:   return 1024 * 8;
        default:           return 0;
    }
}
constexpr int kDecodeKb = 4;   // half-stage decoded int8 weight tile depth (fits <= 96 KiB SMEM at 128x128 for all formats)

struct TileDesc {
    std::int32_t z;
    std::int32_t tok0;
};

struct Params {
    const std::uint8_t* w;
    std::int64_t w_rows;
    std::int64_t row_bytes;
    std::size_t expert_bytes;
    int kb_total;               // K / 32
    const std::uint8_t* xq;
    std::int64_t act_row_bytes;
    const std::int32_t* bounds;
    const std::int32_t* ids;
    const TileDesc* tiles;      // optional compact (expert, tok0) tile list indexed by blockIdx.y
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ float h2f_b(const std::uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8))));
}
__device__ __forceinline__ std::uint32_t su32_2(const std::uint32_t* wr, int off) {
    const int wi = off >> 2;
    return (off & 2) ? __funnelshift_r(wr[wi], wr[wi + 1], 16) : wr[wi];
}

__device__ __forceinline__ std::uint32_t ld_u32_unaligned(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
__device__ __forceinline__ std::uint32_t pack_signed_u32_pg(std::uint32_t g, std::uint32_t sign_nibble) {
    const std::uint32_t mask = ((sign_nibble & 1u) ? 0x000000FFu : 0u) |
                               ((sign_nibble & 2u) ? 0x0000FF00u : 0u) |
                               ((sign_nibble & 4u) ? 0x00FF0000u : 0u) |
                               ((sign_nibble & 8u) ? 0xFF000000u : 0u);
    return __vadd4(g ^ mask, mask & 0x01010101u);
}
__device__ __forceinline__ float pg_ue4m3_half(std::uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return 0.5f * ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.f;
    return 0.5f * ldexpf(1.f + static_cast<float>(m) / 8.f, e - 7);
}

__device__ __forceinline__ int dp4a_(std::uint32_t a, std::uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    for (int i = 0; i < 4; ++i)
        c += static_cast<int>(static_cast<std::int8_t>(a >> (8 * i))) * static_cast<int>(static_cast<std::int8_t>(b >> (8 * i)));
    return c;
#endif
}

/// The 4 weight quants (as int8x4) of block `kb`, values 4*widx..4*widx+3, from the shared row `wr`.
/// When `sGrid != nullptr` (SMEM codebook loaded on both MMA and Pascal sm_61 !MMA paths), IQ lookups hit SMEM!
template <int TYPE>
__device__ __forceinline__ std::uint32_t wword(const std::uint32_t* wr, int kb, int widx,
                                               const std::uint8_t* sGrid = nullptr) {
    const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
    if constexpr (TYPE == kTypeQ8_0) {
        return su32_2(wr, kb * 34 + 2 + 4 * widx);
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t raw = wr[4 + 8 * (kb >> 1) + widx];
        return (raw >> (4 * (kb & 1))) & 0x0f0f0f0fu;
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n = kb >> 2, qj = kb & 3;
        const std::uint32_t ql = (wr[8 + 8 * n + widx] >> (2 * qj)) & 0x03030303u;
        const std::uint32_t neg = ((~wr[widx]) >> (4 * n + qj)) & 0x01010101u;
        return ql | (neg * 0xFCu);
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint32_t a0 = rd32_s(wr, 2 + 8 * kb);
        const std::uint32_t a1 = rd32_s(wr, 2 + 8 * kb + 4);
        const int l = widx >> 1, hi4 = widx & 1;
        const auto* grid = sGrid ? reinterpret_cast<const std::uint64_t*>(sGrid) : iqtab::iq2xxs_grid;
        const uint64_t g64 = grid[(a0 >> (8 * l)) & 255u];
        const std::uint32_t sg = ksigns8_pg(a1 >> (7 * l));
        return sgn4_pg(hi4 ? static_cast<std::uint32_t>(g64 >> 32) : static_cast<std::uint32_t>(g64), hi4 ? (sg >> 4) : sg);
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const int l = widx >> 1, hi4 = widx & 1;
        const std::uint32_t w32 = rd32_s(wr, 2 + 8 * kb + 4 * (l >> 1));
        const std::uint32_t gidx = (w32 >> (16 * (l & 1) + 8 * hi4)) & 255u;
        const std::uint32_t aux = rd32_s(wr, 66 + 4 * kb);
        const std::uint32_t sg = ksigns8_pg(aux >> (7 * l));
        const auto* grid = sGrid ? reinterpret_cast<const std::uint32_t*>(sGrid) : iqtab::iq3xxs_grid;
        return sgn4_pg(grid[gidx], hi4 ? (sg >> 4) : sg);
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2, p = kb & 3, h = widx >> 2, t = widx & 3;
        const std::uint32_t ql = wr[16 * n + 8 * (p & 1) + 4 * h + t];
        const std::uint32_t qh = wr[32 + 8 * n + 4 * h + t];
        const std::uint32_t v = ((ql >> (4 * (p >> 1))) & 0x0f0f0f0fu) | (((qh >> (2 * p)) & 0x03030303u) << 4);
        return __vsub4(v, 0x20202020u);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const int n128 = kb >> 2, sub = kb & 3;
        const std::uint32_t raw = wr[4 + 8 * n128 + widx];
        return (raw >> (2 * sub)) & 0x03030303u;
    } else if constexpr (TYPE == kTypeQ5_K) {
        const std::uint32_t ql = wr[12 + 8 * (kb >> 1) + widx];
        const std::uint32_t lo4 = (ql >> (4 * (kb & 1))) & 0x0f0f0f0fu;
        const std::uint32_t hi = ((wr[4 + widx] >> kb) & 0x01010101u) << 4;
        return lo4 | hi;
    } else if constexpr (TYPE == kTypeIQ2_XS) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint8_t* qp = blk + 2 + 8 * kb + 2 * l;
        const std::uint16_t q16 = static_cast<std::uint16_t>(qp[0] | (unsigned(qp[1]) << 8));
        const auto* grid = sGrid ? reinterpret_cast<const std::uint64_t*>(sGrid) : iqtab::iq2xs_grid;
        const std::uint8_t* ks = sGrid ? (sGrid + 512 * 8) : iqtab::ksigns_iq2xs;
        const std::uint64_t g64 = grid[q16 & 511u];
        const std::uint32_t sn = ks[q16 >> 9];
        return half == 0 ? pack_signed_u32_pg(static_cast<std::uint32_t>(g64), sn & 0x0Fu)
                         : pack_signed_u32_pg(static_cast<std::uint32_t>(g64 >> 32), sn >> 4);
    } else if constexpr (TYPE == kTypeIQ4_NL) {
        const std::uint8_t* q = blk + 18 * kb + 2 + 4 * (widx & 3);
        const int sh = (widx < 4) ? 0 : 4;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[0] >> sh) & 0x0Fu])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[1] >> sh) & 0x0Fu])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[2] >> sh) & 0x0Fu])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[3] >> sh) & 0x0Fu])) << 24);
    } else if constexpr (TYPE == kTypeIQ3_S) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint32_t qh_b = blk[66 + kb];
        const int idx = blk[2 + 8 * kb + widx] | ((qh_b << (8 - widx)) & 0x100u);
        const std::uint32_t sn = blk[74 + 4 * kb + l];
        const auto* grid = sGrid ? reinterpret_cast<const std::uint32_t*>(sGrid) : iqtab::iq3s_grid;
        return pack_signed_u32_pg(grid[idx], half == 0 ? (sn & 0x0Fu) : (sn >> 4));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint32_t qh_b = blk[66 + kb];
        const int idx = blk[2 + 4 * kb + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
        const auto* grid = sGrid ? reinterpret_cast<const std::uint64_t*>(sGrid) : iqtab::iq2s_grid;
        const std::uint64_t g64 = grid[idx];
        const std::uint32_t sn = blk[34 + 4 * kb + l];
        return half == 0 ? pack_signed_u32_pg(static_cast<std::uint32_t>(g64), sn & 0x0Fu)
                         : pack_signed_u32_pg(static_cast<std::uint32_t>(g64 >> 32), sn >> 4);
    } else if constexpr (TYPE == kTypeIQ4_XS) {
        const std::uint8_t* q = blk + 8 + 16 * kb + 4 * (widx & 3);
        const int sh = (widx < 4) ? 0 : 4;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[0] >> sh) & 0x0Fu])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[1] >> sh) & 0x0Fu])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[2] >> sh) & 0x0Fu])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_iq4nl[(q[3] >> sh) & 0x0Fu])) << 24);
    } else if constexpr (TYPE == kTypeMXFP4) {
        const std::uint8_t* q = blk + 17 * kb + 1 + 4 * (widx & 3);
        const int sh = (widx < 4) ? 0 : 4;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[0] >> sh) & 0x0Fu])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[1] >> sh) & 0x0Fu])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[2] >> sh) & 0x0Fu])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[3] >> sh) & 0x0Fu])) << 24);
    } else if constexpr (TYPE == kTypeQ1_0) {
        // 2 blocks of 18 bytes (128 elems each) per 256-elem stage; bit=1 -> +1 (0x01), bit=0 -> -1 (0xFF).
        const int qb = kb >> 2, g = kb & 3;
        const std::uint8_t byte_val = blk[qb * 18 + 2 + 4 * g + (widx >> 1)];
        const std::uint32_t nib = (widx & 1) ? (byte_val >> 4) : (byte_val & 0x0Fu);
        const std::uint32_t z = (~nib) & 0x0Fu;
        const std::uint32_t z01 = (z * 0x00204081u) & 0x01010101u;
        return (z01 * 0xFEu) | 0x01010101u;
    } else {
        // kTypeNVFP4: 4 blocks of 36 bytes (64 elems each) per stage
        const int b = kb >> 1, h = kb & 1;
        const int sub16 = widx >> 2, hi_nib = (widx >> 1) & 1, j0 = (widx & 1) * 4;
        const std::uint8_t* q = blk + 36 * b + 4 + 16 * h + 8 * sub16 + j0;
        const int sh = hi_nib ? 4 : 0;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[0] >> sh) & 0x0Fu])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[1] >> sh) & 0x0Fu])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[2] >> sh) & 0x0Fu])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[3] >> sh) & 0x0Fu])) << 24);
    }
}

/// One block's contribution to one output element. The only place the float scales are applied.
template <int TYPE>
__device__ __forceinline__ void elem(float& F, int isum, float f1, float f2, float da, float sa) {
    const float p = __fmul_rn(f1, da);
    F = __fmaf_rn(__int2float_rn(isum), p, F);
    if constexpr (kHasMin32(TYPE)) F = __fmaf_rn(-f2, sa, F);
}
/// 16-value half (Q6_K, Q3_K, IQ2_XS, IQ2_S, NVFP4).
__device__ __forceinline__ void elem6(float& F, int isum, float f1, float da) {
    F = __fmaf_rn(__int2float_rn(isum), __fmul_rn(f1, da), F);
}
/// Q2_K: one 16-value half with its own min term.
__device__ __forceinline__ void elem2k(float& F, int isum, int qsum, float f1, float f2, float da) {
    F = __fmaf_rn(__int2float_rn(isum), __fmul_rn(f1, da), F);
    F = __fmaf_rn(-__int2float_rn(qsum), __fmul_rn(f2, da), F);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_k32(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

template <int TYPE>
__device__ __forceinline__ void load_sgrid(std::uint8_t* sGrid, int tid, int nt) {
    if constexpr (TYPE == kTypeIQ2_XXS) {
        auto* dst = reinterpret_cast<std::uint64_t*>(sGrid);
        for (int i = tid; i < 256; i += nt) dst[i] = iqtab::iq2xxs_grid[i];
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        auto* dst = reinterpret_cast<std::uint32_t*>(sGrid);
        for (int i = tid; i < 256; i += nt) dst[i] = iqtab::iq3xxs_grid[i];
    } else if constexpr (TYPE == kTypeIQ3_S) {
        auto* dst = reinterpret_cast<std::uint32_t*>(sGrid);
        for (int i = tid; i < 512; i += nt) dst[i] = iqtab::iq3s_grid[i];
    } else if constexpr (TYPE == kTypeIQ2_S) {
        auto* dst = reinterpret_cast<std::uint64_t*>(sGrid);
        for (int i = tid; i < 1024; i += nt) dst[i] = iqtab::iq2s_grid[i];
    } else if constexpr (TYPE == kTypeIQ2_XS) {
        auto* dst = reinterpret_cast<std::uint64_t*>(sGrid);
        for (int i = tid; i < 512; i += nt) dst[i] = iqtab::iq2xs_grid[i];
        std::uint8_t* ks = sGrid + 512 * 8;
        for (int i = tid; i < 128; i += nt) ks[i] = iqtab::ksigns_iq2xs[i];
    }
}

/// Cooperatively decode all 8 int8x4 words (32 elements) of one (row, kb) block into XOR-swizzled shared memory `dst_row`.
/// Uses shared-memory codebooks for IQ formats and decodes paired 64-bit grid entries once per 8 elements (0-ULP identical to wword).
template <int TYPE>
__device__ __forceinline__ void decode_row_kb(const std::uint32_t* wr, int kb, int swz,
                                              const std::uint8_t* sGrid, std::uint32_t* dst_row) {
    if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint32_t a0 = rd32_s(wr, 2 + 8 * kb);
        const std::uint32_t a1 = rd32_s(wr, 2 + 8 * kb + 4);
        const auto* grid = reinterpret_cast<const std::uint64_t*>(sGrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t g64 = grid[(a0 >> (8 * l)) & 255u];
            const std::uint32_t sg = ksigns8_pg(a1 >> (7 * l));
            dst_row[(2 * l) ^ swz]     = sgn4_pg(static_cast<std::uint32_t>(g64), sg);
            dst_row[(2 * l + 1) ^ swz] = sgn4_pg(static_cast<std::uint32_t>(g64 >> 32), sg >> 4);
        }
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
        const std::uint32_t qh_b = blk[66 + kb];
        const auto* grid = reinterpret_cast<const std::uint64_t*>(sGrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = blk[2 + 4 * kb + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
            const std::uint64_t g64 = grid[idx];
            const std::uint32_t sn = blk[34 + 4 * kb + l];
            dst_row[(2 * l) ^ swz]     = sgn4_pg(static_cast<std::uint32_t>(g64), sn);
            dst_row[(2 * l + 1) ^ swz] = sgn4_pg(static_cast<std::uint32_t>(g64 >> 32), sn >> 4);
        }
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const std::uint32_t w0 = rd32_s(wr, 2 + 8 * kb);
        const std::uint32_t w1 = rd32_s(wr, 2 + 8 * kb + 4);
        const std::uint32_t aux = rd32_s(wr, 66 + 4 * kb);
        const auto* grid = reinterpret_cast<const std::uint32_t*>(sGrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t w32 = (l < 2) ? w0 : w1;
            const int sh = 16 * (l & 1);
            const std::uint32_t sg = ksigns8_pg(aux >> (7 * l));
            dst_row[(2 * l) ^ swz]     = sgn4_pg(grid[(w32 >> sh) & 255u], sg);
            dst_row[(2 * l + 1) ^ swz] = sgn4_pg(grid[(w32 >> (sh + 8)) & 255u], sg >> 4);
        }
    } else if constexpr (TYPE == kTypeIQ3_S) {
        const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
        const std::uint32_t qh_b = blk[66 + kb];
        const auto* grid = reinterpret_cast<const std::uint32_t*>(sGrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t sn = blk[74 + 4 * kb + l];
            const int i0 = blk[2 + 8 * kb + 2 * l]     | ((qh_b << (8 - 2 * l)) & 0x100u);
            const int i1 = blk[2 + 8 * kb + 2 * l + 1] | ((qh_b << (7 - 2 * l)) & 0x100u);
            dst_row[(2 * l) ^ swz]     = sgn4_pg(grid[i0], sn);
            dst_row[(2 * l + 1) ^ swz] = sgn4_pg(grid[i1], sn >> 4);
        }
    } else if constexpr (TYPE == kTypeIQ2_XS) {
        const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
        const auto* grid = reinterpret_cast<const std::uint64_t*>(sGrid);
        const std::uint8_t* ks = sGrid + 512 * 8;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t* qp = blk + 2 + 8 * kb + 2 * l;
            const std::uint16_t q16 = static_cast<std::uint16_t>(qp[0] | (unsigned(qp[1]) << 8));
            const std::uint64_t g64 = grid[q16 & 511u];
            const std::uint32_t sn = ks[q16 >> 9];
            dst_row[(2 * l) ^ swz]     = sgn4_pg(static_cast<std::uint32_t>(g64), sn);
            dst_row[(2 * l + 1) ^ swz] = sgn4_pg(static_cast<std::uint32_t>(g64 >> 32), sn >> 4);
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t* qbase = wr + 4 + 8 * (kb >> 1);
        const int sh = 4 * (kb & 1);
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
            dst_row[widx ^ swz] = (qbase[widx] >> sh) & 0x0f0f0f0fu;
        }
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n = kb >> 2, qj = kb & 3;
        const std::uint32_t* qbase = wr + 8 + 8 * n;
        const int sh_l = 2 * qj, sh_h = 4 * n + qj;
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
            const std::uint32_t ql = (qbase[widx] >> sh_l) & 0x03030303u;
            const std::uint32_t neg = ((~wr[widx]) >> sh_h) & 0x01010101u;
            dst_row[widx ^ swz] = ql | (neg * 0xFCu);
        }
    } else if constexpr (TYPE == kTypeQ2_K) {
        const int n128 = kb >> 2, sub = kb & 3;
        const std::uint32_t* qbase = wr + 4 + 8 * n128;
        const int sh = 2 * sub;
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
            dst_row[widx ^ swz] = (qbase[widx] >> sh) & 0x03030303u;
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2, p = kb & 3;
        const int ql_sh = 4 * (p >> 1), qh_sh = 2 * p;
        const std::uint32_t* ql_base = wr + 16 * n + 8 * (p & 1);
        const std::uint32_t* qh_base = wr + 32 + 8 * n;
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
            const std::uint32_t v = ((ql_base[widx] >> ql_sh) & 0x0f0f0f0fu) | (((qh_base[widx] >> qh_sh) & 0x03030303u) << 4);
            dst_row[widx ^ swz] = __vsub4(v, 0x20202020u);
        }
    } else {
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
            dst_row[widx ^ swz] = wword<TYPE>(wr, kb, widx);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_4(void* smem_ptr, const void* gmem_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}
#endif

template <int TYPE, int BM, int BN, bool MMA>
struct Smem {
    static constexpr bool use_swd = MMA && (TYPE != kTypeQ8_0);
    // A2: Decouple SMEM codebook `sGrid` from `MMA` so Pascal sm_61 (`!MMA`) gets fast SMEM IQ lookups
    // (total <= 38.0 KiB at 64x64 IQ2_S, well within Pascal's 48 KiB SMEM limit!).
    static constexpr bool use_sgrid = (kGridBytes(TYPE) > 0);
    static constexpr int words_w = BM * kWsw(TYPE);
    static constexpr int words_a = BN * kAsw;
    static constexpr int words_wd = use_swd ? (kDecodeKb * BM * 8) : 0;
    static constexpr std::size_t wf_bytes = (TYPE == kTypeQ2_K ? 16u : 8u) * kStageBlocks * BM;
    static constexpr std::size_t grid_bytes = use_sgrid ? static_cast<std::size_t>(kGridBytes(TYPE)) : 0u;
    static constexpr std::size_t bytes = 4u * (words_w + words_a + words_wd) + wf_bytes + grid_bytes;
};

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
pg_kernel(const Params p) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int WSW = kWsw(TYPE);
    constexpr int SB = kStageBytes(TYPE);
    constexpr bool USE_SWD = Smem<TYPE, BM, BN, MMA>::use_swd;
    constexpr bool USE_SGRID = Smem<TYPE, BM, BN, MMA>::use_sgrid;
    using WfT = typename std::conditional<TYPE == kTypeQ2_K, float4, float2>::type;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::uint32_t* sW = reinterpret_cast<std::uint32_t*>(smem_raw);   // raw GGUF words of BM row-stages
    std::uint32_t* sA = sW + BM * WSW;                                 // raw activation words of BN row-stages (kActWords per block)
    WfT* sWf = reinterpret_cast<WfT*>(sA + BN * kAsw);                 // [kb][BM] weight factors
    std::uint32_t* sWd = reinterpret_cast<std::uint32_t*>(sWf + kStageBlocks * BM);
    std::uint8_t* sGrid = reinterpret_cast<std::uint8_t*>(sWd + (USE_SWD ? (kDecodeKb * BM * 8) : 0));

    const int z = p.tiles != nullptr ? p.tiles[blockIdx.y].z : static_cast<int>(blockIdx.z);
    const int tok0 = p.tiles != nullptr ? p.tiles[blockIdx.y].tok0 : static_cast<int>(blockIdx.y) * BN;
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    if (tok0 >= rows) return;
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;

    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int wm = wid / (BN / WN), wn = wid % (BN / WN);
    const std::uint8_t* wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    const std::uint8_t* xbase = p.xq + static_cast<std::int64_t>(row0 + tok0) * p.act_row_bytes;

    if constexpr (USE_SGRID) {
        load_sgrid<TYPE>(sGrid, tid, NT);
    }

    constexpr int NACC = WM * WN / 32;
    float F[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) F[i] = 0.f;

    const int nstage = (p.kb_total + kStageBlocks - 1) / kStageBlocks;
    const bool vec_a_ok = ((reinterpret_cast<std::uintptr_t>(p.xq) & 15u) == 0u) && ((p.act_row_bytes & 15) == 0);

    // Stage directly from global memory into shared memory via sm_80+ hardware cp.async (0 register footprint,
    // 100% overlapped in-flight memory-level parallelism, 0 bytes stack frame / 0 register spills).
    constexpr int NUW = (SB + 3) / 4;
    constexpr int ITW = (BM * NUW + NT - 1) / NT;
    constexpr int ITA4 = (BN * 20 + NT - 1) / NT;
    const bool w_al16  = ((SB & 15) == 0) && ((reinterpret_cast<std::uintptr_t>(wbase) & 15u) == 0u) && ((p.row_bytes & 15) == 0);
    const bool w_al4   = ((SB & 3) == 0)  && ((reinterpret_cast<std::uintptr_t>(wbase) & 3u) == 0u)  && ((p.row_bytes & 3) == 0);
    const bool w_al2_4 = ((SB & 3) == 2)  && ((reinterpret_cast<std::uintptr_t>(wbase) & 3u) == 0u)  && ((p.row_bytes & 3) == 0);
    const auto load_stage = [&](auto full, int kt_, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        bool issued_cp = false;
        bool need_shift2 = false;
        if constexpr (FULL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr ((SB & 15) == 0) {
                if (w_al16) {
                    constexpr int NU4 = SB / 16;
                    constexpr int ITW4 = (BM * NU4 + NT - 1) / NT;
                    auto* sW4 = reinterpret_cast<uint4*>(sW);
                    constexpr int WSW4 = WSW / 4;
#pragma unroll
                    for (int i = 0; i < ITW4; ++i) {
                        const int u = tid + i * NT;
                        if (u < BM * NU4) {
                            const int row = u / NU4, w4 = u - row * NU4;
                            const std::int64_t jr = j0 + row;
                            if (jr < p.w_rows) {
                                cp_async_16(&sW4[row * WSW4 + w4],
                                            wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 16 * w4);
                            } else {
                                sW4[row * WSW4 + w4] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                    issued_cp = true;
                }
            }
            if constexpr ((SB & 3) == 0) {
                if (!issued_cp && w_al4) {
#pragma unroll
                    for (int i = 0; i < ITW; ++i) {
                        const int u = tid + i * NT;
                        if (u < BM * NUW) {
                            const int row = u / NUW, w = u - row * NUW;
                            const std::int64_t jr = j0 + row;
                            if (jr < p.w_rows) {
                                cp_async_4(&sW[row * WSW + w],
                                           wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w);
                            } else {
                                sW[row * WSW + w] = 0u;
                            }
                        }
                    }
                    issued_cp = true;
                }
            } else if constexpr ((SB & 3) == 2) {
                // Formats with SB % 4 == 2 (IQ2_XXS/XS/S, IQ3_XXS/S, Q3_K, Q6_K): when row_bytes % 4 == 0,
                // even kt is 4-byte aligned (cp_async_4 for w < NUW-1 + ld16 tail), and odd kt is 4-byte aligned
                // at ptr - 2 (strictly in bounds since kt >= 1 and (ptr - 2) + 4*NUW == ptr + SB) followed by
                // an in-SMEM 2-byte funnelshift after cp_async_wait_all.
                if (w_al2_4) {
                    const bool odd_kt = (kt_ & 1) != 0;
                    if (!odd_kt) {
#pragma unroll
                        for (int i = 0; i < ITW; ++i) {
                            const int u = tid + i * NT;
                            if (u < BM * NUW) {
                                const int row = u / NUW, w = u - row * NUW;
                                const std::int64_t jr = j0 + row;
                                if (jr < p.w_rows) {
                                    const std::uint8_t* ptr =
                                        wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                                    if (w < NUW - 1) cp_async_4(&sW[row * WSW + w], ptr);
                                    else sW[row * WSW + w] = ld16(ptr);
                                } else {
                                    sW[row * WSW + w] = 0u;
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < ITW; ++i) {
                            const int u = tid + i * NT;
                            if (u < BM * NUW) {
                                const int row = u / NUW, w = u - row * NUW;
                                const std::int64_t jr = j0 + row;
                                if (jr < p.w_rows) {
                                    const std::uint8_t* ptr =
                                        wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB - 2 + 4 * w;
                                    cp_async_4(&sW[row * WSW + w], ptr);
                                } else {
                                    sW[row * WSW + w] = 0u;
                                }
                            }
                        }
                        need_shift2 = true;
                    }
                    issued_cp = true;
                }
            }
            if (!issued_cp)
#endif
            {
#pragma unroll
                for (int i = 0; i < ITW; ++i) {
                    const int u = tid + i * NT;
                    if (u < BM * NUW) {
                        const int row = u / NUW, w = u - row * NUW;
                        const std::int64_t jr = j0 + row;
                        std::uint32_t v = 0;
                        if (jr < p.w_rows) {
                            const std::uint8_t* ptr = wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                            if (4 * w + 4 <= SB) {
                                const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(ptr);
                                if ((a & 3) == 0) v = __ldg(reinterpret_cast<const std::uint32_t*>(ptr));
                                else if ((a & 1) == 0) v = ld16(ptr) | (ld16(ptr + 2) << 16);
                                else v = ld_u32_unaligned(ptr);
                            } else {
                                const int rem = SB - 4 * w;
                                if (rem == 2 && (reinterpret_cast<std::uintptr_t>(ptr) & 1) == 0) {
                                    v = ld16(ptr);
                                } else {
                                    for (int bi = 0; bi < rem; ++bi) v |= static_cast<std::uint32_t>(ptr[bi]) << (8 * bi);
                                }
                            }
                        }
                        sW[row * WSW + w] = v;
                    }
                }
            }
        } else {
            const int nb_bytes = ((nb_ * 32) / kBlockElems(TYPE)) * kBlockBytes(TYPE);
            const int nu = (nb_bytes + 3) >> 2;
            const int total_w = BM * nu;
            for (int u = tid; u < total_w; u += NT) {
                const int row = u / nu, w = u - row * nu;
                const std::int64_t jr = j0 + row;
                std::uint32_t v = 0;
                if (jr < p.w_rows) {
                    const std::uint8_t* ptr = wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                    if (4 * w + 4 <= nb_bytes) {
                        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(ptr);
                        if ((a & 3) == 0) v = __ldg(reinterpret_cast<const std::uint32_t*>(ptr));
                        else if ((a & 1) == 0) v = ld16(ptr) | (ld16(ptr + 2) << 16);
                        else v = ld_u32_unaligned(ptr);
                    } else {
                        const int rem = nb_bytes - 4 * w;
                        if (rem == 2 && (reinterpret_cast<std::uintptr_t>(ptr) & 1) == 0) {
                            v = ld16(ptr);
                        } else {
                            for (int bi = 0; bi < rem; ++bi) v |= static_cast<std::uint32_t>(ptr[bi]) << (8 * bi);
                        }
                    }
                }
                sW[row * WSW + w] = v;
            }
        }
        if (FULL && vec_a_ok) {
            auto* sA4 = reinterpret_cast<uint4*>(sA);
            constexpr int ASW4 = kAsw / 4;
#pragma unroll
            for (int i = 0; i < ITA4; ++i) {
                const int u = tid + i * NT;
                if (u < BN * 20) {
                    const int tk = u / 20, wi4 = u - tk * 20;
                    if (tok0 + tk < rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        cp_async_16(&sA4[tk * ASW4 + wi4],
                                    xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                                    static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 16 * wi4);
                        issued_cp = true;
#else
                        sA4[tk * ASW4 + wi4] = __ldg(reinterpret_cast<const uint4*>(
                            xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                            static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 16 * wi4));
#endif
                    } else {
                        sA4[tk * ASW4 + wi4] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
            const int total_a = BN * nw;
            for (int u = tid; u < total_a; u += NT) {
                const int tk = u / nw, wi = u - tk * nw;
                std::uint32_t v = 0;
                if (tok0 + tk < rows)
                    v = __ldg(reinterpret_cast<const std::uint32_t*>(
                        xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                        static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 4 * wi));
                sA[tk * kAsw + wi] = v;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (issued_cp) cp_async_wait_all();
        if constexpr (FULL && (SB & 3) == 2) {
            if (need_shift2) {
                __syncthreads();
                if constexpr (NT == 2 * BM) {
                    constexpr int MID = NUW / 2;
                    const int row = tid >> 1;
                    const int half = tid & 1;
                    std::uint32_t* rw = sW + row * WSW;
                    std::uint32_t cur = rw[half == 0 ? 0 : MID];
                    const std::uint32_t end_nxt = half == 0 ? rw[MID] : 0u;
                    __syncwarp();
                    if (half == 0) {
#pragma unroll
                        for (int w = 0; w < MID - 1; ++w) {
                            const std::uint32_t nxt = rw[w + 1];
                            rw[w] = __funnelshift_r(cur, nxt, 16);
                            cur = nxt;
                        }
                        rw[MID - 1] = __funnelshift_r(cur, end_nxt, 16);
                    } else {
#pragma unroll
                        for (int w = MID; w < NUW - 1; ++w) {
                            const std::uint32_t nxt = rw[w + 1];
                            rw[w] = __funnelshift_r(cur, nxt, 16);
                            cur = nxt;
                        }
                        rw[NUW - 1] = cur >> 16;
                    }
                } else {
                    for (int row = tid; row < BM; row += NT) {
                        std::uint32_t* rw = sW + row * WSW;
                        std::uint32_t cur = rw[0];
                        for (int w = 0; w < NUW - 1; ++w) {
                            const std::uint32_t nxt = rw[w + 1];
                            rw[w] = __funnelshift_r(cur, nxt, 16);
                            cur = nxt;
                        }
                        rw[NUW - 1] = cur >> 16;
                    }
                }
            }
        }
#endif
    };

    for (int kt = 0; kt < nstage; ++kt) {
        const int nb = min(kStageBlocks, p.kb_total - kt * kStageBlocks);
        if (kt > 0) __syncthreads();
        if (nb == kStageBlocks) load_stage(std::true_type{}, kt, nb);
        else load_stage(std::false_type{}, kt, nb);
        __syncthreads();
        // ---- the per-(row, block) factors, from the raw headers
        for (int u = tid; u < BM * nb; u += NT) {
            const int kb = u / BM, row = u - kb * BM;
            const std::uint32_t* wr = sW + row * WSW;
            const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
            if constexpr (TYPE == kTypeQ2_K) {
                const float d = h2f_b(blk + 80);
                const float dmin = h2f_b(blk + 82);
                const int sc0 = blk[2 * kb] & 0x0Fu, m0 = blk[2 * kb] >> 4;
                const int sc1 = blk[2 * kb + 1] & 0x0Fu, m1 = blk[2 * kb + 1] >> 4;
                sWf[kb * BM + row] = make_float4(d * static_cast<float>(sc0), dmin * static_cast<float>(m0),
                                                 d * static_cast<float>(sc1), dmin * static_cast<float>(m1));
            } else {
                float2 f;
                if constexpr (TYPE == kTypeQ8_0) {
                    const int hw = 17 * kb;
                    f = make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>((wr[hw >> 1] >> ((hw & 1) * 16)) & 0xffffu))), 0.f);
                } else if constexpr (TYPE == kTypeQ4_K || TYPE == kTypeQ5_K) {
                    const std::uint32_t w0 = wr[0];
                    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(w0 & 0xffffu)));
                    const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(w0 >> 16)));
                    auto sb = [&](int i) { return (wr[1 + (i >> 2)] >> (8 * (i & 3))) & 0xffu; };
                    int sc, m;
                    if (kb < 4) {
                        sc = static_cast<int>(sb(kb) & 63u);
                        m = static_cast<int>(sb(kb + 4) & 63u);
                    } else {
                        sc = static_cast<int>((sb(kb + 4) & 0x0fu) | ((sb(kb - 4) >> 6) << 4));
                        m = static_cast<int>((sb(kb + 4) >> 4) | ((sb(kb) >> 6) << 4));
                    }
                    f = make_float2(d * static_cast<float>(sc), dmin * static_cast<float>(m));
                } else if constexpr (TYPE == kTypeQ3_K) {
                    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(wr[27] & 0xffffu)));
                    const std::uint8_t* scl = reinterpret_cast<const std::uint8_t*>(wr + 24);
                    const int s0 = q3k_scale_pg(scl, 2 * kb);
                    const int s1 = q3k_scale_pg(scl, 2 * kb + 1);
                    f = make_float2(d * static_cast<float>(s0), d * static_cast<float>(s1));
                } else if constexpr (TYPE == kTypeIQ2_XXS) {
                    const float d = __fmul_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(wr[0] & 0xffffu))), 0.125f);
                    const std::uint32_t a1 = rd32_s(wr, 2 + 8 * kb + 4);
                    const int sc = 2 * static_cast<int>(a1 >> 28) + 1;
                    f = make_float2(__fmul_rn(d, static_cast<float>(sc)), 0.f);
                } else if constexpr (TYPE == kTypeIQ3_XXS) {
                    const float d = __fmul_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(wr[0] & 0xffffu))), 0.25f);
                    const std::uint32_t aux = rd32_s(wr, 66 + 4 * kb);
                    const int sc = 2 * static_cast<int>(aux >> 28) + 1;
                    f = make_float2(__fmul_rn(d, static_cast<float>(sc)), 0.f);
                } else if constexpr (TYPE == kTypeQ6_K) {
                    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(wr[52] & 0xffffu)));
                    const int s0 = static_cast<std::int8_t>((wr[48 + ((2 * kb) >> 2)] >> (8 * ((2 * kb) & 3))) & 0xffu);
                    const int s1 = static_cast<std::int8_t>((wr[48 + ((2 * kb + 1) >> 2)] >> (8 * ((2 * kb + 1) & 3))) & 0xffu);
                    f = make_float2(d * static_cast<float>(s0), d * static_cast<float>(s1));
                } else if constexpr (TYPE == kTypeIQ2_XS) {
                    const float d = h2f_b(blk);
                    const std::uint8_t sc_byte = blk[66 + kb];
                    f = make_float2(d * (0.5f + static_cast<float>(sc_byte & 0x0Fu)) * 0.25f,
                                    d * (0.5f + static_cast<float>(sc_byte >> 4)) * 0.25f);
                } else if constexpr (TYPE == kTypeIQ4_NL) {
                    f = make_float2(h2f_b(blk + 18 * kb), 0.f);
                } else if constexpr (TYPE == kTypeIQ3_S) {
                    const float d = h2f_b(blk);
                    const int sc_nib = (kb & 1) ? (blk[106 + (kb >> 1)] >> 4) : (blk[106 + (kb >> 1)] & 0x0Fu);
                    f = make_float2(d * (1.0f + 2.0f * static_cast<float>(sc_nib)), 0.f);
                } else if constexpr (TYPE == kTypeIQ2_S) {
                    const float d = h2f_b(blk);
                    const std::uint8_t sc_byte = blk[74 + kb];
                    f = make_float2(d * (0.5f + static_cast<float>(sc_byte & 0x0Fu)) * 0.25f,
                                    d * (0.5f + static_cast<float>(sc_byte >> 4)) * 0.25f);
                } else if constexpr (TYPE == kTypeIQ4_XS) {
                    const float d = h2f_b(blk);
                    const std::uint16_t scales_h = static_cast<std::uint16_t>(blk[2] | (unsigned(blk[3]) << 8));
                    const int ls = ((blk[4 + (kb >> 1)] >> (4 * (kb & 1))) & 0x0Fu) | (((scales_h >> (2 * kb)) & 3u) << 4);
                    f = make_float2(d * static_cast<float>(ls - 32), 0.f);
                } else if constexpr (TYPE == kTypeMXFP4) {
                    f = make_float2(ldexpf(0.5f, static_cast<int>(blk[17 * kb]) - 127), 0.f);
                } else if constexpr (TYPE == kTypeQ1_0) {
                    f = make_float2(h2f_b(blk + (kb >> 2) * 18), 0.f);
                } else {
                    const int b = kb >> 1, h = kb & 1;
                    const std::uint8_t* ds = blk + 36 * b;
                    f = make_float2(pg_ue4m3_half(ds[2 * h]), pg_ue4m3_half(ds[2 * h + 1]));
                }
                sWf[kb * BM + row] = f;
            }
        }
        __syncthreads();

        // ---- the integer products and the float scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (MMA) {
            constexpr int MI = WM / 16, NI = WN / 8;
            const int g = lane >> 2, t = lane & 3;
            auto run_kb_mma = [&](int kb, const std::uint32_t* wd_kb) {
                std::uint32_t a[MI][4];
                WfT wf[MI][2];
#pragma unroll
                for (int im = 0; im < MI; ++im) {
                    const int r = wm * WM + im * 16 + g;
                    if constexpr (USE_SWD) {
                        const int r1 = r + 8;
                        const int s0 = r & 7;
                        const int s1 = r1 & 7;
                        a[im][0] = wd_kb[r * 8 + (t ^ s0)];
                        a[im][1] = wd_kb[r1 * 8 + (t ^ s1)];
                        a[im][2] = wd_kb[r * 8 + ((4 + t) ^ s0)];
                        a[im][3] = wd_kb[r1 * 8 + ((4 + t) ^ s1)];
                    } else {
                        const std::uint32_t* wr0 = sW + r * WSW;
                        const std::uint32_t* wr1 = sW + (r + 8) * WSW;
                        a[im][0] = wword<TYPE>(wr0, kb, t);
                        a[im][1] = wword<TYPE>(wr1, kb, t);
                        a[im][2] = wword<TYPE>(wr0, kb, 4 + t);
                        a[im][3] = wword<TYPE>(wr1, kb, 4 + t);
                    }
                    wf[im][0] = sWf[kb * BM + r];
                    wf[im][1] = sWf[kb * BM + r + 8];
                }
#pragma unroll
                for (int in = 0; in < NI; ++in) {
                    const int tk = wn * WN + in * 8 + g;
                    const std::uint32_t b0 = sA[tk * kAsw + kb * kActWords + 2 + t];
                    const std::uint32_t b1 = sA[tk * kAsw + kb * kActWords + 6 + t];
                    const int tc = wn * WN + in * 8 + 2 * t;
                    const float2 da0 = *reinterpret_cast<const float2*>(&sA[tc * kAsw + kb * kActWords]);
                    const float2 da1 = *reinterpret_cast<const float2*>(&sA[(tc + 1) * kAsw + kb * kActWords]);
                    const float4 af = make_float4(da0.x, da0.y, da1.x, da1.y);  // d0 s0 d1 s1
                    int qsum0[4], qsum1[4];
                    if constexpr (TYPE == kTypeQ2_K) {
                        mma_k16(qsum0, 0x01010101u, 0x01010101u, b0);
                        mma_k16(qsum1, 0x01010101u, 0x01010101u, b1);
                    }
#pragma unroll
                    for (int im = 0; im < MI; ++im) {
                        float* f = &F[(im * NI + in) * 4];
                        if constexpr (TYPE == kTypeQ2_K) {
                            int c[4];
                            mma_k16(c, a[im][0], a[im][1], b0);
                            elem2k(f[0], c[0], qsum0[0], wf[im][0].x, wf[im][0].y, af.x);
                            elem2k(f[1], c[1], qsum0[1], wf[im][0].x, wf[im][0].y, af.z);
                            elem2k(f[2], c[2], qsum0[2], wf[im][1].x, wf[im][1].y, af.x);
                            elem2k(f[3], c[3], qsum0[3], wf[im][1].x, wf[im][1].y, af.z);
                            mma_k16(c, a[im][2], a[im][3], b1);
                            elem2k(f[0], c[0], qsum1[0], wf[im][0].z, wf[im][0].w, af.x);
                            elem2k(f[1], c[1], qsum1[1], wf[im][0].z, wf[im][0].w, af.z);
                            elem2k(f[2], c[2], qsum1[2], wf[im][1].z, wf[im][1].w, af.x);
                            elem2k(f[3], c[3], qsum1[3], wf[im][1].z, wf[im][1].w, af.z);
                        } else if constexpr (kIsHalf16(TYPE)) {
                            int c[4];
                            mma_k16(c, a[im][0], a[im][1], b0);
                            elem6(f[0], c[0], wf[im][0].x, af.x);
                            elem6(f[1], c[1], wf[im][0].x, af.z);
                            elem6(f[2], c[2], wf[im][1].x, af.x);
                            elem6(f[3], c[3], wf[im][1].x, af.z);
                            mma_k16(c, a[im][2], a[im][3], b1);
                            elem6(f[0], c[0], wf[im][0].y, af.x);
                            elem6(f[1], c[1], wf[im][0].y, af.z);
                            elem6(f[2], c[2], wf[im][1].y, af.x);
                            elem6(f[3], c[3], wf[im][1].y, af.z);
                        } else {
                            int c[4];
                            mma_k32(c, a[im], b0, b1);
                            elem<TYPE>(f[0], c[0], wf[im][0].x, wf[im][0].y, af.x, af.y);
                            elem<TYPE>(f[1], c[1], wf[im][0].x, wf[im][0].y, af.z, af.w);
                            elem<TYPE>(f[2], c[2], wf[im][1].x, wf[im][1].y, af.x, af.y);
                            elem<TYPE>(f[3], c[3], wf[im][1].x, wf[im][1].y, af.z, af.w);
                        }
                    }
                }
            };
            if constexpr (USE_SWD) {
                for (int kb0 = 0; kb0 < nb; kb0 += kDecodeKb) {
                    if (kb0 > 0) __syncthreads();
                    const int kb_lim = min(kDecodeKb, nb - kb0);
                    for (int u = tid; u < BM * kb_lim; u += NT) {
                        const int k_sub = u / BM;
                        const int row = u - k_sub * BM;
                        const int kb = kb0 + k_sub;
                        decode_row_kb<TYPE>(sW + row * WSW, kb, row & 7, sGrid, sWd + (k_sub * BM + row) * 8);
                    }
                    __syncthreads();
                    for (int k_sub = 0; k_sub < kb_lim; ++k_sub) {
                        run_kb_mma(kb0 + k_sub, sWd + k_sub * BM * 8);
                    }
                }
            } else {
                for (int kb = 0; kb < nb; ++kb) run_kb_mma(kb, nullptr);
            }
        } else
#endif
        {
            constexpr int RI = WM / 4, TJ = WN / 8;
            const int rg = lane >> 3, tg = lane & 7;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t ta[TJ][8];
                float2 af[TJ];
                int qsum0_j[TJ], qsum1_j[TJ];
#pragma unroll
                for (int jj = 0; jj < TJ; ++jj) {
                    const int tk = wn * WN + tg + 8 * jj;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ta[jj][w8] = sA[tk * kAsw + kb * kActWords + 2 + w8];
                    af[jj] = *reinterpret_cast<const float2*>(&sA[tk * kAsw + kb * kActWords]);
                    if constexpr (TYPE == kTypeQ2_K) {
                        int qs0 = 0, qs1 = 0;
#pragma unroll
                        for (int w8 = 0; w8 < 4; ++w8) qs0 = dp4a_(0x01010101u, ta[jj][w8], qs0);
#pragma unroll
                        for (int w8 = 4; w8 < 8; ++w8) qs1 = dp4a_(0x01010101u, ta[jj][w8], qs1);
                        qsum0_j[jj] = qs0;
                        qsum1_j[jj] = qs1;
                    }
                }
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int r = wm * WM + rg + 4 * i;
                    const std::uint32_t* wr = sW + r * WSW;
                    std::uint32_t wv[8];
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) wv[w8] = wword<TYPE>(wr, kb, w8, USE_SGRID ? sGrid : nullptr);
                    const WfT wf = sWf[kb * BM + r];
#pragma unroll
                    for (int jj = 0; jj < TJ; ++jj) {
                        float& f = F[i * TJ + jj];
                        if constexpr (TYPE == kTypeQ2_K) {
                            int s0 = 0, s1 = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 4; ++w8) s0 = dp4a_(wv[w8], ta[jj][w8], s0);
#pragma unroll
                            for (int w8 = 4; w8 < 8; ++w8) s1 = dp4a_(wv[w8], ta[jj][w8], s1);
                            elem2k(f, s0, qsum0_j[jj], wf.x, wf.y, af[jj].x);
                            elem2k(f, s1, qsum1_j[jj], wf.z, wf.w, af[jj].x);
                        } else if constexpr (kIsHalf16(TYPE)) {
                            int s0 = 0, s1 = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 4; ++w8) s0 = dp4a_(wv[w8], ta[jj][w8], s0);
#pragma unroll
                            for (int w8 = 4; w8 < 8; ++w8) s1 = dp4a_(wv[w8], ta[jj][w8], s1);
                            elem6(f, s0, wf.x, af[jj].x);
                            elem6(f, s1, wf.y, af[jj].x);
                        } else {
                            int s = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 8; ++w8) s = dp4a_(wv[w8], ta[jj][w8], s);
                            elem<TYPE>(f, s, wf.x, wf.y, af[jj].x, af[jj].y);
                        }
                    }
                }
            }
        }
    }

    // ---- store (overwrite)
    auto put = [&](std::int64_t j, int tk, float v) {
        if (j < p.w_rows && tok0 + tk < rows) {
            const int r = row0 + tok0 + tk;
            const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
            p.dst[o * p.ld_dst + j] = v;
        }
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (MMA) {
        constexpr int MI = WM / 16, NI = WN / 8;
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int im = 0; im < MI; ++im)
#pragma unroll
            for (int in = 0; in < NI; ++in) {
                const std::int64_t j = j0 + wm * WM + im * 16 + g;
                const int tc = wn * WN + in * 8 + 2 * t;
                const float* f = &F[(im * NI + in) * 4];
                put(j, tc, f[0]);
                put(j, tc + 1, f[1]);
                put(j + 8, tc, f[2]);
                put(j + 8, tc + 1, f[3]);
            }
    } else
#endif
    {
        constexpr int RI = WM / 4, TJ = WN / 8;
        const int rg = lane >> 3, tg = lane & 7;
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int jj = 0; jj < TJ; ++jj)
                put(j0 + wm * WM + rg + 4 * i, wn * WN + tg + 8 * jj, F[i * TJ + jj]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The activation quantiser (rule E: s = d * the exact integer sum of the rounded quants). One warp per 32-value block; same bytes as
// own::quantize_act_block, so the bytes equal the host reference's.

__device__ __forceinline__ float round_half_away_dev(float v) {
    return v >= 0.f ? floorf(__fadd_rn(v, 0.5f)) : -floorf(__fadd_rn(-v, 0.5f));
}

struct QBlock {
    float d, s;
    std::uint32_t qword;   // meaningful in lanes 0..7
};

__device__ __forceinline__ QBlock quant_block(float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;   // below it the block is flushed to zero (act_format.hpp)
    const float id = live ? __fdiv_rn(127.f, amax) : 0.f;
    float r = round_half_away_dev(__fmul_rn(v, id));
    r = fminf(127.f, fmaxf(-127.f, r));
    const int q = static_cast<int>(r);
    int sq = q;   // the sum of the rounded integers: exact in any order
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    std::uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qq = __shfl_sync(0xffffffffu, q, 4 * (lane & 7) + k);
        w |= (static_cast<std::uint32_t>(qq) & 0xffu) << (8 * k);
    }
    QBlock out;
    out.d = live ? __fdiv_rn(amax, 127.f) : 0.f;
    out.s = __fmul_rn(out.d, __int2float_rn(sq));
    out.qword = w;
    return out;
}

__device__ __forceinline__ void put_block(std::uint8_t* dst, const QBlock& b, int lane) {
    if (lane == 0) {
        reinterpret_cast<float*>(dst)[0] = b.d;
        reinterpret_cast<float*>(dst)[1] = b.s;
    }
    if (lane < 8) reinterpret_cast<std::uint32_t*>(dst + 8)[lane] = b.qword;
}

__global__ void quant_k(const float* __restrict__ x, const std::int32_t* __restrict__ ids, std::uint8_t* __restrict__ out,
                        std::int64_t cols, std::int64_t ld, std::int64_t rows, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= rows * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t row = gw / nblk;
    const int b = static_cast<int>(gw - row * nblk);
    const std::int64_t srow = ids != nullptr ? ids[row] : row;
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[srow * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    put_block(out + gw * 40, qb, lane);
}

__global__ void quant_scatter_k(const float* __restrict__ x, const std::int32_t* __restrict__ slot, std::uint8_t* __restrict__ out,
                                std::int64_t cols, std::int64_t ld, std::int64_t tokens, int k_used, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= tokens * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t t = gw / nblk;
    const int b = static_cast<int>(gw - t * nblk);
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[t * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    for (int j = 0; j < k_used; ++j) {
        const std::int32_t r = slot[t * k_used + j];
        if (r < 0) continue;
        put_block(out + (static_cast<std::int64_t>(r) * nblk + b) * 40, qb, lane);
    }
}

__global__ void iota_k(std::int32_t* dst, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        dst[i] = static_cast<std::int32_t>(i);
}

// ---------------------------------------------------------------------------------------------------------------
// Host side.

std::atomic<int> g_force_path{0};   // 0 auto, 1 dp4a
std::atomic<int> g_force_cfg{-1};   // -1 auto, else the tile configuration
std::atomic<std::uint64_t> g_bucketed_launches{0};
std::atomic<std::uint64_t> g_decoded_tile_launches{0};
std::atomic<std::uint64_t> g_legacy_launches{0};

bool bucketed_dispatch_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PGEMM_BUCKET");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

constexpr int kMaxDev = 32;

int device_cc(int dev) {
    static std::atomic<int> cache[kMaxDev];   // 0 = unknown
    if (dev < 0 || dev >= kMaxDev) return 0;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return 0;
        v = maj * 10 + min;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

/// The compute capability of the CURRENT device (0 when it cannot be read). Per device, not the minimum over the visible ones: a device that
/// is not the engine's must not switch the prompt GEMM off for the one that is.
int cur_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return device_cc(dev);
}

bool type_ok(int t) { return kBlockBytes(t) > 0; }

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
bool launch_cfg(const Params& p, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    constexpr std::size_t bytes = Smem<TYPE, BM, BN, MMA>::bytes;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    if (bytes > 48 * 1024) {
        static std::atomic<unsigned> done{0};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(done.load() & bit)) {
            if (cudaFuncSetAttribute(pg_kernel<TYPE, BM, BN, WM, WN, MMA>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(bytes)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            done.fetch_or(bit);
        }
    }
    const std::int64_t gx = (w_rows + BM - 1) / BM;
    if (gx > 2147483647) return false;
    dim3 grid;
    if (p.tiles != nullptr) {
        // Compact tile list: max_rows carries exact tile count for this bucket.
        if (max_rows <= 0 || max_rows > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(max_rows), 1u);
    } else {
        const std::int64_t gy = (max_rows + BN - 1) / BN;
        if (gy > 65535 || n > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(n));
    }
    pg_kernel<TYPE, BM, BN, WM, WN, MMA><<<grid, NT, bytes, st>>>(p);
    if constexpr (Smem<TYPE, BM, BN, MMA>::use_swd) {
        g_decoded_tile_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

template <int TYPE, bool MMA>
bool launch_type(const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (cfg) {
        case 0: return launch_cfg<TYPE, 64, 32, 16, 32, MMA>(p, n, w_rows, max_rows, st);
        case 1: return launch_cfg<TYPE, 64, 64, 32, 32, MMA>(p, n, w_rows, max_rows, st);
        case 3: return launch_cfg<TYPE, 64, 16, 16, 16, MMA>(p, n, w_rows, max_rows, st);
        default: return launch_cfg<TYPE, 128, 128, 64, 32, MMA>(p, n, w_rows, max_rows, st);
    }
}

template <bool MMA>
bool launch_dispatch(int type, const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (type) {
        case kTypeQ8_0:    return launch_type<kTypeQ8_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ2_K:    return launch_type<kTypeQ2_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ3_K:    return launch_type<kTypeQ3_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ4_K:    return launch_type<kTypeQ4_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ5_K:    return launch_type<kTypeQ5_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ6_K:    return launch_type<kTypeQ6_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XXS: return launch_type<kTypeIQ2_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XS:  return launch_type<kTypeIQ2_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_XXS: return launch_type<kTypeIQ3_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_NL:  return launch_type<kTypeIQ4_NL, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_S:   return launch_type<kTypeIQ3_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_S:   return launch_type<kTypeIQ2_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_XS:  return launch_type<kTypeIQ4_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeMXFP4:   return launch_type<kTypeMXFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeNVFP4:   return launch_type<kTypeNVFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ1_0:    return launch_type<kTypeQ1_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        default:           return false;
    }
}

int pick_cfg(std::int64_t w_rows, std::int64_t rows_typ, int max_cfg) {
    const int forced = g_force_cfg.load();
    if (forced >= 0) return forced > 3 ? 3 : forced;
    if (rows_typ <= 16) return 3;
    int cfg = (rows_typ <= 32) ? 0 : ((rows_typ <= 96 || w_rows < 128) ? 1 : 2);
    if (cfg > max_cfg) cfg = max_cfg;
    return cfg;
}

}  // namespace

bool built() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    return cur_cc() >= 60;
#else
    return cur_cc() >= 61;
#endif
}

bool supported(int t) { return type_ok(t); }

bool fits(int t, std::int64_t w_rows) {
    if (!type_ok(t) || w_rows <= 0 || w_rows > (1ll << 24)) return false;
    const int cc = cur_cc();
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (cc == 60) return sm60::sm60_type_supported(t);
#endif
    return cc >= 61;
}

static int dense_int8_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PGEMM_DENSE_INT8");
        if (e == nullptr || *e == 0) return -1;
        return (*e != '0') ? 1 : 0;
    }();
    return v;
}

bool dense_int8_possible() {
    const int env = dense_int8_env();
    if (env >= 0) return env != 0;
    // A2 + A3: exact block-32 Q8_0 x Q8_1 INT8 TC / dp4a dense prefill on sm_61 & sm_75..89
    // (strictly OFF on sm_60 P100 [no __dp4a] and sm_121 GB10 UMA).
    return detect_arch_tuning().allow_dense_q8_int8_tc;
}

bool dense_fits(int t, std::int64_t w_rows, std::int64_t w_cols) {
    if (!fits(t, w_rows) || w_cols <= 0) return false;
    const int env = dense_int8_env();
    if (env >= 0) return env != 0;
    return detect_arch_tuning().allow_dense_q8_int8_tc && t == kTypeQ8_0 && (w_cols % 256 == 0);
}

std::size_t q8_bytes(std::int64_t rows, std::int64_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>((cols + 31) / 32) * own::kActBlockBytes;
}

std::size_t matrix_bytes(int type, std::int64_t rows, std::int64_t cols) {
    if (!type_ok(type) || rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / kBlockElems(type)) * kBlockBytes(type);
}

void quantize(const float* x, const std::int32_t* ids, void* xq, int, std::int64_t cols, std::int64_t ld,
              std::int64_t rows, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = rows * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ids, static_cast<std::uint8_t*>(xq), cols, ld, rows, nblk);
}

void quantize_scatter(const float* x, const std::int32_t* slot, const std::int32_t*, void* xq, int, std::int64_t cols,
                      std::int64_t ld, std::int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || cols <= 0 || k_used <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = tokens * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_scatter_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, slot, static_cast<std::uint8_t*>(xq), cols, ld, tokens, k_used, nblk);
}

void iota(std::int32_t* dst, std::int64_t n, void* stream) {
    if (n <= 0) return;
    const std::int64_t g = (n + 255) / 256;
    iota_k<<<static_cast<unsigned>(g > 65535 ? 65535 : g), 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, n);
}

std::size_t overread_bytes(int, std::int64_t) { return 0; }

void test_force(int path, int cfg) {
    g_force_path.store(path);
    g_force_cfg.store(cfg);
}

bool Context::can_run(const Product& p) const {
    if (!type_ok(p.type) || p.w == nullptr || p.xq == nullptr || p.bounds == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.max_rows <= 0 || p.ld_dst <= 0) return false;
    if (p.w_cols % kBlockElems(p.type) != 0) return false;
    if (p.type != kTypeMXFP4 && (reinterpret_cast<std::uintptr_t>(p.w) & 1)) return false;
    if (p.type != kTypeMXFP4 && (p.expert_bytes & 1)) return false;
    if (reinterpret_cast<std::uintptr_t>(p.xq) & 3) return false;
    const int cc = cur_cc();
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (cc == 60) return sm60::sm60_type_supported(p.type);
#endif
    return cc >= 61;
}

struct Context::Impl {
    static constexpr int kRing = 8;
    int dev = -1;
    std::size_t cap = 0;
    int next_slot = 0;
    TileDesc* h_ring[kRing] = {};
    TileDesc* d_ring[kRing] = {};
    cudaEvent_t ev[kRing] = {};
    bool armed[kRing] = {};
    std::vector<TileDesc> b2, b1, b0, b3;

    void release() {
        for (int i = 0; i < kRing; ++i) {
            if (ev[i]) {
                if (armed[i]) (void) cudaEventSynchronize(ev[i]);
                (void) cudaEventDestroy(ev[i]);
                ev[i] = nullptr;
            }
            if (h_ring[i]) { (void) cudaFreeHost(h_ring[i]); h_ring[i] = nullptr; }
            if (d_ring[i]) { (void) cudaFree(d_ring[i]); d_ring[i] = nullptr; }
            armed[i] = false;
        }
        cap = 0;
        dev = -1;
        next_slot = 0;
    }

    bool ensure(int cur_dev, std::size_t need) {
        if (dev != cur_dev || cap < need) {
            release();
            const std::size_t want = std::max<std::size_t>(4096, need * 2u);
            for (int i = 0; i < kRing; ++i) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_ring[i]), want * sizeof(TileDesc), cudaHostAllocDefault) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void**>(&d_ring[i]), want * sizeof(TileDesc)) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    release();
                    return false;
                }
            }
            dev = cur_dev;
            cap = want;
            next_slot = 0;
        }
        return true;
    }

    ~Impl() { release(); }
};

Context::Context() : impl_(std::make_unique<Impl>()) {}
Context::~Context() = default;

Stats stats() {
    return Stats{
        g_bucketed_launches.load(std::memory_order_relaxed),
        g_decoded_tile_launches.load(std::memory_order_relaxed),
        g_legacy_launches.load(std::memory_order_relaxed),
    };
}

void Context::run(const Product& p, void* stream) {
    if (!can_run(p)) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            std::fprintf(stderr, "hy4_flash pgemm: a product was refused (type %d, K %lld, rows %lld, n %d); nothing was launched\n",
                         p.type, static_cast<long long>(p.w_cols), static_cast<long long>(p.w_rows), p.n);
        return;
    }
    Params q{};
    q.w = static_cast<const std::uint8_t*>(p.w);
    q.w_rows = p.w_rows;
    q.row_bytes = static_cast<std::int64_t>(matrix_bytes(p.type, 1, p.w_cols));
    q.expert_bytes = p.expert_bytes;
    q.kb_total = static_cast<int>(p.w_cols / 32);
    q.xq = static_cast<const std::uint8_t*>(p.xq);
    q.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    q.bounds = p.bounds;
    q.ids = p.ids;
    q.tiles = nullptr;
    q.dst = p.dst;
    q.ld_dst = p.ld_dst;
    int dev = 0;
    cudaGetDevice(&dev);
    const ArchTuning at = detect_arch_tuning(dev);
    const int cc = device_cc(dev);
    const bool mma = at.pgemm_use_mma && cc >= 80 && g_force_path.load() == 0;
    const int max_cfg = (p.type == kTypeQ1_0) ? at.pgemm_q1_0_max_cfg : at.pgemm_max_cfg;
    const auto st = static_cast<cudaStream_t>(stream);

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // Phase B (46-8): Pascal GP100 (sm_60, Tesla P100) native FP16x2 (__hfma2) MoE & dense GEMM (ZERO __dp4a!).
    if (cc == 60 && g_force_path.load() == 0 && sm60::sm60_type_supported(p.type)) {
        static_assert(sizeof(TileDesc) == sizeof(sm60::Sm60TileDesc), "TileDesc/Sm60TileDesc size mismatch");
        sm60::Sm60GemmProduct sp{};
        sp.w = p.w;
        sp.type = p.type;
        sp.w_rows = p.w_rows;
        sp.w_cols = p.w_cols;
        sp.expert_bytes = p.expert_bytes;
        sp.n = p.n;
        sp.xq = p.xq;
        sp.bounds = p.bounds;
        sp.ids = p.ids;
        sp.max_rows = p.max_rows;
        sp.opt_rows = p.opt_rows;
        sp.dst = p.dst;
        sp.ld_dst = p.ld_dst;
        if (bucketed_dispatch_on() && p.host_counts != nullptr && p.n > 1 && g_force_cfg.load() < 0 && impl_) {
            auto& b1 = impl_->b1; auto& b0 = impl_->b0; auto& b3 = impl_->b3;
            b1.clear(); b0.clear(); b3.clear();
            for (int z = 0; z < p.n; ++z) {
                const int c = p.host_counts[z];
                if (c <= 0) continue;
                int pos = 0;
                while (c - pos > 32) { b1.push_back({z, pos}); pos += 64; }
                while (c - pos > 8)  { b0.push_back({z, pos}); pos += 32; }
                if (pos < c)         { b3.push_back({z, pos}); }
            }
            const std::size_t tot = b1.size() + b0.size() + b3.size();
            if (tot > 0 && tot <= 65535 && impl_->ensure(dev, tot)) {
                const int slot = impl_->next_slot;
                impl_->next_slot = (slot + 1) % Impl::kRing;
                if (impl_->armed[slot]) { (void) cudaEventSynchronize(impl_->ev[slot]); impl_->armed[slot] = false; }
                TileDesc* h = impl_->h_ring[slot];
                TileDesc* d = impl_->d_ring[slot];
                std::size_t off = 0;
                const std::size_t off1 = off; if (!b1.empty()) { std::memcpy(h + off, b1.data(), b1.size() * sizeof(TileDesc)); off += b1.size(); }
                const std::size_t off0 = off; if (!b0.empty()) { std::memcpy(h + off, b0.data(), b0.size() * sizeof(TileDesc)); off += b0.size(); }
                const std::size_t off3 = off; if (!b3.empty()) { std::memcpy(h + off, b3.data(), b3.size() * sizeof(TileDesc)); off += b3.size(); }
                if (cudaMemcpyAsync(d, h, tot * sizeof(TileDesc), cudaMemcpyHostToDevice, st) == cudaSuccess) {
                    bool ok60 = true;
                    auto run60 = [&](int cfg, std::size_t b_off, std::size_t b_cnt) {
                        if (!ok60 || b_cnt == 0) return;
                        sm60::Sm60GemmProduct sb = sp;
                        sb.tiles = reinterpret_cast<const sm60::Sm60TileDesc*>(d + b_off);
                        sb.n_tiles = static_cast<std::int32_t>(b_cnt);
                        ok60 = sm60::sm60_hfma2_gemm_run(sb, stream, cfg);
                    };
                    run60(2, off1, b1.size());
                    run60(1, off0, b0.size());
                    run60(0, off3, b3.size());
                    if (ok60) {
                        if (cudaEventRecord(impl_->ev[slot], st) == cudaSuccess) impl_->armed[slot] = true;
                        g_bucketed_launches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        if (sm60::sm60_hfma2_gemm_can_run(sp, dev) && sm60::sm60_hfma2_gemm_run(sp, stream)) {
            g_legacy_launches.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // Phase B (46-7): Pascal sm_61 (GTX 1080 Ti / P40) & non-TC sm_75 (GTX 16xx) Warp-Broadcast Dp4aTile GEMM!
    if (g_force_path.load() == 0 && pascal_dp4a_device_supported(dev) && pascal_dp4a_type_supported(p.type)) {
        if (p.n == 1 && p.type == kTypeQ8_0 && p.max_rows > 0 &&
            pascal_dp4a_dense_q8(p.w, p.xq, p.dst, p.w_rows, p.w_cols, p.max_rows, p.ld_dst, stream)) {
            g_legacy_launches.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        static_assert(sizeof(TileDesc) == sizeof(PascalTileDesc), "TileDesc/PascalTileDesc size mismatch");
        PascalDp4aProduct pp{};
        pp.w = p.w;
        pp.type = p.type;
        pp.w_rows = p.w_rows;
        pp.w_cols = p.w_cols;
        pp.expert_bytes = p.expert_bytes;
        pp.n = p.n;
        pp.xq = p.xq;
        pp.bounds = p.bounds;
        pp.ids = p.ids;
        pp.max_rows = p.max_rows;
        pp.opt_rows = p.opt_rows;
        pp.dst = p.dst;
        pp.ld_dst = p.ld_dst;
        if (bucketed_dispatch_on() && p.host_counts != nullptr && p.n > 1 && g_force_cfg.load() < 0 && impl_) {
            auto& b1 = impl_->b1; auto& b0 = impl_->b0; auto& b3 = impl_->b3;
            b1.clear(); b0.clear(); b3.clear();
            for (int z = 0; z < p.n; ++z) {
                const int c = p.host_counts[z];
                if (c <= 0) continue;
                int pos = 0;
                while (c - pos > 32) { b1.push_back({z, pos}); pos += 64; }
                while (c - pos > 8)  { b0.push_back({z, pos}); pos += 32; }
                if (pos < c)         { b3.push_back({z, pos}); }
            }
            const std::size_t tot = b1.size() + b0.size() + b3.size();
            if (tot > 0 && tot <= 65535 && impl_->ensure(dev, tot)) {
                const int slot = impl_->next_slot;
                impl_->next_slot = (slot + 1) % Impl::kRing;
                if (impl_->armed[slot]) { (void) cudaEventSynchronize(impl_->ev[slot]); impl_->armed[slot] = false; }
                TileDesc* h = impl_->h_ring[slot];
                TileDesc* d = impl_->d_ring[slot];
                std::size_t off = 0;
                const std::size_t off1 = off; if (!b1.empty()) { std::memcpy(h + off, b1.data(), b1.size() * sizeof(TileDesc)); off += b1.size(); }
                const std::size_t off0 = off; if (!b0.empty()) { std::memcpy(h + off, b0.data(), b0.size() * sizeof(TileDesc)); off += b0.size(); }
                const std::size_t off3 = off; if (!b3.empty()) { std::memcpy(h + off, b3.data(), b3.size() * sizeof(TileDesc)); off += b3.size(); }
                if (cudaMemcpyAsync(d, h, tot * sizeof(TileDesc), cudaMemcpyHostToDevice, st) == cudaSuccess) {
                    bool ok61 = true;
                    auto run61 = [&](int cfg, std::size_t b_off, std::size_t b_cnt) {
                        if (!ok61 || b_cnt == 0) return;
                        PascalDp4aProduct pb = pp;
                        pb.tiles = reinterpret_cast<const PascalTileDesc*>(d + b_off);
                        pb.n_tiles = static_cast<std::int32_t>(b_cnt);
                        ok61 = pascal_dp4a_run(pb, stream, cfg);
                    };
                    run61(2, off1, b1.size());
                    run61(1, off0, b0.size());
                    run61(0, off3, b3.size());
                    if (ok61) {
                        if (cudaEventRecord(impl_->ev[slot], st) == cudaSuccess) impl_->armed[slot] = true;
                        g_bucketed_launches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        if (pascal_dp4a_can_run(pp, dev) && pascal_dp4a_run(pp, stream)) {
            g_legacy_launches.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
#endif

    const bool want_legacy_tc = !mma && g_force_path.load() == 0 && (cc == 75 || cc == 70);
    LegacyProduct lp_base{};
    const bool use_legacy_tc = want_legacy_tc && [&] {
        lp_base = legacy_product_from(p);
        return legacy_tc_can_run(lp_base, dev);
    }();

    // Compact zero-empty-CTA multi-bucket dispatch for skewed MoE workloads (0-ULP bit-exact):
    // routes hot experts into 128x128 (or 128x64/64x64 on sm_75/sm_70 TC), medium into 64x64, small/tails into 64x32 & 64x16.
    if (bucketed_dispatch_on() && p.host_counts != nullptr && p.n > 1 && g_force_cfg.load() < 0 && impl_) {
        auto& b2 = impl_->b2;
        auto& b1 = impl_->b1;
        auto& b0 = impl_->b0;
        auto& b3 = impl_->b3;
        b2.clear(); b1.clear(); b0.clear(); b3.clear();
        if (use_legacy_tc) {
            // A2: Pass compact LegacyTileDesc lists to Turing (sm_75) & Volta (sm_70) Tensor-Core kernels (-75% empty CTAs!).
            static_assert(sizeof(TileDesc) == sizeof(LegacyTileDesc), "TileDesc/LegacyTileDesc size mismatch");
            const bool is_t75 = (cc == 75);
            for (int z = 0; z < p.n; ++z) {
                const int c = p.host_counts[z];
                if (c <= 0) continue;
                int pos = 0;
                while (c - pos > 32) { b1.push_back({z, pos}); pos += 64; }
                if (is_t75) {
                    while (c - pos > 16) { b0.push_back({z, pos}); pos += 32; }
                    if (pos < c) { b3.push_back({z, pos}); }
                } else {
                    if (pos < c) { b0.push_back({z, pos}); }
                }
            }
            const std::size_t total_tiles = b1.size() + b0.size() + b3.size();
            if (total_tiles > 0 && total_tiles <= 65535 && impl_->ensure(dev, total_tiles)) {
                const int slot = impl_->next_slot;
                impl_->next_slot = (slot + 1) % Impl::kRing;
                if (impl_->armed[slot]) {
                    (void) cudaEventSynchronize(impl_->ev[slot]);
                    impl_->armed[slot] = false;
                }
                TileDesc* h = impl_->h_ring[slot];
                TileDesc* d = impl_->d_ring[slot];
                std::size_t off = 0;
                const std::size_t off1 = off; if (!b1.empty()) { std::memcpy(h + off, b1.data(), b1.size() * sizeof(TileDesc)); off += b1.size(); }
                const std::size_t off0 = off; if (!b0.empty()) { std::memcpy(h + off, b0.data(), b0.size() * sizeof(TileDesc)); off += b0.size(); }
                const std::size_t off3 = off; if (!b3.empty()) { std::memcpy(h + off, b3.data(), b3.size() * sizeof(TileDesc)); off += b3.size(); }
                if (cudaMemcpyAsync(d, h, total_tiles * sizeof(TileDesc), cudaMemcpyHostToDevice, st) == cudaSuccess) {
                    bool ok = true;
                    auto run_leg = [&](int cfg, std::size_t b_off, std::size_t b_cnt) {
                        if (!ok || b_cnt == 0) return;
                        LegacyProduct lb = lp_base;
                        lb.tiles = reinterpret_cast<const LegacyTileDesc*>(d + b_off);
                        lb.n_tiles = static_cast<std::int32_t>(b_cnt);
                        ok = is_t75 ? legacy_tc_run_sm75(lb, cfg, stream) : legacy_tc_run_sm70(lb, cfg, stream);
                    };
                    if (is_t75) {
                        run_leg(p.w_rows >= 128 ? 2 : 1, off1, b1.size());
                        run_leg(0, off0, b0.size());
                        run_leg(3, off3, b3.size());
                    } else {
                        run_leg(1, off1, b1.size());
                        run_leg(0, off0, b0.size());
                    }
                    if (ok) {
                        if (cudaEventRecord(impl_->ev[slot], st) == cudaSuccess) impl_->armed[slot] = true;
                        g_bucketed_launches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        } else {
        const bool allow_128 = (max_cfg >= 2) && (p.w_rows >= 128);
        const bool allow_64  = (max_cfg >= 1);
        for (int z = 0; z < p.n; ++z) {
            const int c = p.host_counts[z];
            if (c <= 0) continue;
            int pos = 0;
            if (allow_128) {
                while (c - pos > 64) { b2.push_back({z, pos}); pos += 128; }
            }
            if (allow_64) {
                while (c - pos > 32) { b1.push_back({z, pos}); pos += 64; }
            }
            while (c - pos > 16) { b0.push_back({z, pos}); pos += 32; }
            if (pos < c) { b3.push_back({z, pos}); }
        }
        const std::size_t total_tiles = b2.size() + b1.size() + b0.size() + b3.size();
        if (total_tiles > 0 && total_tiles <= 65535 && impl_->ensure(dev, total_tiles)) {
            const int slot = impl_->next_slot;
            impl_->next_slot = (slot + 1) % Impl::kRing;
            if (impl_->armed[slot]) {
                (void) cudaEventSynchronize(impl_->ev[slot]);
                impl_->armed[slot] = false;
            }
            TileDesc* h = impl_->h_ring[slot];
            TileDesc* d = impl_->d_ring[slot];
            std::size_t off = 0;
            const std::size_t off2 = off; if (!b2.empty()) { std::memcpy(h + off, b2.data(), b2.size() * sizeof(TileDesc)); off += b2.size(); }
            const std::size_t off1 = off; if (!b1.empty()) { std::memcpy(h + off, b1.data(), b1.size() * sizeof(TileDesc)); off += b1.size(); }
            const std::size_t off0 = off; if (!b0.empty()) { std::memcpy(h + off, b0.data(), b0.size() * sizeof(TileDesc)); off += b0.size(); }
            const std::size_t off3 = off; if (!b3.empty()) { std::memcpy(h + off, b3.data(), b3.size() * sizeof(TileDesc)); off += b3.size(); }
            if (cudaMemcpyAsync(d, h, total_tiles * sizeof(TileDesc), cudaMemcpyHostToDevice, st) == cudaSuccess) {
                bool ok = true;
                auto run_b = [&](int cfg, std::size_t b_off, std::size_t b_cnt) {
                    if (!ok || b_cnt == 0) return;
                    Params pq = q;
                    pq.tiles = d + b_off;
                    ok = mma ? launch_dispatch<true>(p.type, pq, cfg, 1, p.w_rows, static_cast<std::int64_t>(b_cnt), st)
                             : launch_dispatch<false>(p.type, pq, cfg, 1, p.w_rows, static_cast<std::int64_t>(b_cnt), st);
                };
                run_b(2, off2, b2.size());
                run_b(1, off1, b1.size());
                run_b(0, off0, b0.size());
                run_b(3, off3, b3.size());
                if (ok) {
                    if (cudaEventRecord(impl_->ev[slot], st) == cudaSuccess) impl_->armed[slot] = true;
                    g_bucketed_launches.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        }
        }
    }

    if (use_legacy_tc && legacy_tc_run(lp_base, stream)) {
        return;
    }

    const std::int64_t typ = p.opt_rows > 0 ? p.opt_rows : p.max_rows;
    const int cfg = pick_cfg(p.w_rows, typ, max_cfg);
    const bool ok = mma ? launch_dispatch<true>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st)
                        : launch_dispatch<false>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st);
    if (ok) {
        g_legacy_launches.fetch_add(1, std::memory_order_relaxed);
    } else {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0) std::fprintf(stderr, "hy4_flash pgemm: the launch was refused (grid or shared memory)\n");
    }
}

}  // namespace strata::hy4_flash::pgemm
