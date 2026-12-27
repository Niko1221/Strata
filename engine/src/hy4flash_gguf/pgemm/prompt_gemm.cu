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
#include "strata/hy4flash_gguf/arch_tuning.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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
        case kTypeQ4_0:    return 18;
        case kTypeQ4_1:    return 20;
        case kTypeQ5_0:    return 22;
        case kTypeQ5_1:    return 24;
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ5_K:    return 176;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_XS:  return 74;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ1_S:   return 50;
        case kTypeIQ4_NL:  return 18;
        case kTypeIQ3_S:   return 110;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ4_XS:  return 136;
        case kTypeIQ1_M:   return 56;
        case kTypeMXFP4:   return 17;
        case kTypeNVFP4:   return 36;
        case kTypeQ1_0:    return 18;
        case kTypeQ2_0:    return 18;
        default:           return 0;
    }
}
constexpr __host__ __device__ int kBlockElems(int type) {
    return (type == kTypeQ4_0 || type == kTypeQ4_1 || type == kTypeQ5_0 || type == kTypeQ5_1 ||
            type == kTypeQ8_0 || type == kTypeIQ4_NL || type == kTypeMXFP4) ? 32 :
           ((type == kTypeNVFP4 || type == kTypeQ2_0) ? 64 : (type == kTypeQ1_0 ? 128 : 256));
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
    return type == kTypeQ6_K || type == kTypeQ3_K || type == kTypeIQ2_XS || type == kTypeIQ2_S ||
           type == kTypeNVFP4 || type == kTypeIQ1_M;
}
constexpr __host__ __device__ bool kHasMin32(int type) {
    return type == kTypeQ4_K || type == kTypeQ5_K || type == kTypeQ4_1 || type == kTypeQ5_1;
}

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
template <int TYPE>
__device__ __forceinline__ std::uint32_t wword(const std::uint32_t* wr, int kb, int widx) {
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
        const uint64_t g64 = iqtab::iq2xxs_grid[(a0 >> (8 * l)) & 255u];
        const std::uint32_t sg = ksigns8_pg(a1 >> (7 * l));
        return sgn4_pg(hi4 ? static_cast<std::uint32_t>(g64 >> 32) : static_cast<std::uint32_t>(g64), hi4 ? (sg >> 4) : sg);
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const int l = widx >> 1, hi4 = widx & 1;
        const std::uint32_t w32 = rd32_s(wr, 2 + 8 * kb + 4 * (l >> 1));
        const std::uint32_t gidx = (w32 >> (16 * (l & 1) + 8 * hi4)) & 255u;
        const std::uint32_t aux = rd32_s(wr, 66 + 4 * kb);
        const std::uint32_t sg = ksigns8_pg(aux >> (7 * l));
        return sgn4_pg(iqtab::iq3xxs_grid[gidx], hi4 ? (sg >> 4) : sg);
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
        const std::uint64_t g64 = iqtab::iq2xs_grid[q16 & 511u];
        const std::uint32_t sn = iqtab::ksigns_iq2xs[q16 >> 9];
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
        return pack_signed_u32_pg(iqtab::iq3s_grid[idx], half == 0 ? (sn & 0x0Fu) : (sn >> 4));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint32_t qh_b = blk[66 + kb];
        const int idx = blk[2 + 4 * kb + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
        const std::uint64_t g64 = iqtab::iq2s_grid[idx];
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
    } else if constexpr (TYPE == kTypeNVFP4) {
        // kTypeNVFP4: 4 blocks of 36 bytes (64 elems each) per stage
        const int b = kb >> 1, h = kb & 1;
        const int sub16 = widx >> 2, hi_nib = (widx >> 1) & 1, j0 = (widx & 1) * 4;
        const std::uint8_t* q = blk + 36 * b + 4 + 16 * h + 8 * sub16 + j0;
        const int sh = hi_nib ? 4 : 0;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[0] >> sh) & 0x0Fu])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[1] >> sh) & 0x0Fu])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[2] >> sh) & 0x0Fu])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(iqtab::kvalues_fp4[(q[3] >> sh) & 0x0Fu])) << 24);
    } else if constexpr (TYPE == kTypeQ1_0) {
        // kTypeQ1_0: 2 blocks of 18 bytes (128 elems each) per stage, 4 sub-blocks of 32 bits per block
        const int b = kb >> 2, sb = kb & 3;
        const std::uint8_t* q = blk + 18 * b + 2 + 4 * sb;
        const unsigned bits = (static_cast<unsigned>(q[widx >> 1]) >> ((widx & 1) * 4)) & 0x0Fu;
        return (static_cast<std::uint32_t>(static_cast<std::uint8_t>((bits & 1u) ? 1 : -1))) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((bits & 2u) ? 1 : -1)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((bits & 4u) ? 1 : -1)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((bits & 8u) ? 1 : -1)) << 24);
    } else if constexpr (TYPE == kTypeQ4_0) {
        const std::uint8_t* q = blk + 18 * kb + 2 + (widx & 3) * 4;
        const int sh = (widx >= 4) ? 4 : 0;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[0] >> sh) & 0x0Fu) - 8)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[1] >> sh) & 0x0Fu) - 8)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[2] >> sh) & 0x0Fu) - 8)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[3] >> sh) & 0x0Fu) - 8)) << 24);
    } else if constexpr (TYPE == kTypeQ4_1) {
        const std::uint8_t* q = blk + 20 * kb + 4 + (widx & 3) * 4;
        const int sh = (widx >= 4) ? 4 : 0;
        return static_cast<std::uint32_t>((q[0] >> sh) & 0x0Fu) |
               (static_cast<std::uint32_t>((q[1] >> sh) & 0x0Fu) << 8) |
               (static_cast<std::uint32_t>((q[2] >> sh) & 0x0Fu) << 16) |
               (static_cast<std::uint32_t>((q[3] >> sh) & 0x0Fu) << 24);
    } else if constexpr (TYPE == kTypeQ5_0) {
        const std::uint8_t* bp = blk + 22 * kb;
        const std::uint32_t qh = ld_u32_unaligned(bp + 2);
        const int j0 = (widx & 3) * 4, sh = (widx >= 4) ? 4 : 0, hb = widx * 4;
        const std::uint8_t* q = bp + 6 + j0;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>((static_cast<int>((q[0] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 0)) & 1u) << 4)) - 16)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((static_cast<int>((q[1] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 1)) & 1u) << 4)) - 16)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((static_cast<int>((q[2] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 2)) & 1u) << 4)) - 16)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>((static_cast<int>((q[3] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 3)) & 1u) << 4)) - 16)) << 24);
    } else if constexpr (TYPE == kTypeQ5_1) {
        const std::uint8_t* bp = blk + 24 * kb;
        const std::uint32_t qh = ld_u32_unaligned(bp + 4);
        const int j0 = (widx & 3) * 4, sh = (widx >= 4) ? 4 : 0, hb = widx * 4;
        const std::uint8_t* q = bp + 8 + j0;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[0] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 0)) & 1u) << 4))) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[1] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 1)) & 1u) << 4))) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[2] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 2)) & 1u) << 4))) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((q[3] >> sh) & 0x0Fu) | (static_cast<int>((qh >> (hb + 3)) & 1u) << 4))) << 24);
    } else if constexpr (TYPE == kTypeIQ1_S) {
        const int l = widx >> 1, hi4 = widx & 1;
        const unsigned qh = static_cast<unsigned>(blk[34 + 2 * kb]) | (static_cast<unsigned>(blk[35 + 2 * kb]) << 8);
        const int delta8 = (qh & 0x8000u) ? -1 : 1;
        const unsigned idx = static_cast<unsigned>(blk[2 + 4 * kb + l]) | (((qh >> (3 * l)) & 7u) << 8);
        const std::uint32_t g4 = (iqtab::iq1s_grid_gpu[idx] >> (4 * hi4)) & 0x0F0F0F0Fu;
        const int v0 = 8 * (static_cast<int>((g4 >> 0) & 0x0Fu) - 1) + delta8;
        const int v1 = 8 * (static_cast<int>((g4 >> 8) & 0x0Fu) - 1) + delta8;
        const int v2 = 8 * (static_cast<int>((g4 >> 16) & 0x0Fu) - 1) + delta8;
        const int v3 = 8 * (static_cast<int>((g4 >> 24) & 0x0Fu) - 1) + delta8;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(v0)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v1)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v2)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v3)) << 24);
    } else if constexpr (TYPE == kTypeIQ1_M) {
        const int l = widx >> 1, hi4 = widx & 1;
        const unsigned qhb = blk[32 + 2 * kb + (l >> 1)];
        const unsigned idx = static_cast<unsigned>(blk[4 * kb + l]) | (((qhb << ((l & 1) ? 4 : 8)) & 0x700u));
        const int delta8 = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -1 : 1;
        const std::uint32_t g4 = (iqtab::iq1s_grid_gpu[idx] >> (4 * hi4)) & 0x0F0F0F0Fu;
        const int v0 = 8 * (static_cast<int>((g4 >> 0) & 0x0Fu) - 1) + delta8;
        const int v1 = 8 * (static_cast<int>((g4 >> 8) & 0x0Fu) - 1) + delta8;
        const int v2 = 8 * (static_cast<int>((g4 >> 16) & 0x0Fu) - 1) + delta8;
        const int v3 = 8 * (static_cast<int>((g4 >> 24) & 0x0Fu) - 1) + delta8;
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(v0)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v1)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v2)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v3)) << 24);
    } else {
        // kTypeQ2_0: 4 blocks of 18 bytes (64 elems each) per stage, 2 sub-blocks of 32 elems (8 bytes) per block
        const int b = kb >> 1, sb = kb & 1;
        const unsigned qb = blk[18 * b + 2 + 8 * sb + widx];
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((qb >> 0) & 3u) - 1)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((qb >> 2) & 3u) - 1)) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((qb >> 4) & 3u) - 1)) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<int>((qb >> 6) & 3u) - 1)) << 24);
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

template <int TYPE, int BM, int BN>
struct Smem {
    static constexpr int words_w = BM * kWsw(TYPE);
    static constexpr int words_a = BN * kAsw;
    static constexpr std::size_t wf_bytes = (TYPE == kTypeQ2_K ? 16u : 8u) * kStageBlocks * BM;
    static constexpr std::size_t bytes = 4u * (words_w + words_a) + wf_bytes;
};

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
pg_kernel(const Params p) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int WSW = kWsw(TYPE);
    constexpr int SB = kStageBytes(TYPE);
    using WfT = typename std::conditional<TYPE == kTypeQ2_K, float4, float2>::type;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::uint32_t* sW = reinterpret_cast<std::uint32_t*>(smem_raw);   // raw GGUF words of BM row-stages
    std::uint32_t* sA = sW + BM * WSW;                                 // raw activation words of BN row-stages (kActWords per block)
    WfT* sWf = reinterpret_cast<WfT*>(sA + BN * kAsw);                 // [kb][BM] weight factors

    const int z = blockIdx.z;
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    const int tok0 = blockIdx.y * BN;
    if (tok0 >= rows) return;
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;

    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int wm = wid / (BN / WN), wn = wid % (BN / WN);
    const std::uint8_t* wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    const std::uint8_t* xbase = p.xq + static_cast<std::int64_t>(row0 + tok0) * p.act_row_bytes;

    constexpr int NACC = WM * WN / 32;
    float F[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) F[i] = 0.f;

    const int nstage = (p.kb_total + kStageBlocks - 1) / kStageBlocks;

    // The global -> shared staging runs one stage ahead: `fetch(kt)` loads the stage's raw words into registers (issued
    // before the integer products of the previous stage, so their latency hides behind them), `commit(kt)` stores them
    // unchanged. Full stages (8 blocks, every stage but the last of a Q8_0 row whose K is not a multiple of 256) use
    // compile-time row lengths.
    constexpr int NUW = (SB + 3) / 4;
    constexpr int ITW = (BM * NUW + NT - 1) / NT;
    constexpr int ITA = (BN * kStageBlocks * kActWords + NT - 1) / NT;
    std::uint32_t pw[ITW], pa[ITA];
    const auto fetch = [&](auto full, int kt_, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nb_bytes = FULL ? SB : ((nb_ * 32) / kBlockElems(TYPE)) * kBlockBytes(TYPE);
        const int nu = FULL ? NUW : (nb_bytes + 3) >> 2;
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                const std::int64_t jr = j0 + row;
                if (jr < p.w_rows) {
                    const std::uint8_t* ptr = wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                    if (4 * w + 4 <= nb_bytes) {
                        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(ptr);
                        if ((a & 3) == 0) v = *reinterpret_cast<const std::uint32_t*>(ptr);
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
            }
            pw[i] = v;
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                if (tok0 + tk < rows)
                    v = *reinterpret_cast<const std::uint32_t*>(xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                                                                 static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 4 * wi);
            }
            pa[i] = v;
        }
    };
    const auto commit = [&](auto full, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nb_bytes = FULL ? SB : ((nb_ * 32) / kBlockElems(TYPE)) * kBlockBytes(TYPE);
        const int nu = FULL ? NUW : (nb_bytes + 3) >> 2;
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                sW[row * WSW + w] = pw[i];
            }
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                sA[tk * kAsw + wi] = pa[i];
            }
        }
    };

    {
        const int nb0 = min(kStageBlocks, p.kb_total);
        if (nb0 == kStageBlocks) fetch(std::true_type{}, 0, nb0);
        else fetch(std::false_type{}, 0, nb0);
    }
    for (int kt = 0; kt < nstage; ++kt) {
        const int nb = min(kStageBlocks, p.kb_total - kt * kStageBlocks);
        __syncthreads();
        if (nb == kStageBlocks) commit(std::true_type{}, nb);
        else commit(std::false_type{}, nb);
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
                } else if constexpr (TYPE == kTypeNVFP4) {
                    const int b = kb >> 1, h = kb & 1;
                    const std::uint8_t* ds = blk + 36 * b;
                    f = make_float2(pg_ue4m3_half(ds[2 * h]), pg_ue4m3_half(ds[2 * h + 1]));
                } else if constexpr (TYPE == kTypeQ1_0) {
                    const int b = kb >> 2;
                    f = make_float2(h2f_b(blk + 18 * b), 0.f);
                } else if constexpr (TYPE == kTypeQ4_0) {
                    f = make_float2(h2f_b(blk + 18 * kb), 0.f);
                } else if constexpr (TYPE == kTypeQ4_1) {
                    f = make_float2(h2f_b(blk + 20 * kb), -h2f_b(blk + 20 * kb + 2));
                } else if constexpr (TYPE == kTypeQ5_0) {
                    f = make_float2(h2f_b(blk + 22 * kb), 0.f);
                } else if constexpr (TYPE == kTypeQ5_1) {
                    f = make_float2(h2f_b(blk + 24 * kb), -h2f_b(blk + 24 * kb + 2));
                } else if constexpr (TYPE == kTypeIQ1_S) {
                    const float d = h2f_b(blk);
                    const unsigned qh = static_cast<unsigned>(blk[34 + 2 * kb]) | (static_cast<unsigned>(blk[35 + 2 * kb]) << 8);
                    f = make_float2(__fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((qh >> 12) & 7u) + 1)), 0.125f), 0.f);
                } else if constexpr (TYPE == kTypeIQ1_M) {
                    const unsigned sc0 = static_cast<unsigned>(blk[48]) | (static_cast<unsigned>(blk[49]) << 8);
                    const unsigned sc1 = static_cast<unsigned>(blk[50]) | (static_cast<unsigned>(blk[51]) << 8);
                    const unsigned sc2 = static_cast<unsigned>(blk[52]) | (static_cast<unsigned>(blk[53]) << 8);
                    const unsigned sc3 = static_cast<unsigned>(blk[54]) | (static_cast<unsigned>(blk[55]) << 8);
                    const unsigned d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d16)));
                    const unsigned scw = (kb < 2) ? sc0 : ((kb < 4) ? sc1 : ((kb < 6) ? sc2 : sc3));
                    const float dl1 = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (kb & 1) + 0)) & 7u) + 1)), 0.125f);
                    const float dl2 = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (kb & 1) + 3)) & 7u) + 1)), 0.125f);
                    f = make_float2(dl1, dl2);
                } else {
                    const int b = kb >> 1;
                    f = make_float2(h2f_b(blk + 18 * b), 0.f);
                }
                sWf[kb * BM + row] = f;
            }
        }
        __syncthreads();

        if (kt + 1 < nstage) {
            const int nbn = min(kStageBlocks, p.kb_total - (kt + 1) * kStageBlocks);
            if (nbn == kStageBlocks) fetch(std::true_type{}, kt + 1, nbn);
            else fetch(std::false_type{}, kt + 1, nbn);
        }

        // ---- the integer products and the float scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (MMA) {
            constexpr int MI = WM / 16, NI = WN / 8;
            const int g = lane >> 2, t = lane & 3;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t a[MI][4];
                WfT wf[MI][2];
#pragma unroll
                for (int im = 0; im < MI; ++im) {
                    const int r = wm * WM + im * 16 + g;
                    const std::uint32_t* wr0 = sW + r * WSW;
                    const std::uint32_t* wr1 = sW + (r + 8) * WSW;
                    a[im][0] = wword<TYPE>(wr0, kb, t);
                    a[im][1] = wword<TYPE>(wr1, kb, t);
                    a[im][2] = wword<TYPE>(wr0, kb, 4 + t);
                    a[im][3] = wword<TYPE>(wr1, kb, 4 + t);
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
                    for (int w8 = 0; w8 < 8; ++w8) wv[w8] = wword<TYPE>(wr, kb, w8);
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
    constexpr std::size_t bytes = Smem<TYPE, BM, BN>::bytes;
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
    const std::int64_t gy = (max_rows + BN - 1) / BN;
    const std::int64_t gx = (w_rows + BM - 1) / BM;
    if (gy > 65535 || n > 65535 || gx > 2147483647) return false;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(n));
    pg_kernel<TYPE, BM, BN, WM, WN, MMA><<<grid, NT, bytes, st>>>(p);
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
        case kTypeQ4_0:    return launch_type<kTypeQ4_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ4_1:    return launch_type<kTypeQ4_1, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ5_0:    return launch_type<kTypeQ5_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ5_1:    return launch_type<kTypeQ5_1, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ8_0:    return launch_type<kTypeQ8_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ2_K:    return launch_type<kTypeQ2_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ3_K:    return launch_type<kTypeQ3_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ4_K:    return launch_type<kTypeQ4_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ5_K:    return launch_type<kTypeQ5_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ6_K:    return launch_type<kTypeQ6_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XXS: return launch_type<kTypeIQ2_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XS:  return launch_type<kTypeIQ2_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_XXS: return launch_type<kTypeIQ3_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ1_S:   return launch_type<kTypeIQ1_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_NL:  return launch_type<kTypeIQ4_NL, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_S:   return launch_type<kTypeIQ3_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_S:   return launch_type<kTypeIQ2_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_XS:  return launch_type<kTypeIQ4_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ1_M:   return launch_type<kTypeIQ1_M, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeMXFP4:   return launch_type<kTypeMXFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeNVFP4:   return launch_type<kTypeNVFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ1_0:    return launch_type<kTypeQ1_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ2_0:    return launch_type<kTypeQ2_0, MMA>(p, cfg, n, w_rows, max_rows, st);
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

bool built() { return cur_cc() >= 61; }

bool supported(int t) { return type_ok(t); }

bool fits(int t, std::int64_t w_rows) { return type_ok(t) && w_rows > 0 && w_rows <= (1ll << 24) && cur_cc() >= 61; }

static bool dense_force_int8() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_PGEMM_DENSE_INT8");
        return e != nullptr && *e != 0 && *e != 0x30;
    }();
    return v;
}

bool dense_int8_possible() { return dense_force_int8(); }

bool dense_fits(int t, std::int64_t w_rows, std::int64_t w_cols) {
    if (!fits(t, w_rows) || w_cols <= 0) return false;
    return dense_force_int8();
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
    return cur_cc() >= 61;
}

Context::Context() = default;
Context::~Context() = default;

void Context::run(const Product& p, void* stream) {
    if (!can_run(p)) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            std::fprintf(stderr, "hy4_flash pgemm: a product was refused (type %d, K %lld, rows %lld, n %d); nothing was launched\n",
                         p.type, static_cast<long long>(p.w_cols), static_cast<long long>(p.w_rows), p.n);
        return;
    }
    Params q;
    q.w = static_cast<const std::uint8_t*>(p.w);
    q.w_rows = p.w_rows;
    q.row_bytes = static_cast<std::int64_t>(matrix_bytes(p.type, 1, p.w_cols));
    q.expert_bytes = p.expert_bytes;
    q.kb_total = static_cast<int>(p.w_cols / 32);
    q.xq = static_cast<const std::uint8_t*>(p.xq);
    q.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    q.bounds = p.bounds;
    q.ids = p.ids;
    q.dst = p.dst;
    q.ld_dst = p.ld_dst;
    int dev = 0;
    cudaGetDevice(&dev);
    const ArchTuning at = detect_arch_tuning(dev);
    const bool mma = at.pgemm_use_mma && device_cc(dev) >= 80 && g_force_path.load() == 0;
    const std::int64_t typ = p.opt_rows > 0 ? p.opt_rows : p.max_rows;
    const int cfg = pick_cfg(p.w_rows, typ, at.pgemm_max_cfg);
    const auto st = static_cast<cudaStream_t>(stream);
    const bool ok = mma ? launch_dispatch<true>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st)
                        : launch_dispatch<false>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st);
    if (!ok) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0) std::fprintf(stderr, "hy4_flash pgemm: the launch was refused (grid or shared memory)\n");
    }
}

}  // namespace strata::hy4_flash::pgemm
