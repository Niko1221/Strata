// Cleanroom Turing (sm_75) INT8 TC (mma.sync.m8n8k16) & Volta (sm_70) FP16 HMMA (mma.sync.m8n8k4)
// grouped MoE prefill GEMM for the Hy4.1-Flash GGUF engine.
//
// See pgemm_tc_legacy.cuh for the contract and supported quant formats.
#include "pgemm_tc_legacy.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <type_traits>

#include "../own/act_format.hpp"

namespace strata::hy4_flash::pgemm {

namespace {

namespace iqtab_leg {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_leg

constexpr int kMaxDevices = 32;
[[maybe_unused]] constexpr int kMagicI2F = 0x4B400000;      // IEEE-754 float bits of 1.5 * 2^23 = 12582912.0f
[[maybe_unused]] constexpr float kMagicI2FF = 12582912.0f;

std::atomic<std::uint64_t> g_sm75_launches{0};
std::atomic<std::uint64_t> g_sm70_launches{0};
std::atomic<std::uint64_t> g_sm75_ctas{0};
std::atomic<std::uint64_t> g_sm70_ctas{0};

// ---------------------------------------------------------------------------------------------------------------
// Format properties & exact cleanroom block decoders (identical arithmetic to Rule-E prompt_gemm).

constexpr __host__ __device__ int leg_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S:   return 110;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

constexpr __host__ __device__ int leg_block_elems(int type) {
    return (type == kTypeQ8_0) ? 32 : 256;
}

constexpr __host__ __device__ bool leg_is_k16(int type) {
    // IQ2_S, Q3_K, and Q6_K use native per-16 scales (0 extra MMAs on m8n8k16 / m8n8k4, avoids Q3_K fold ALU).
    return type == kTypeIQ2_S || type == kTypeQ3_K || type == kTypeQ6_K;
}

[[maybe_unused]] constexpr __host__ __device__ bool leg_has_min32(int type) {
    return type == kTypeQ4_K;
}

constexpr __host__ __device__ int leg_grid_bytes(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 256 * 8;   // 2,048 B
        case kTypeIQ2_S:   return 1024 * 8;  // 8,192 B
        case kTypeIQ3_XXS: return 256 * 4;   // 1,024 B
        case kTypeIQ3_S:   return 512 * 4;   // 2,048 B
        default:           return 0;
    }
}

template <int TYPE>
__device__ __forceinline__ const void* leg_grid_src() {
    if constexpr (TYPE == kTypeIQ2_XXS) return iqtab_leg::iq2xxs_grid;
    else if constexpr (TYPE == kTypeIQ2_S) return iqtab_leg::iq2s_grid;
    else if constexpr (TYPE == kTypeIQ3_XXS) return iqtab_leg::iq3xxs_grid;
    else if constexpr (TYPE == kTypeIQ3_S) return iqtab_leg::iq3s_grid;
    else return nullptr;
}

__device__ __forceinline__ std::uint32_t ld16_g(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

// Branch-free 32-bit load from any 2-byte-aligned address (zero warp divergence on 66/82/98/110/210/34 B blocks).
__device__ __forceinline__ std::uint32_t ld32_g(const std::uint8_t* p) {
    return ld16_g(p) | (ld16_g(p + 2) << 16);
}

// Branch-free aligned 8-byte (2-word) load from a 2-byte-aligned pointer `p` when `p + 10` is in-bounds.
[[maybe_unused]] __device__ __forceinline__ void ld32x2_u16_safe(const std::uint8_t* p,
                                                                 std::uint32_t& out0,
                                                                 std::uint32_t& out1) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);  // 0 or 16
    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t(3));
    const std::uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
    out0 = __funnelshift_r(w0, w1, sh);
    out1 = __funnelshift_r(w1, w2, sh);
}

// Branch-free aligned 16-byte (4-word) load from a 2-byte-aligned pointer `p` when `p + 18` is in-bounds.
[[maybe_unused]] __device__ __forceinline__ void ld32x4_u16_safe(const std::uint8_t* p, std::uint32_t (&out)[4]) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);  // 0 or 16
    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t(3));
    std::uint32_t w0 = w[0];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint32_t w1 = w[k + 1];
        out[k] = __funnelshift_r(w0, w1, sh);
        w0 = w1;
    }
}

// Branch-free aligned 32-byte (8-word) load from a 2-byte-aligned pointer `p` when `p + 34` is in-bounds.
[[maybe_unused]] __device__ __forceinline__ void ld32x8_u16_safe(const std::uint8_t* p, std::uint32_t (&out)[8]) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);  // 0 or 16
    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t(3));
    std::uint32_t w0 = w[0];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const std::uint32_t w1 = w[k + 1];
        out[k] = __funnelshift_r(w0, w1, sh);
        w0 = w1;
    }
}

__device__ __forceinline__ float h2f_u16(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

__device__ __forceinline__ std::uint32_t parity_signs8(std::uint32_t v) {
    v &= 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
}

// Branchless two's-complement negation of 4 non-zero codebook bytes according to 4 sign bits in `b`.
// Every IQ2/IQ3 codebook entry is strictly in [1, 63], so (g ^ 0xFF) + 1 = 256 - g <= 255 never carries.
__device__ __forceinline__ std::uint32_t apply_sign4_nz(std::uint32_t g, std::uint32_t b) {
    const std::uint32_t c = ((b & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t m = c * 0xFFu;
    return (g ^ m) + c;
}

__device__ __forceinline__ void q3k_scales_pair(const std::uint8_t* sc, int ib, int& s0, int& s1) {
    const int is0 = 2 * ib;
    const std::uint32_t lo16 = ld16_g(sc + (is0 & 7));
    const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
    const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
    const std::uint32_t hi16 = ld16_g(sc + 8 + (is0 & 3));
    const int sh = 2 * (is0 >> 2);
    const std::uint32_t hi0 = (hi16 >> sh) & 3u;
    const std::uint32_t hi1 = ((hi16 >> 8) >> sh) & 3u;
    s0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
    s1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
}

// Exact 4-byte packed fold for Q2_K: input lo4 has 4 bytes in [0..3], scale in [0..15] -> bytes in [0..45].
__device__ __forceinline__ std::uint32_t fold_q2k_u32(std::uint32_t lo4, std::uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

// Decode one 32-element sub-block `kb` (0..kb_total-1) of a weight row into 8 packed int8x4 words `q[8]`
// and scale metadata `(f0, f1, f2)`:
//   - IQ2_XXS / IQ3_XXS / IQ3_S / Q8_0 : f0 = scale, f1 = 0, f2 = 0
//   - Q3_K (folded)                    : f0 = -d, f1 = 0, f2 = 0
//   - Q4_K                             : f0 = d * sc, f1 = dmin * m, f2 = 0
//   - Q2_K (folded)                    : f0 = d, f1 = dmin * m0, f2 = dmin * m1
//   - IQ2_S / Q6_K (per-16 scales)     : f0 = scale_lo, f1 = scale_hi, f2 = 0
template <int TYPE>
__device__ __forceinline__ void decode_subblock(const std::uint8_t* __restrict__ row_ptr,
                                                int kb,
                                                const void* __restrict__ sgrid,
                                                std::uint32_t (&q)[8],
                                                float& f0, float& f1, float& f2) {
    f1 = 0.0f;
    f2 = 0.0f;
    if constexpr (TYPE == kTypeQ8_0) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb) * 34u;
        f0 = h2f_u16(ld16_g(blk));
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = ld32_g(blk + 2 + 4 * k);
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 66u;
        const int ib = kb & 7;
        const std::uint32_t a0 = ld32_g(blk + 2 + 8 * ib);
        const std::uint32_t a1 = ld32_g(blk + 6 + 8 * ib);
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(a0 >> (8 * l)) & 255u];
            const std::uint32_t sg = parity_signs8(a1 >> (7 * l));
            q[2 * l]     = apply_sign4_nz(e.x, sg & 15u);
            q[2 * l + 1] = apply_sign4_nz(e.y, sg >> 4);
        }
        const float d = __fmul_rn(h2f_u16(ld16_g(blk)), 0.125f);
        f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(a1 >> 28) + 1));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 82u;
        const int ib = kb & 7;
        const std::uint32_t qs4 = ld32_g(blk + 2 + 4 * ib);
        const std::uint32_t sn4 = ld32_g(blk + 34 + 4 * ib);
        const std::uint32_t qh_b = blk[66 + ib];
        const std::uint32_t sc_b = blk[74 + ib];
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t idx = ((qs4 >> (8 * l)) & 255u) | ((qh_b << (8 - 2 * l)) & 0x300u);
            const uint2 e = g[idx];
            const std::uint32_t sn = (sn4 >> (8 * l)) & 255u;
            q[2 * l]     = apply_sign4_nz(e.x, sn & 15u);
            q[2 * l + 1] = apply_sign4_nz(e.y, sn >> 4);
        }
        const float d = h2f_u16(ld16_g(blk));
        f0 = d * (0.5f + static_cast<float>(sc_b & 15u)) * 0.25f;
        f1 = d * (0.5f + static_cast<float>(sc_b >> 4)) * 0.25f;
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 98u;
        const int ib = kb & 7;
        const std::uint32_t w0 = ld32_g(blk + 2 + 8 * ib);
        const std::uint32_t w1 = ld32_g(blk + 6 + 8 * ib);
        const std::uint32_t aux = ld32_g(blk + 66 + 4 * ib);
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t w32 = (l < 2) ? w0 : w1;
            const std::uint32_t i0 = (w32 >> (16 * (l & 1))) & 255u;
            const std::uint32_t i1 = (w32 >> (16 * (l & 1) + 8)) & 255u;
            const std::uint32_t sg = parity_signs8(aux >> (7 * l));
            q[2 * l]     = apply_sign4_nz(g[i0], sg & 15u);
            q[2 * l + 1] = apply_sign4_nz(g[i1], sg >> 4);
        }
        const float d = __fmul_rn(h2f_u16(ld16_g(blk)), 0.25f);
        f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(aux >> 28) + 1));
    } else if constexpr (TYPE == kTypeIQ3_S) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 110u;
        const int ib = kb & 7;
        const std::uint32_t w0 = ld32_g(blk + 2 + 8 * ib);
        const std::uint32_t w1 = ld32_g(blk + 6 + 8 * ib);
        const std::uint32_t qh_b = blk[66 + ib];
        const std::uint32_t sn4 = ld32_g(blk + 74 + 4 * ib);
        const int sc_nib = (ib & 1) ? (blk[106 + (ib >> 1)] >> 4) : (blk[106 + (ib >> 1)] & 15);
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t w32 = (l < 2) ? w0 : w1;
            const std::uint32_t i0 = ((w32 >> (16 * (l & 1))) & 255u) | ((qh_b << (8 - 2 * l)) & 256u);
            const std::uint32_t i1 = ((w32 >> (16 * (l & 1) + 8)) & 255u) | ((qh_b << (7 - 2 * l)) & 256u);
            const std::uint32_t sn = (sn4 >> (8 * l)) & 255u;
            q[2 * l]     = apply_sign4_nz(g[i0], sn & 15u);
            q[2 * l + 1] = apply_sign4_nz(g[i1], sn >> 4);
        }
        f0 = h2f_u16(ld16_g(blk)) * (1.0f + 2.0f * static_cast<float>(sc_nib));
    } else if constexpr (TYPE == kTypeQ2_K) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 84u;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        const std::uint8_t* qp = blk + 16 + 32 * n128;
        const std::uint32_t sb = ld16_g(blk + 2 * ib);
        const std::uint32_t sc0 = sb & 15u, m0 = (sb >> 4) & 15u;
        const std::uint32_t sc1 = (sb >> 8) & 15u, m1 = (sb >> 12) & 15u;
        std::uint32_t raw[8];
        if ((reinterpret_cast<std::uintptr_t>(qp) & 3u) == 0u) {
            const std::uint32_t* q32 = reinterpret_cast<const std::uint32_t*>(qp);
#pragma unroll
            for (int k = 0; k < 8; ++k) raw[k] = q32[k];
        } else {
            ld32x8_u16_safe(qp, raw);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = fold_q2k_u32(raw[k] >> sh, sc0);
#pragma unroll
        for (int k = 4; k < 8; ++k) q[k] = fold_q2k_u32(raw[k] >> sh, sc1);
        const std::uint32_t dm = ld32_g(blk + 80);
        f0 = h2f_u16(dm);
        const float dmin = h2f_u16(dm >> 16);
        f1 = dmin * static_cast<float>(m0);
        f2 = dmin * static_cast<float>(m1);
    } else if constexpr (TYPE == kTypeQ3_K) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 110u;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        const std::uint8_t* qp = blk + 32 + 32 * n128;
        std::uint32_t hmw[8], qsw[8];
        ld32x8_u16_safe(blk, hmw);
        ld32x8_u16_safe(qp, qsw);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (qsw[k] >> sh) & 0x03030303u;
            const std::uint32_t neg = ((~hmw[k]) >> ib) & 0x01010101u;
            q[k] = ql | (neg * 0xFCu);
        }
        int sc0, sc1;
        q3k_scales_pair(blk + 96, ib, sc0, sc1);
        const float d = h2f_u16(ld16_g(blk + 108));
        f0 = d * static_cast<float>(sc0);
        f1 = d * static_cast<float>(sc1);
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 144u;
        const int ib = kb & 7;
        const int sh = 4 * (ib & 1);
        const std::uint8_t* qp = blk + 16 + 32 * (ib >> 1);
        if ((reinterpret_cast<std::uintptr_t>(qp) & 15u) == 0u) {
            const uint4* q16 = reinterpret_cast<const uint4*>(qp);
            const uint4 v0 = q16[0], v1 = q16[1];
            q[0] = (v0.x >> sh) & 0x0F0F0F0Fu; q[1] = (v0.y >> sh) & 0x0F0F0F0Fu;
            q[2] = (v0.z >> sh) & 0x0F0F0F0Fu; q[3] = (v0.w >> sh) & 0x0F0F0F0Fu;
            q[4] = (v1.x >> sh) & 0x0F0F0F0Fu; q[5] = (v1.y >> sh) & 0x0F0F0F0Fu;
            q[6] = (v1.z >> sh) & 0x0F0F0F0Fu; q[7] = (v1.w >> sh) & 0x0F0F0F0Fu;
        } else {
            std::uint32_t raw[8];
            ld32x8_u16_safe(qp, raw);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = (raw[k] >> sh) & 0x0F0F0F0Fu;
        }
        const std::uint32_t dm = ld32_g(blk);
        const std::uint8_t* sc_b = blk + 4;
        int sc, m;
        if (ib < 4) {
            sc = sc_b[ib] & 63;
            m = sc_b[ib + 4] & 63;
        } else {
            sc = (sc_b[ib + 4] & 15) | ((sc_b[ib - 4] >> 6) << 4);
            m = (sc_b[ib + 4] >> 4) | ((sc_b[ib] >> 6) << 4);
        }
        f0 = h2f_u16(dm) * static_cast<float>(sc);
        f1 = h2f_u16(dm >> 16) * static_cast<float>(m);
    } else if constexpr (TYPE == kTypeQ6_K) {
        const std::uint8_t* blk = row_ptr + static_cast<std::size_t>(kb >> 3) * 210u;
        const int ib = kb & 7;
        const int n = ib >> 2, p = ib & 3;
        const std::uint8_t* qlp = blk + 64 * n + 32 * (p & 1);
        const std::uint8_t* qhp = blk + 128 + 32 * n;
        const int sl = 4 * (p >> 1), sh = 2 * p;
        std::uint32_t qlw[8], qhw[8];
        ld32x8_u16_safe(qlp, qlw);
        ld32x8_u16_safe(qhp, qhw);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t v = ((qlw[k] >> sl) & 0x0F0F0F0Fu) |
                                    (((qhw[k] >> sh) & 0x03030303u) << 4);
            q[k] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = h2f_u16(ld16_g(blk + 208));
        const int s0 = static_cast<std::int8_t>(blk[192 + 2 * ib]);
        const int s1 = static_cast<std::int8_t>(blk[192 + 2 * ib + 1]);
        f0 = d * static_cast<float>(s0);
        f1 = d * static_cast<float>(s1);
    }
}

// Warp-pair cooperative decoder for Turing sm_75: adjacent lanes (2k, 2k+1) share the exact same
// weight row and 256-elem super-block (uj = 0, 1 -> sub-blocks 2s and 2s+1), cutting global loads
// in half for Q2_K, Q3_K, Q4_K, and by 25% for Q6_K via __shfl_xor_sync(..., 1)!
template <int TYPE>
__device__ __forceinline__ void decode_subblock_pair(const std::uint8_t* __restrict__ row_ptr,
                                                     int kb, int uj, bool valid,
                                                     const void* __restrict__ sgrid,
                                                     std::uint32_t (&q)[8],
                                                     float& f0, float& f1, float& f2) {
    f0 = 0.0f;
    f1 = 0.0f;
    f2 = 0.0f;
    if constexpr (TYPE == kTypeQ3_K) {
        std::uint32_t mine[8];
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 110u) : nullptr;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        if (valid) {
            // uj=0 loads hm[0..31], uj=1 loads qs[0..31]; swap via warp shuffle (0 extra SMEM!).
            ld32x8_u16_safe(uj ? (blk + 32 + 32 * n128) : blk, mine);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) mine[k] = 0u;
        }
        std::uint32_t peer[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) peer[k] = __shfl_xor_sync(0xffffffffu, mine[k], 1);
        if (valid) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t hmw = uj ? peer[k] : mine[k];
                const std::uint32_t qsw = uj ? mine[k] : peer[k];
                const std::uint32_t ql = (qsw >> sh) & 0x03030303u;
                const std::uint32_t neg = ((~hmw) >> ib) & 0x01010101u;
                q[k] = ql | (neg * 0xFCu);
            }
            int sc0, sc1;
            q3k_scales_pair(blk + 96, ib, sc0, sc1);
            const float d = h2f_u16(ld16_g(blk + 108));
            f0 = d * static_cast<float>(sc0);
            f1 = d * static_cast<float>(sc1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        std::uint32_t half4[4];
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 144u) : nullptr;
        const int ib = kb & 7;
        const int sh = 4 * (ib & 1);
        if (valid) {
            const std::uint8_t* qp = blk + 16 + 32 * (ib >> 1) + 16 * uj;
            if ((reinterpret_cast<std::uintptr_t>(qp) & 15u) == 0u) {
                const uint4 v = *reinterpret_cast<const uint4*>(qp);
                half4[0] = v.x; half4[1] = v.y; half4[2] = v.z; half4[3] = v.w;
            } else {
                ld32x4_u16_safe(qp, half4);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) half4[k] = 0u;
        }
        std::uint32_t peer4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) peer4[k] = __shfl_xor_sync(0xffffffffu, half4[k], 1);
        if (valid) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k]     = ((uj ? peer4[k] : half4[k]) >> sh) & 0x0F0F0F0Fu;
                q[4 + k] = ((uj ? half4[k] : peer4[k]) >> sh) & 0x0F0F0F0Fu;
            }
            const std::uint32_t dm = ld32_g(blk);
            const std::uint8_t* sc_b = blk + 4;
            int sc, m;
            if (ib < 4) {
                sc = sc_b[ib] & 63;
                m = sc_b[ib + 4] & 63;
            } else {
                sc = (sc_b[ib + 4] & 15) | ((sc_b[ib - 4] >> 6) << 4);
                m = (sc_b[ib + 4] >> 4) | ((sc_b[ib] >> 6) << 4);
            }
            f0 = h2f_u16(dm) * static_cast<float>(sc);
            f1 = h2f_u16(dm >> 16) * static_cast<float>(m);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ2_K) {
        std::uint32_t half4[4];
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 84u) : nullptr;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        if (valid) {
            const std::uint8_t* qp = blk + 16 + 32 * n128 + 16 * uj;
            if ((reinterpret_cast<std::uintptr_t>(qp) & 3u) == 0u) {
                const std::uint32_t* q32 = reinterpret_cast<const std::uint32_t*>(qp);
#pragma unroll
                for (int k = 0; k < 4; ++k) half4[k] = q32[k];
            } else {
                ld32x4_u16_safe(qp, half4);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) half4[k] = 0u;
        }
        std::uint32_t peer4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) peer4[k] = __shfl_xor_sync(0xffffffffu, half4[k], 1);
        if (valid) {
            const std::uint32_t sb = ld16_g(blk + 2 * ib);
            const std::uint32_t sc0 = sb & 15u, m0 = (sb >> 4) & 15u;
            const std::uint32_t sc1 = (sb >> 8) & 15u, m1 = (sb >> 12) & 15u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k]     = fold_q2k_u32((uj ? peer4[k] : half4[k]) >> sh, sc0);
                q[4 + k] = fold_q2k_u32((uj ? half4[k] : peer4[k]) >> sh, sc1);
            }
            const std::uint32_t dm = ld32_g(blk + 80);
            f0 = h2f_u16(dm);
            const float dmin = h2f_u16(dm >> 16);
            f1 = dmin * static_cast<float>(m0);
            f2 = dmin * static_cast<float>(m1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        std::uint32_t qh4[4];
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 210u) : nullptr;
        const int ib = kb & 7;
        const int n = ib >> 2, p = ib & 3;
        if (valid) {
            ld32x4_u16_safe(blk + 128 + 32 * n + 16 * uj, qh4);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) qh4[k] = 0u;
        }
        std::uint32_t qh_peer[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) qh_peer[k] = __shfl_xor_sync(0xffffffffu, qh4[k], 1);
        if (valid) {
            std::uint32_t qlw[8];
            ld32x8_u16_safe(blk + 64 * n + 32 * (p & 1), qlw);
            const int sl = 4 * (p >> 1), sh = 2 * p;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t qh_lo = uj ? qh_peer[k] : qh4[k];
                const std::uint32_t qh_hi = uj ? qh4[k] : qh_peer[k];
                const std::uint32_t v0 = ((qlw[k] >> sl) & 0x0F0F0F0Fu) | (((qh_lo >> sh) & 0x03030303u) << 4);
                const std::uint32_t v1 = ((qlw[4 + k] >> sl) & 0x0F0F0F0Fu) | (((qh_hi >> sh) & 0x03030303u) << 4);
                q[k]     = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                q[4 + k] = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            }
            const float d = h2f_u16(ld16_g(blk + 208));
            const int s0 = static_cast<std::int8_t>(blk[192 + 2 * ib]);
            const int s1 = static_cast<std::int8_t>(blk[192 + 2 * ib + 1]);
            f0 = d * static_cast<float>(s0);
            f1 = d * static_cast<float>(s1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else {
        if (valid) {
            decode_subblock<TYPE>(row_ptr, kb, sgrid, q, f0, f1, f2);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    }
}

struct DevParams {
    const std::uint8_t* w;
    const void* const* w_ptrs;
    std::size_t w_ptr_byte_offset;
    std::int64_t w_rows;
    std::int64_t row_bytes;
    std::size_t expert_bytes;
    int kb_total;
    const std::uint8_t* xq;
    std::int64_t act_row_bytes;
    const std::int32_t* xq_row_map;
    const std::int32_t* bounds;
    const std::int32_t* ids;
    const LegacyTileDesc* tiles;
    std::int32_t n_tiles;
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ void prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 1: Turing (sm_75) INT8 Tensor-Core Kernel — mma.sync.aligned.m8n8k16 + ldmatrix.m8n8.x4
//
// Double-buffered SMEM stage (KS = 64 values = 2 ActBlocks per stage):
//   - wt[2][BM][80 B]  : decoded int8 weights (64 B + 16 B pad -> zero bank conflicts for ldmatrix)
//   - ws[2][BM][2]     : scale records per row per 32-val half (float4 for Q2_K, float2 for all others)
//   - sA[2][BN][80 B]  : 64 int8 activation codes + {d0, d1, s0, s1} in bytes 64..79
//   - srow[BN]         : gathered activation row index (-1 if past expert's row count)
//   - sgrid            : SMEM codebook (0..8 KiB)
//
// Single __syncthreads() per 64-K stage!
// SMEM totals:
//   - BM=64, BN=64 (NT=256): 22.8 KiB (Q3_K/Q4_K/Q6_K) .. 31.0 KiB (IQ2_S) -> FULL 2 CTAs/SM in 64 KiB!
//   - BM=64, BN=32 (NT=128): 17.6 KiB .. 25.8 KiB -> 2 CTAs/SM!
//   - BM=128, BN=64 (NT=256): 35.1 KiB .. 43.3 KiB -> 1 CTA/SM, 2x activation reuse!

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm4_t75(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
}

__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, std::uint32_t a, std::uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}

__device__ __forceinline__ void mma8_s8_acc(int& d0, int& d1, std::uint32_t a, std::uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma32_t75(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, kMagicI2F);
    mma8_s8_acc(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, kMagicI2F);
    mma8_s8_acc(d[2], d[3], a[3], b1);
}

__device__ __forceinline__ void mma16_t75(int (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, kMagicI2F);
    mma8_s8_c(d[2], d[3], a1, b0, kMagicI2F);
}

__device__ __forceinline__ float dotf_t75(int d) {
    return __int_as_float(d) - kMagicI2FF;
}
#endif

constexpr int kT75Wld = 80;    // 64 int8 + 16 pad (conflict-free ldmatrix stride)
constexpr int kT75Ald = 80;    // 64 int8 + {d0, d1, s0, s1}

template <int TYPE, int BM, int BN, int NBUF = 2>
struct T75Smem {
    using WsT = typename std::conditional<TYPE == kTypeQ2_K, float4, float2>::type;
    static constexpr std::size_t off_wt   = 0;
    static constexpr std::size_t sz_wt    = static_cast<std::size_t>(NBUF) * BM * kT75Wld;
    static constexpr std::size_t off_ws   = (off_wt + sz_wt + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_ws    = static_cast<std::size_t>(NBUF) * BM * 2 * sizeof(WsT);
    static constexpr std::size_t off_sa   = (off_ws + sz_ws + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_sa    = static_cast<std::size_t>(NBUF) * BN * kT75Ald;
    static constexpr std::size_t off_srow = (off_sa + sz_sa + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_srow  = static_cast<std::size_t>(BN) * sizeof(std::int32_t);
    static constexpr std::size_t off_grid = (off_srow + sz_srow + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_grid  = static_cast<std::size_t>(leg_grid_bytes(TYPE));
    static constexpr std::size_t bytes    = (off_grid + sz_grid + 15u) & ~std::size_t(15);
};

// Epilogue staging inside reused SMEM (per warp: 16 token rows x (WM_TILE + pad) or 8x36 FP32).
// For NT=256 (8 warps), 8 * 8 * 36 * 4 = 9,216 B <= sz_wt + sz_ws + sz_sa (~17.7..34 KiB).
[[maybe_unused]] constexpr int kT75EpStride = 36;
[[maybe_unused]] constexpr std::size_t kT75EpWarpBytes = 8u * kT75EpStride * sizeof(float);  // 1,152 B/warp

template <int TYPE, int BM, int BN, int WM, int WN, int MIN_CTA, int NBUF = 2>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, MIN_CTA)
pgemm_tc_sm75_k(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int WM_WARPS = BM / WM;
    [[maybe_unused]] constexpr int WN_WARPS = BN / WN;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;
    using SM = T75Smem<TYPE, BM, BN, NBUF>;
    using WsT = typename SM::WsT;
    static_assert(WM % 16 == 0 && WN == 16 && (2 * BM) <= NT && (NBUF == 1 || NBUF == 2), "T75 tile invariants");

    int z, tok0;
    if (p.tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= p.n_tiles) return;
        const LegacyTileDesc td = p.tiles[ti];
        z = td.z;
        tok0 = td.tok0;
    } else {
        z = static_cast<int>(blockIdx.z);
        tok0 = static_cast<int>(blockIdx.y) * BN;
    }
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    if (tok0 >= rows) return;
    const int nrows = min(BN, rows - tok0);
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    if (j0 >= p.w_rows) return;

    const std::uint8_t* wbase = nullptr;
    if (p.w_ptrs != nullptr) {
        const void* raw_p = p.w_ptrs[z];
        wbase = raw_p ? (static_cast<const std::uint8_t*>(raw_p) + p.w_ptr_byte_offset) : nullptr;
    } else {
        wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (wbase == nullptr) {
        // Null expert blob: zero-fill output slice cleanly.
        for (int idx = tid; idx < nrows * BM; idx += NT) {
            const int tk = idx / BM, j_loc = idx - tk * BM;
            if (j0 + j_loc < p.w_rows) {
                const int r = row0 + tok0 + tk;
                const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
                p.dst[o * p.ld_dst + j0 + j_loc] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint8_t* const wt = smem_raw + SM::off_wt;
    WsT* const ws = reinterpret_cast<WsT*>(smem_raw + SM::off_ws);
    std::uint8_t* const sA = smem_raw + SM::off_sa;
    std::int32_t* const srow = reinterpret_cast<std::int32_t*>(smem_raw + SM::off_srow);
    std::uint8_t* const sgrid = smem_raw + SM::off_grid;

    if constexpr (SM::sz_grid > 0) {
        const std::uint32_t* gs = reinterpret_cast<const std::uint32_t*>(leg_grid_src<TYPE>());
        std::uint32_t* gd = reinterpret_cast<std::uint32_t*>(sgrid);
        for (int i = tid; i < static_cast<int>(SM::sz_grid / 4); i += NT) gd[i] = gs[i];
    }
    if (tid < BN) {
        const int r_abs = row0 + tok0 + tid;
        srow[tid] = (tid < nrows) ? (p.xq_row_map != nullptr ? p.xq_row_map[r_abs] : r_abs) : -1;
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wm = warp % WM_WARPS;
    const int wn = warp / WM_WARPS;
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (wm * WM + 8 * (lm & 1) + l8) * kT75Wld + 16 * (lm >> 1);
    const int b_off = (wn * WN + 8 * (lm >> 1) + l8) * kT75Ald + 16 * (lm & 1);

    const bool dec_w = (tid < 2 * BM);
    const int ur = tid >> 1;
    const int uj = tid & 1;
    const std::int64_t g_wrow = j0 + ur;
    const bool w_valid = dec_w && (g_wrow < p.w_rows);
    const std::uint8_t* const w_row_ptr = w_valid ? (wbase + g_wrow * p.row_bytes) : nullptr;

    // Helper: decode weights (warp-pair cooperative!) + load activations for 64-K stage `s` into SMEM slot `buf`.
    auto load_stage = [&](int s, int buf) {
        const int kb = 2 * s + uj;
        if (dec_w) {
            std::uint32_t q[8];
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
            decode_subblock_pair<TYPE>(w_row_ptr, kb, uj, w_valid && (kb < p.kb_total), sgrid, q, f0, f1, f2);
            uint4* dst_w = reinterpret_cast<uint4*>(wt + (static_cast<std::size_t>(buf) * BM + ur) * kT75Wld + 32 * uj);
            dst_w[0] = make_uint4(q[0], q[1], q[2], q[3]);
            dst_w[1] = make_uint4(q[4], q[5], q[6], q[7]);
            WsT* dst_s = ws + (static_cast<std::size_t>(buf) * BM + ur) * 2 + uj;
            if constexpr (TYPE == kTypeQ2_K) *dst_s = make_float4(f0, f1, f2, 0.0f);
            else *dst_s = make_float2(f0, f1);
        }
        // Load activations for BN tokens x 2 ActBlocks (each 40 B = {d, s, q[32]} -> 80 B compact SMEM row).
        std::uint8_t* const sa_buf = sA + static_cast<std::size_t>(buf) * BN * kT75Ald;
        for (int u = tid; u < 2 * BN; u += NT) {
            const int tk = u >> 1;
            const int h = u & 1;
            const int sr = srow[tk];
            const int kba = 2 * s + h;
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
            float da = 0.0f;
            [[maybe_unused]] float sa_v = 0.0f;
            if (sr >= 0 && kba < p.kb_total) {
                const std::uint8_t* ap = p.xq + static_cast<std::int64_t>(sr) * p.act_row_bytes +
                                         static_cast<std::int64_t>(kba) * 40;
                const float* apf = reinterpret_cast<const float*>(ap);
                da = apf[0];
                if constexpr (leg_has_min32(TYPE)) sa_v = apf[1];
                if ((reinterpret_cast<std::uintptr_t>(ap) & 7u) == 0u) {
                    const uint2* qp2 = reinterpret_cast<const uint2*>(ap + 8);
                    const uint2 a0 = qp2[0], a1 = qp2[1], a2 = qp2[2], a3 = qp2[3];
                    q0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                    q1 = make_uint4(a2.x, a2.y, a3.x, a3.y);
                } else {
                    const std::uint32_t* qp = reinterpret_cast<const std::uint32_t*>(ap + 8);
                    q0 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
                    q1 = make_uint4(qp[4], qp[5], qp[6], qp[7]);
                }
            }
            uint4* da_dst = reinterpret_cast<uint4*>(sa_buf + tk * kT75Ald + 32 * h);
            da_dst[0] = q0;
            da_dst[1] = q1;
            float* df_dst = reinterpret_cast<float*>(sa_buf + tk * kT75Ald + 64);
            df_dst[h] = da;
            if constexpr (leg_has_min32(TYPE)) df_dst[2 + h] = sa_v;
        }
    };

    const int nstages = (p.kb_total + 1) >> 1;
    // Prefetch first 2 super-blocks into L2 for this thread's weight row.
    if (w_valid) {
        const int sb_bytes = (TYPE == kTypeQ8_0) ? (8 * 34) : leg_block_bytes(TYPE);
        prefetch_l2(w_row_ptr + (uj ? sb_bytes - 1 : 0));
        if (p.kb_total > 8) prefetch_l2(w_row_ptr + sb_bytes + (uj ? sb_bytes - 1 : 0));
    }

    if constexpr (NBUF == 2) {
        load_stage(0, 0);
        __syncthreads();
    }

    float acc[MI][NI][4];
#pragma unroll
    for (int im = 0; im < MI; ++im)
#pragma unroll
        for (int in = 0; in < NI; ++in)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[im][in][q] = 0.0f;

    const bool warp_active = (wn * WN < nrows);
    const bool n1_active = (wn * WN + 8 < nrows);

    for (int s = 0; s < nstages; ++s) {
        const int cur = (NBUF == 2) ? (s & 1) : 0;
        if constexpr (NBUF == 1) {
            load_stage(s, 0);
            __syncthreads();
        }

        if (w_valid && (s & 3) == 0) {
            const int next_sb = (s >> 2) + 2;
            if (next_sb * 8 < p.kb_total) {
                const int sb_bytes = (TYPE == kTypeQ8_0) ? (8 * 34) : leg_block_bytes(TYPE);
                prefetch_l2(w_row_ptr + static_cast<std::size_t>(next_sb) * sb_bytes + (uj ? sb_bytes - 1 : 0));
            }
        }

        if (warp_active) {
            const std::uint8_t* const W = wt + static_cast<std::size_t>(cur) * BM * kT75Wld;
            const WsT* const S = ws + static_cast<std::size_t>(cur) * BM * 2;
            const std::uint8_t* const A = sA + static_cast<std::size_t>(cur) * BN * kT75Ald;

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float dxh[2][2];
                [[maybe_unused]] float sxh[2][2];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int tk = wn * WN + 8 * n + 2 * tig + cc;
                        const float* af = reinterpret_cast<const float*>(A + tk * kT75Ald + 64);
                        dxh[n][cc] = af[h];
                        if constexpr (leg_has_min32(TYPE)) sxh[n][cc] = af[2 + h];
                    }
                }

                std::uint32_t bq[4];
                ldsm4_t75(bq, A + b_off + 32 * h);

                [[maybe_unused]] float q2_s0[2][2], q2_s1[2][2];
                if constexpr (TYPE == kTypeQ2_K) {
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        int t0 = __dp4a(static_cast<int>(bq[2 * n]), 0x01010101, 0);
                        int t1 = __dp4a(static_cast<int>(bq[2 * n + 1]), 0x01010101, 0);
                        t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
                        t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
                        t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
                        t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
                        q2_s0[n][0] = static_cast<float>(__shfl_sync(0xffffffffu, t0, 8 * tig)) * dxh[n][0];
                        q2_s0[n][1] = static_cast<float>(__shfl_sync(0xffffffffu, t0, 8 * tig + 4)) * dxh[n][1];
                        q2_s1[n][0] = static_cast<float>(__shfl_sync(0xffffffffu, t1, 8 * tig)) * dxh[n][0];
                        q2_s1[n][1] = static_cast<float>(__shfl_sync(0xffffffffu, t1, 8 * tig + 4)) * dxh[n][1];
                    }
                }

#pragma unroll
                for (int im = 0; im < MI; ++im) {
                    std::uint32_t a[4];
                    ldsm4_t75(a, W + a_off + 16 * im * kT75Wld + 32 * h);
                    const WsT swa = S[(wm * WM + 16 * im + g) * 2 + h];
                    const WsT swb = S[(wm * WM + 16 * im + 8 + g) * 2 + h];

#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !n1_active) break;
                        if constexpr (leg_is_k16(TYPE)) {
                            int d0[4], d1[4];
                            mma16_t75(d0, a[0], a[1], bq[2 * n]);
                            mma16_t75(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float w_lo = (q < 2) ? swa.x : swb.x;
                                const float w_hi = (q < 2) ? swa.y : swb.y;
                                const float v = fmaf(w_hi, dotf_t75(d1[q]), w_lo * dotf_t75(d0[q]));
                                acc[im][n][q] = fmaf(dxh[n][q & 1], v, acc[im][n][q]);
                            }
                        } else if constexpr (TYPE == kTypeQ2_K) {
                            int d[4];
                            mma32_t75(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int cc = q & 1;
                                const WsT& sw = (q < 2) ? swa : swb;
                                float r = fmaf(sw.x * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                r = fmaf(-sw.y, q2_s0[n][cc], r);
                                r = fmaf(-sw.z, q2_s1[n][cc], r);
                                acc[im][n][q] = r;
                            }
                        } else {
                            int d[4];
                            mma32_t75(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int cc = q & 1;
                                const float w_sc = (q < 2) ? swa.x : swb.x;
                                acc[im][n][q] = fmaf(w_sc * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                if constexpr (leg_has_min32(TYPE)) {
                                    const float w_mn = (q < 2) ? swa.y : swb.y;
                                    acc[im][n][q] = fmaf(-w_mn, sxh[n][cc], acc[im][n][q]);
                                }
                            }
                        }
                    }
                }
            }
        }

        if constexpr (NBUF == 2) {
            if (s + 1 < nstages) load_stage(s + 1, cur ^ 1);
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    // ---- Coalesced FP32 Epilogue: reuse SMEM to transpose (weight_row, token) -> (token, weight_row)
    // so every warp writes contiguous float4s along `j` (the inner dimension of dst[o * ld_dst + j]).
    if (!warp_active) return;
    float* const ep = reinterpret_cast<float*>(smem_raw + static_cast<std::size_t>(warp) * kT75EpWarpBytes);
    const bool vec_ok = ((p.ld_dst & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(p.dst) & 15u) == 0u);
    const int c_lane = lane & 7;    // 0..7 -> 4 * c_lane covers 32 floats
    const int r_off = lane >> 3;    // 0..3 -> 2 iterations cover 8 token rows

#pragma unroll
    for (int n = 0; n < NI; ++n) {
        if (n == 1 && !n1_active) break;
        const int tk_base = wn * WN + 8 * n;
#pragma unroll
        for (int p32 = 0; p32 < MI; p32 += 2) {
            // Stage 8 token rows x 32 weight columns (two 16-row m-tiles if MI >= 2, else 16 cols).
            constexpr int kBatchM = (MI >= 2) ? 2 : 1;
#pragma unroll
            for (int ii = 0; ii < kBatchM; ++ii) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lr = 2 * tig + (q & 1);
                    const int lc = 16 * ii + 8 * (q >> 1) + g;
                    ep[lr * kT75EpStride + lc] = acc[p32 + ii][n][q];
                }
            }
            __syncwarp();
            const std::int64_t j_base = j0 + wm * WM + 16 * p32;
            const int cols_in_batch = 16 * kBatchM;
            if (vec_ok && j_base + cols_in_batch <= p.w_rows) {
                if (4 * c_lane < cols_in_batch) {
#pragma unroll
                    for (int rh = 0; rh < 2; ++rh) {
                        const int lr = r_off + 4 * rh;
                        if (tk_base + lr < nrows) {
                            const int r = row0 + tok0 + tk_base + lr;
                            const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
                            const float4 v4 = *reinterpret_cast<const float4*>(ep + lr * kT75EpStride + 4 * c_lane);
                            *reinterpret_cast<float4*>(p.dst + o * p.ld_dst + j_base + 4 * c_lane) = v4;
                        }
                    }
                }
            } else {
                for (int idx = lane; idx < 8 * cols_in_batch; idx += 32) {
                    const int lr = idx / cols_in_batch;
                    const int lc = idx - lr * cols_in_batch;
                    if (tk_base + lr < nrows && j_base + lc < p.w_rows) {
                        const int r = row0 + tok0 + tk_base + lr;
                        const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
                        p.dst[o * p.ld_dst + j_base + lc] = ep[lr * kT75EpStride + lc];
                    }
                }
            }
            __syncwarp();
        }
    }
#else
    (void) p;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 2: Volta (sm_70) FP16 HMMA Kernel — exact integer-in-FP16 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//
// Tile geometry: BM = 64 weight rows x BN in {32, 64} routed tokens, KS = 128 values (4 ActBlocks) per stage.
//   - Zero bank-conflict SMEM stride: kV70Ldh = 132 halves (66 words/row -> 66 % 32 = 2, 8*66 % 32 = 16 ->
//     quadpairs 0,2 hit banks 0..15 and quadpairs 1,3 hit banks 16..31 with 0 conflicts across all 32 lanes!).
//   - Bit-exact int8 -> FP16 conversion (i8_to_h2x2): every int8 in [-128..127] converts with 0 error,
//     and every 32-val dot product is an exact integer < 2^20 < 2^24 -> exact in FP32!
//   - For K16 formats (IQ2_S, Q6_K), halves k=0..15 and k=16..31 reuse the SAME p0[2][8] register array,
//     saving 16 registers and guaranteeing 0 spills + full 2 CTAs/SM in Volta's 96 KiB opt-in SMEM!

constexpr int kV70Bm  = 64;
[[maybe_unused]] constexpr int kV70Ks  = 128;   // 4 sub-blocks of 32 values per stage
constexpr int kV70Ldh = 132;   // halves per row (128 + 4 pad -> 0 bank conflicts on m8n8k4!)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
// 4-lane warp-quad cooperative decoder for Volta sm_70: lanes (4k + 0..3) share the exact same weight row
// and 128-elem half of the same 256-elem super-block, cutting global loads 4x for Q2_K/Q3_K, 2x for Q4_K,
// and 2.25x for Q6_K via __shfl_sync / __shfl_xor_sync!
template <int TYPE>
__device__ __forceinline__ void decode_subblock_quad(const std::uint8_t* __restrict__ row_ptr,
                                                     int kb, int wp, bool valid,
                                                     const void* __restrict__ sgrid,
                                                     std::uint32_t (&q)[8],
                                                     float& f0, float& f1, float& f2) {
    f0 = 0.0f;
    f1 = 0.0f;
    f2 = 0.0f;
    [[maybe_unused]] const int lane_base = (static_cast<int>(threadIdx.x) & 31) & ~3;
    if constexpr (TYPE == kTypeQ2_K) {
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 84u) : nullptr;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        std::uint32_t my0 = 0u, my1 = 0u;
        if (valid) {
            const std::uint8_t* qp = blk + 16 + 32 * n128 + 8 * wp;
            if ((reinterpret_cast<std::uintptr_t>(qp) & 3u) == 0u) {
                const std::uint32_t* q32 = reinterpret_cast<const std::uint32_t*>(qp);
                my0 = q32[0]; my1 = q32[1];
            } else {
                ld32x2_u16_safe(qp, my0, my1);
            }
        }
        std::uint32_t raw[8];
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            raw[2 * src]     = __shfl_sync(0xffffffffu, my0, lane_base + src);
            raw[2 * src + 1] = __shfl_sync(0xffffffffu, my1, lane_base + src);
        }
        if (valid) {
            const std::uint32_t sb = ld16_g(blk + 2 * ib);
            const std::uint32_t sc0 = sb & 15u, m0 = (sb >> 4) & 15u;
            const std::uint32_t sc1 = (sb >> 8) & 15u, m1 = (sb >> 12) & 15u;
#pragma unroll
            for (int k = 0; k < 4; ++k) q[k] = fold_q2k_u32(raw[k] >> sh, sc0);
#pragma unroll
            for (int k = 4; k < 8; ++k) q[k] = fold_q2k_u32(raw[k] >> sh, sc1);
            const std::uint32_t dm = ld32_g(blk + 80);
            f0 = h2f_u16(dm);
            const float dmin = h2f_u16(dm >> 16);
            f1 = dmin * static_cast<float>(m0);
            f2 = dmin * static_cast<float>(m1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ3_K) {
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 110u) : nullptr;
        const int ib = kb & 7;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        std::uint32_t hm0 = 0u, hm1 = 0u, qs0 = 0u, qs1 = 0u;
        if (valid) {
            ld32x2_u16_safe(blk + 8 * wp, hm0, hm1);
            ld32x2_u16_safe(blk + 32 + 32 * n128 + 8 * wp, qs0, qs1);
        }
        std::uint32_t hmw[8], qsw[8];
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            hmw[2 * src]     = __shfl_sync(0xffffffffu, hm0, lane_base + src);
            hmw[2 * src + 1] = __shfl_sync(0xffffffffu, hm1, lane_base + src);
            qsw[2 * src]     = __shfl_sync(0xffffffffu, qs0, lane_base + src);
            qsw[2 * src + 1] = __shfl_sync(0xffffffffu, qs1, lane_base + src);
        }
        if (valid) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const std::uint32_t ql = (qsw[k] >> sh) & 0x03030303u;
                const std::uint32_t neg = ((~hmw[k]) >> ib) & 0x01010101u;
                q[k] = ql | (neg * 0xFCu);
            }
            int sc0, sc1;
            q3k_scales_pair(blk + 96, ib, sc0, sc1);
            const float d = h2f_u16(ld16_g(blk + 108));
            f0 = d * static_cast<float>(sc0);
            f1 = d * static_cast<float>(sc1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        const int uj = wp & 1;
        decode_subblock_pair<kTypeQ4_K>(row_ptr, kb, uj, valid, sgrid, q, f0, f1, f2);
    } else if constexpr (TYPE == kTypeQ6_K) {
        const std::uint8_t* blk = valid ? (row_ptr + static_cast<std::size_t>(kb >> 3) * 210u) : nullptr;
        const int ib = kb & 7;
        const int n = ib >> 2, p = ib & 3;
        std::uint32_t qh0 = 0u, qh1 = 0u;
        std::uint32_t ql4[4];
        if (valid) {
            ld32x2_u16_safe(blk + 128 + 32 * n + 8 * wp, qh0, qh1);
            ld32x4_u16_safe(blk + 64 * n + 32 * (p & 1) + 16 * (p >> 1), ql4);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) ql4[k] = 0u;
        }
        std::uint32_t qhw[8], ql_peer[4];
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            qhw[2 * src]     = __shfl_sync(0xffffffffu, qh0, lane_base + src);
            qhw[2 * src + 1] = __shfl_sync(0xffffffffu, qh1, lane_base + src);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) ql_peer[k] = __shfl_xor_sync(0xffffffffu, ql4[k], 2);
        if (valid) {
            const int hi_half = p >> 1;
            const int sl = 4 * hi_half, sh = 2 * p;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t ql_lo = hi_half ? ql_peer[k] : ql4[k];
                const std::uint32_t ql_hi = hi_half ? ql4[k] : ql_peer[k];
                const std::uint32_t v0 = ((ql_lo >> sl) & 0x0F0F0F0Fu) | (((qhw[k] >> sh) & 0x03030303u) << 4);
                const std::uint32_t v1 = ((ql_hi >> sl) & 0x0F0F0F0Fu) | (((qhw[4 + k] >> sh) & 0x03030303u) << 4);
                q[k]     = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                q[4 + k] = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            }
            const float d = h2f_u16(ld16_g(blk + 208));
            const int s0 = static_cast<std::int8_t>(blk[192 + 2 * ib]);
            const int s1 = static_cast<std::int8_t>(blk[192 + 2 * ib + 1]);
            f0 = d * static_cast<float>(s0);
            f1 = d * static_cast<float>(s1);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else {
        if (valid) {
            decode_subblock<TYPE>(row_ptr, kb, sgrid, q, f0, f1, f2);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    }
}

// Exact conversion of 4 signed int8 bytes in `w` to 4 IEEE binary16 values packed in `uint2`.
__device__ __forceinline__ uint2 i8_to_h2x2(std::uint32_t w) {
    const std::uint32_t c = w ^ 0x80808080u;
    const std::uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140u);
    const std::uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362u);
    const std::uint32_t m_bits = 0x64806480u;  // {1152.0h, 1152.0h}
    const __half2 m = *reinterpret_cast<const __half2*>(&m_bits);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const std::uint32_t*>(&l),
                      *reinterpret_cast<const std::uint32_t*>(&h));
}

__device__ __forceinline__ void mma884_v70(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

template <int TYPE, int BN>
struct V70Smem {
    using WfT = typename std::conditional<TYPE == kTypeQ2_K, float3, float2>::type;
    using AfT = typename std::conditional<TYPE == kTypeQ2_K, float3,
                typename std::conditional<TYPE == kTypeQ4_K, float2, float>::type>::type;
    static constexpr std::size_t off_sw   = 0;
    static constexpr std::size_t sz_sw    = static_cast<std::size_t>(kV70Bm) * kV70Ldh * sizeof(__half);
    static constexpr std::size_t off_sa   = (off_sw + sz_sw + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_sa    = static_cast<std::size_t>(BN) * kV70Ldh * sizeof(__half);
    static constexpr std::size_t off_wf   = (off_sa + sz_sa + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_wf    = static_cast<std::size_t>(kV70Bm) * 4u * sizeof(WfT);
    static constexpr std::size_t off_af   = (off_wf + sz_wf + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_af    = static_cast<std::size_t>(BN) * 4u * sizeof(AfT);
    static constexpr std::size_t off_srow = (off_af + sz_af + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_srow  = static_cast<std::size_t>(BN) * sizeof(std::int32_t);
    static constexpr std::size_t off_grid = (off_srow + sz_srow + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_grid  = static_cast<std::size_t>(leg_grid_bytes(TYPE));
    static constexpr std::size_t bytes    = (off_grid + sz_grid + 15u) & ~std::size_t(15);
};

template <int TYPE, int BN, int NT, int MIN_CTA>
__global__ void __launch_bounds__(NT, MIN_CTA)
pgemm_tc_sm70_k(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    using SM = V70Smem<TYPE, BN>;
    using WfT = typename SM::WfT;
    using AfT = typename SM::AfT;
    static_assert((BN == 64 && NT == 256) || (BN == 32 && NT == 128), "V70 tile configs");

    int z, tok0;
    if (p.tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= p.n_tiles) return;
        const LegacyTileDesc td = p.tiles[ti];
        z = td.z;
        tok0 = td.tok0;
    } else {
        z = static_cast<int>(blockIdx.z);
        tok0 = static_cast<int>(blockIdx.y) * BN;
    }
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    if (tok0 >= rows) return;
    const int nrows = min(BN, rows - tok0);
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * kV70Bm;
    if (j0 >= p.w_rows) return;

    const std::uint8_t* wbase = nullptr;
    if (p.w_ptrs != nullptr) {
        const void* raw_p = p.w_ptrs[z];
        wbase = raw_p ? (static_cast<const std::uint8_t*>(raw_p) + p.w_ptr_byte_offset) : nullptr;
    } else {
        wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (wbase == nullptr) {
        for (int idx = tid; idx < nrows * kV70Bm; idx += NT) {
            const int tk = idx / kV70Bm, j_loc = idx - tk * kV70Bm;
            if (j0 + j_loc < p.w_rows) {
                const int r = row0 + tok0 + tk;
                const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
                p.dst[o * p.ld_dst + j0 + j_loc] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    __half* const s_w = reinterpret_cast<__half*>(smem_raw + SM::off_sw);
    __half* const s_a = reinterpret_cast<__half*>(smem_raw + SM::off_sa);
    WfT* const s_wf = reinterpret_cast<WfT*>(smem_raw + SM::off_wf);
    AfT* const s_af = reinterpret_cast<AfT*>(smem_raw + SM::off_af);
    std::int32_t* const srow = reinterpret_cast<std::int32_t*>(smem_raw + SM::off_srow);
    std::uint8_t* const sgrid = smem_raw + SM::off_grid;

    if constexpr (SM::sz_grid > 0) {
        const std::uint32_t* gs = reinterpret_cast<const std::uint32_t*>(leg_grid_src<TYPE>());
        std::uint32_t* gd = reinterpret_cast<std::uint32_t*>(sgrid);
        for (int i = tid; i < static_cast<int>(SM::sz_grid / 4); i += NT) gd[i] = gs[i];
    }
    if (tid < BN) {
        const int r_abs = row0 + tok0 + tid;
        srow[tid] = (tid < nrows) ? (p.xq_row_map != nullptr ? p.xq_row_map[r_abs] : r_abs) : -1;
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3, hh = lane >> 4;
    const int r0 = 16 * (warp & 3) + 8 * (qp & 1);
    const int c0 = 32 * (warp >> 2) + 8 * (qp >> 1);
    const __half* const a_row = s_w + (r0 + tl) * kV70Ldh;
    const __half* const b_col0 = s_a + (c0 + tl) * kV70Ldh;
    const __half* const b_col1 = b_col0 + 16 * kV70Ldh;

    float acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

    const int nstages = (p.kb_total + 3) >> 2;
    const bool warp_active = (32 * (warp >> 2) < nrows);
    const bool j1_active = (32 * (warp >> 2) + 16 < nrows);

    // Stage loader: decode 64 x 4 weight sub-blocks (4-lane warp-quad cooperative!) + BN x 4 ActBlocks into SMEM FP16.
    auto stage_load = [&](int st) {
        // 1) Weights: 256 sub-blocks = 64 rows x 4 sub-blocks
        for (int u = tid; u < kV70Bm * 4; u += NT) {
            const int wr = u >> 2, wp = u & 3;
            const int kb = 4 * st + wp;
            std::uint32_t q[8];
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
            const bool valid = (j0 + wr < p.w_rows) && (kb < p.kb_total);
            const std::uint8_t* rp = valid ? (wbase + (j0 + wr) * p.row_bytes) : nullptr;
            decode_subblock_quad<TYPE>(rp, kb, wp, valid, sgrid, q, f0, f1, f2);
            uint2* dst = reinterpret_cast<uint2*>(s_w + wr * kV70Ldh + wp * 32);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = i8_to_h2x2(q[k]);
            if constexpr (TYPE == kTypeQ2_K) s_wf[wr * 4 + wp] = make_float3(f0, f1, f2);
            else s_wf[wr * 4 + wp] = make_float2(f0, f1);
        }
        // 2) Activations: BN x 4 ActBlocks
        for (int u = tid; u < BN * 4; u += NT) {
            const int ar = u >> 2, ap = u & 3;
            const int kb = 4 * st + ap;
            const int sr = srow[ar];
            std::uint32_t aq[8];
            float da = 0.0f;
            [[maybe_unused]] float sa_v = 0.0f;
            if (sr >= 0 && kb < p.kb_total) {
                const std::uint8_t* ptr = p.xq + static_cast<std::int64_t>(sr) * p.act_row_bytes +
                                          static_cast<std::int64_t>(kb) * 40;
                const float* apf = reinterpret_cast<const float*>(ptr);
                da = apf[0];
                if constexpr (TYPE == kTypeQ4_K) sa_v = apf[1];
                if ((reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u) {
                    const uint2* qp2 = reinterpret_cast<const uint2*>(ptr + 8);
                    const uint2 a0 = qp2[0], a1 = qp2[1], a2 = qp2[2], a3 = qp2[3];
                    aq[0] = a0.x; aq[1] = a0.y; aq[2] = a1.x; aq[3] = a1.y;
                    aq[4] = a2.x; aq[5] = a2.y; aq[6] = a3.x; aq[7] = a3.y;
                } else {
                    const std::uint32_t* qp_a = reinterpret_cast<const std::uint32_t*>(ptr + 8);
#pragma unroll
                    for (int k = 0; k < 8; ++k) aq[k] = qp_a[k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) aq[k] = 0u;
            }
            uint2* dst = reinterpret_cast<uint2*>(s_a + ar * kV70Ldh + ap * 32);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = i8_to_h2x2(aq[k]);
            if constexpr (TYPE == kTypeQ2_K) {
                int qs0 = 0, qs1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) qs0 = __dp4a(static_cast<int>(aq[k]), 0x01010101, qs0);
#pragma unroll
                for (int k = 4; k < 8; ++k) qs1 = __dp4a(static_cast<int>(aq[k]), 0x01010101, qs1);
                s_af[ar * 4 + ap] = make_float3(da, da * static_cast<float>(qs0), da * static_cast<float>(qs1));
            } else if constexpr (TYPE == kTypeQ4_K) {
                s_af[ar * 4 + ap] = make_float2(da, sa_v);
            } else {
                s_af[ar * 4 + ap] = da;
            }
        }
    };

    for (int st = 0; st < nstages; ++st) {
        stage_load(st);
        __syncthreads();

        // Prefetch next stage's weight super-blocks into L2 while m8n8k4 computes.
        if (st + 1 < nstages && (st & 1) == 0 && (j0 + (tid >> 2)) < p.w_rows && (tid & 3) == 0) {
            const int next_sb = ((st + 1) * 4) >> 3;
            const int sb_bytes = (TYPE == kTypeQ8_0) ? (8 * 34) : leg_block_bytes(TYPE);
            if (next_sb * 8 < p.kb_total) {
                prefetch_l2(wbase + (j0 + (tid >> 2)) * p.row_bytes + static_cast<std::size_t>(next_sb) * sb_bytes);
            }
        }

        if (warp_active) {
            const int nb = min(4, p.kb_total - 4 * st);
#pragma unroll 1
            for (int blk = 0; blk < nb; ++blk) {
                AfT afv[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (j == 1 && !j1_active) break;
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const int col_idx = c0 + 16 * j + ((cc & 2) << 1) + (gg & 2) + (cc & 1);
                        afv[j][cc] = s_af[col_idx * 4 + blk];
                    }
                }

                if constexpr (leg_is_k16(TYPE)) {
                    // Process 16-element half 0 then half 1 reusing a single p0[2][8] -> 0 spills!
#pragma unroll
                    for (int half_idx = 0; half_idx < 2; ++half_idx) {
                        float p0[2][8];
#pragma unroll
                        for (int j = 0; j < 2; ++j)
#pragma unroll
                            for (int i = 0; i < 8; ++i) p0[j][i] = 0.0f;
#pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            const int k = 32 * blk + 16 * half_idx + 4 * kk;
                            const uint2 a = *reinterpret_cast<const uint2*>(a_row + k);
                            const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
                            mma884_v70(p0[0], a, b0);
                            if (j1_active) {
                                const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                                mma884_v70(p0[1], a, b1);
                            }
                        }
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                            const WfT wf = s_wf[row * 4 + blk];
                            const float w_sc = (half_idx == 0) ? wf.x : wf.y;
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                if (j == 1 && !j1_active) break;
#pragma unroll
                                for (int cc = 0; cc < 4; ++cc) {
                                    const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                                    acc[j][i] = fmaf(p0[j][i], w_sc * afv[j][cc], acc[j][i]);
                                }
                            }
                        }
                    }
                } else {
                    float p0[2][8];
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int i = 0; i < 8; ++i) p0[j][i] = 0.0f;
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const int k = 32 * blk + 4 * kk;
                        const uint2 a = *reinterpret_cast<const uint2*>(a_row + k);
                        const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
                        mma884_v70(p0[0], a, b0);
                        if (j1_active) {
                            const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                            mma884_v70(p0[1], a, b1);
                        }
                    }
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                        const WfT wf = s_wf[row * 4 + blk];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            if (j == 1 && !j1_active) break;
#pragma unroll
                            for (int cc = 0; cc < 4; ++cc) {
                                const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                                if constexpr (TYPE == kTypeQ2_K) {
                                    const float3 af = afv[j][cc];
                                    float r = fmaf(p0[j][i], wf.x * af.x, acc[j][i]);
                                    r = fmaf(-wf.y, af.y, r);
                                    r = fmaf(-wf.z, af.z, r);
                                    acc[j][i] = r;
                                } else if constexpr (TYPE == kTypeQ4_K) {
                                    const float2 af = afv[j][cc];
                                    acc[j][i] = fmaf(p0[j][i], wf.x * af.x, acc[j][i]);
                                    acc[j][i] = fmaf(-wf.y, af.y, acc[j][i]);
                                } else {
                                    acc[j][i] = fmaf(p0[j][i], wf.x * afv[j][cc], acc[j][i]);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- Coalesced FP32 Epilogue via reused SMEM: transpose [64 weight_rows][BN tokens] -> [BN tokens][64 cols]
    // 64 rows * 68 stride (64 + 4 pad) * 4 B = 17,408 B <= sz_sw + sz_sa (25,344..33,792 B)!
    constexpr int kEpLd = 68;
    float* const ep = reinterpret_cast<float*>(smem_raw);
    if (warp_active) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j == 1 && !j1_active) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int w_loc = r0 + (gg & 1) + (i & 2) + 4 * hh;
                const int tk = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                if (tk < nrows) ep[tk * kEpLd + w_loc] = acc[j][i];
            }
        }
    }
    __syncthreads();

    const bool vec_ok = ((p.ld_dst & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(p.dst) & 15u) == 0u) &&
                        (j0 + kV70Bm <= p.w_rows);
    if (vec_ok) {
        // 16 float4 per token row -> coalesced 128-B cache-line writes!
        for (int idx = tid; idx < nrows * 16; idx += NT) {
            const int tk = idx >> 4;
            const int c4 = (idx & 15) * 4;
            const int r = row0 + tok0 + tk;
            const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
            const float4 v4 = *reinterpret_cast<const float4*>(ep + tk * kEpLd + c4);
            *reinterpret_cast<float4*>(p.dst + o * p.ld_dst + j0 + c4) = v4;
        }
    } else {
        for (int idx = tid; idx < nrows * kV70Bm; idx += NT) {
            const int tk = idx / kV70Bm;
            const int j_loc = idx - tk * kV70Bm;
            if (j0 + j_loc < p.w_rows) {
                const int r = row0 + tok0 + tk;
                const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
                p.dst[o * p.ld_dst + j0 + j_loc] = ep[tk * kEpLd + j_loc];
            }
        }
    }
#else
    (void) p;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side architecture detection, SMEM configuration & dispatch.

bool icontains_ci(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    for (const char* p = hay; *p; ++p) {
        std::size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}

bool sm75_has_tensor_cores_name(const char* name) {
    return icontains_ci(name, "RTX 20") || icontains_ci(name, "TITAN RTX") ||
           icontains_ci(name, "Quadro RTX") || icontains_ci(name, "Tesla T");
}

struct DevCaps {
    bool init = false;
    int cc = 0;
    int smem_optin = 0;
    bool turing_tc = false;
};

DevCaps query_dev_caps(int device) {
    static DevCaps cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    DevCaps& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            int so = 0;
            if (cudaDeviceGetAttribute(&so, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess)
                c.smem_optin = so;
            else
                c.smem_optin = static_cast<int>(prop.sharedMemPerBlock);
            c.turing_tc = (c.cc == 75) && sm75_has_tensor_cores_name(prop.name);
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

template <typename K>
bool ensure_smem_attr(K kernel, std::size_t bytes, bool prefer_max_shared) {
    static std::mutex mu;
    struct Entry { const void* fn; int dev; };
    static Entry entries[512];
    static int n_entries = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const void* key = reinterpret_cast<const void*>(kernel);
    {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < n_entries; ++i) {
            if (entries[i].fn == key && entries[i].dev == dev) return true;
        }
    }
    if (bytes > 48u * 1024u) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(bytes)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (prefer_max_shared) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        if (n_entries < 512) entries[n_entries++] = Entry{key, dev};
    }
    return true;
}

DevParams make_dev_params(const LegacyProduct& p) {
    DevParams q{};
    q.w = static_cast<const std::uint8_t*>(p.w);
    q.w_ptrs = p.w_ptrs;
    q.w_ptr_byte_offset = p.w_ptr_byte_offset;
    q.w_rows = p.w_rows;
    q.row_bytes = static_cast<std::int64_t>(p.w_cols / leg_block_elems(p.type)) * leg_block_bytes(p.type);
    q.expert_bytes = p.expert_bytes;
    q.kb_total = static_cast<int>(p.w_cols / 32);
    q.xq = static_cast<const std::uint8_t*>(p.xq);
    q.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    q.xq_row_map = p.xq_row_map;
    q.bounds = p.bounds;
    q.ids = p.ids;
    q.tiles = p.tiles;
    q.n_tiles = p.n_tiles;
    q.dst = p.dst;
    q.ld_dst = p.ld_dst;
    return q;
}

bool validate_product_common(const LegacyProduct& p) {
    if (!legacy_tc_type_supported(p.type)) return false;
    if ((p.w == nullptr && p.w_ptrs == nullptr) || p.xq == nullptr || p.bounds == nullptr || p.dst == nullptr)
        return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.ld_dst < p.w_rows) return false;
    if (p.tiles == nullptr && p.max_rows <= 0) return false;
    if (p.tiles != nullptr && p.n_tiles <= 0) return false;
    if (p.w_cols % leg_block_elems(p.type) != 0) return false;
    if (p.w != nullptr && (reinterpret_cast<std::uintptr_t>(p.w) & 1u)) return false;
    if (p.w_ptrs == nullptr && (p.expert_bytes & 1u)) return false;
    if (reinterpret_cast<std::uintptr_t>(p.xq) & 3u) return false;
    return true;
}

template <int TYPE, int BM, int BN, int WM, int WN, int MIN_CTA, int NBUF = 2>
bool launch_t75_cfg(const LegacyProduct& p, const DevParams& q, cudaStream_t st) {
    constexpr std::size_t bytes = T75Smem<TYPE, BM, BN, NBUF>::bytes;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    if (!ensure_smem_attr(pgemm_tc_sm75_k<TYPE, BM, BN, WM, WN, MIN_CTA, NBUF>, bytes, bytes > 16u * 1024u))
        return false;
    const std::int64_t gx = (p.w_rows + BM - 1) / BM;
    dim3 grid;
    if (p.tiles != nullptr) {
        if (gx > 2147483647 || p.n_tiles > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(p.n_tiles), 1u);
    } else {
        const std::int64_t gy = (p.max_rows + BN - 1) / BN;
        if (gx > 2147483647 || gy > 65535 || p.n > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(p.n));
    }
    pgemm_tc_sm75_k<TYPE, BM, BN, WM, WN, MIN_CTA, NBUF><<<grid, NT, bytes, st>>>(q);
    g_sm75_launches.fetch_add(1, std::memory_order_relaxed);
    g_sm75_ctas.fetch_add(static_cast<std::uint64_t>(grid.x) * grid.y * grid.z, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

template <int TYPE>
bool dispatch_t75_type(const LegacyProduct& p, const DevParams& q, int cfg, cudaStream_t st) {
    switch (cfg) {
        case 3: return launch_t75_cfg<TYPE, 64, 16, 16, 16, 2, 2>(p, q, st);
        case 0: return launch_t75_cfg<TYPE, 64, 32, 32, 16, 2, 2>(p, q, st);
        case 2: return launch_t75_cfg<TYPE, 128, 64, 64, 16, 2, 1>(p, q, st);  // single-buf 17.7-25.9 KiB -> 2 CTAs/SM!
        default: return launch_t75_cfg<TYPE, 64, 64, 32, 16, 2, 2>(p, q, st);
    }
}

template <int TYPE, int BN, int NT, int MIN_CTA>
bool launch_v70_cfg(const LegacyProduct& p, const DevParams& q, cudaStream_t st) {
    constexpr std::size_t bytes = V70Smem<TYPE, BN>::bytes;
    if (!ensure_smem_attr(pgemm_tc_sm70_k<TYPE, BN, NT, MIN_CTA>, bytes, true)) return false;
    const std::int64_t gx = (p.w_rows + kV70Bm - 1) / kV70Bm;
    dim3 grid;
    if (p.tiles != nullptr) {
        if (gx > 2147483647 || p.n_tiles > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(p.n_tiles), 1u);
    } else {
        const std::int64_t gy = (p.max_rows + BN - 1) / BN;
        if (gx > 2147483647 || gy > 65535 || p.n > 65535) return false;
        grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(p.n));
    }
    pgemm_tc_sm70_k<TYPE, BN, NT, MIN_CTA><<<grid, NT, bytes, st>>>(q);
    g_sm70_launches.fetch_add(1, std::memory_order_relaxed);
    g_sm70_ctas.fetch_add(static_cast<std::uint64_t>(grid.x) * grid.y * grid.z, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

template <int TYPE>
bool dispatch_v70_type(const LegacyProduct& p, const DevParams& q, int cfg, cudaStream_t st) {
    if (cfg == 0) return launch_v70_cfg<TYPE, 32, 128, 2>(p, q, st);
    return launch_v70_cfg<TYPE, 64, 256, 2>(p, q, st);
}

int pick_t75_cfg(const LegacyProduct& p, int cfg_override) {
    if (cfg_override >= 0 && cfg_override <= 3) return cfg_override;
    const std::int64_t typ = (p.opt_rows > 0) ? p.opt_rows : p.max_rows;
    if (typ <= 16) return 3;               // 64x16
    if (typ <= 32) return 0;               // 64x32
    if (p.w_rows >= 128) return 2;         // 128x64 single-buf 2 CTAs/SM (26-32 TF/s on RTX 2080 Ti!)
    return 1;                              // 64x64 fallback for narrow matrices
}

int pick_v70_cfg(const LegacyProduct& p, int cfg_override) {
    if (cfg_override >= 0 && cfg_override <= 1) return cfg_override;
    const std::int64_t typ = (p.opt_rows > 0) ? p.opt_rows : p.max_rows;
    return (typ <= 32) ? 0 : 1;
}

}  // namespace

bool legacy_tc_device_is_turing_tc(int device) {
    return query_dev_caps(device).turing_tc;
}

bool legacy_tc_device_is_volta(int device) {
    return query_dev_caps(device).cc == 70;
}

bool legacy_tc_type_supported(int type) {
    return leg_block_bytes(type) > 0;
}

bool legacy_tc_can_run(const LegacyProduct& p, int device) {
    if (!validate_product_common(p)) return false;
    const DevCaps c = query_dev_caps(device);
    return c.turing_tc || (c.cc == 70);
}

bool legacy_tc_run_sm75(const LegacyProduct& p, int cfg_override, void* stream) {
    if (!validate_product_common(p)) return false;
    const DevParams q = make_dev_params(p);
    const int cfg = pick_t75_cfg(p, cfg_override);
    const auto st = static_cast<cudaStream_t>(stream);
    switch (p.type) {
        case kTypeIQ2_XXS: return dispatch_t75_type<kTypeIQ2_XXS>(p, q, cfg, st);
        case kTypeIQ2_S:   return dispatch_t75_type<kTypeIQ2_S>(p, q, cfg, st);
        case kTypeQ2_K:    return dispatch_t75_type<kTypeQ2_K>(p, q, cfg, st);
        case kTypeQ3_K:    return dispatch_t75_type<kTypeQ3_K>(p, q, cfg, st);
        case kTypeIQ3_XXS: return dispatch_t75_type<kTypeIQ3_XXS>(p, q, cfg, st);
        case kTypeIQ3_S:   return dispatch_t75_type<kTypeIQ3_S>(p, q, cfg, st);
        case kTypeQ4_K:    return dispatch_t75_type<kTypeQ4_K>(p, q, cfg, st);
        case kTypeQ6_K:    return dispatch_t75_type<kTypeQ6_K>(p, q, cfg, st);
        case kTypeQ8_0:    return dispatch_t75_type<kTypeQ8_0>(p, q, cfg, st);
        default:           return false;
    }
}

bool legacy_tc_run_sm70(const LegacyProduct& p, int cfg_override, void* stream) {
    if (!validate_product_common(p)) return false;
    const DevParams q = make_dev_params(p);
    const int cfg = pick_v70_cfg(p, cfg_override);
    const auto st = static_cast<cudaStream_t>(stream);
    switch (p.type) {
        case kTypeIQ2_XXS: return dispatch_v70_type<kTypeIQ2_XXS>(p, q, cfg, st);
        case kTypeIQ2_S:   return dispatch_v70_type<kTypeIQ2_S>(p, q, cfg, st);
        case kTypeQ2_K:    return dispatch_v70_type<kTypeQ2_K>(p, q, cfg, st);
        case kTypeQ3_K:    return dispatch_v70_type<kTypeQ3_K>(p, q, cfg, st);
        case kTypeIQ3_XXS: return dispatch_v70_type<kTypeIQ3_XXS>(p, q, cfg, st);
        case kTypeIQ3_S:   return dispatch_v70_type<kTypeIQ3_S>(p, q, cfg, st);
        case kTypeQ4_K:    return dispatch_v70_type<kTypeQ4_K>(p, q, cfg, st);
        case kTypeQ6_K:    return dispatch_v70_type<kTypeQ6_K>(p, q, cfg, st);
        case kTypeQ8_0:    return dispatch_v70_type<kTypeQ8_0>(p, q, cfg, st);
        default:           return false;
    }
}

bool legacy_tc_run(const LegacyProduct& p, void* stream) {
    if (!validate_product_common(p)) return false;
    const DevCaps c = query_dev_caps(-1);
    if (c.turing_tc) return legacy_tc_run_sm75(p, -1, stream);
    if (c.cc == 70) return legacy_tc_run_sm70(p, -1, stream);
    return false;
}

LegacyTcStats legacy_tc_stats() {
    LegacyTcStats s;
    s.sm75_launches = g_sm75_launches.load(std::memory_order_relaxed);
    s.sm70_launches = g_sm70_launches.load(std::memory_order_relaxed);
    s.sm75_ctas = g_sm75_ctas.load(std::memory_order_relaxed);
    s.sm70_ctas = g_sm70_ctas.load(std::memory_order_relaxed);
    return s;
}

void legacy_tc_reset_stats() {
    g_sm75_launches.store(0, std::memory_order_relaxed);
    g_sm70_launches.store(0, std::memory_order_relaxed);
    g_sm75_ctas.store(0, std::memory_order_relaxed);
    g_sm70_ctas.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::pgemm
