// Cleanroom split-16 shared-memory IQ codebook & sign-mask staging helpers for Hy4.1-Flash CUDA decode/verify.
//
// Splits 64-bit IQ2 codebooks (IQ2_XXS, IQ2_XS, IQ2_S) into separate 32-bit lo/hi tables (`grid_lo[]` / `grid_hi[]`)
// loaded via 16-byte vectorized transactions (`stage_iq2_split16`), eliminating LDS.64 2-way bank conflicts and global
// __ldg L1D/texture cache thrashing.
//
// Per-arch sign negation strategy (zero spills across all arches):
//   - `< sm_120` (sm_61..sm_90): branchless register SWAR `(g ^ mask) + m01` + `__popc` parity (zero extra LDS reads
//     and 2x smaller shared memory footprint!).
//   - `>= sm_120` (Blackwell sm_120/sm_121): staged SMEM per-byte sign-mask tables avoiding CUDA 13.x SWAR register
//     pressure while still eliminating global `ksigns_iq2xs` __ldg lookups.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define STRATA_HY4_IQ_SMEM_SIGN_TABLES 1
#else
#define STRATA_HY4_IQ_SMEM_SIGN_TABLES 0
#endif

/// Shared-memory word (uint32_t) capacity required to stage codebooks (+ sign masks on sm_120+) for quant type `T`.
template <int T>
struct IqSmemLayout {
    static constexpr bool kHasCodebook = false;
    static constexpr int kGridEntries = 0;
    static constexpr int kWords = 4;
};

// IQ2_XXS (type 16): grid_lo[256] + grid_hi[256] (+ 256 sign-mask words on sm_120+)
template <>
struct IqSmemLayout<kTypeIQ2_XXS> {
    static constexpr bool kHasCodebook = true;
    static constexpr int kGridEntries = 256;
    static constexpr int kHiOff = 256;
    static constexpr int kSignLoOff = 512;
    static constexpr int kSignHiOff = 640;
    static constexpr int kWords = STRATA_HY4_IQ_SMEM_SIGN_TABLES ? 768 : 512;
};

// IQ2_XS (type 17): grid_lo[512] + grid_hi[512] (+ 256 sign-mask words on sm_120+)
template <>
struct IqSmemLayout<kTypeIQ2_XS> {
    static constexpr bool kHasCodebook = true;
    static constexpr int kGridEntries = 512;
    static constexpr int kHiOff = 512;
    static constexpr int kSignLoOff = 1024;
    static constexpr int kSignHiOff = 1152;
    static constexpr int kWords = STRATA_HY4_IQ_SMEM_SIGN_TABLES ? 1280 : 1024;
};

// IQ2_S (type 22): grid_lo[1024] + grid_hi[1024] = 2,048 words (8,192 B). Signs are explicit bytes -> SWAR in regs.
template <>
struct IqSmemLayout<kTypeIQ2_S> {
    static constexpr bool kHasCodebook = true;
    static constexpr int kGridEntries = 1024;
    static constexpr int kHiOff = 1024;
    static constexpr int kWords = 2048;
};

// IQ3_XXS (type 18): grid[256] (+ 256 sign-mask words on sm_120+)
template <>
struct IqSmemLayout<kTypeIQ3_XXS> {
    static constexpr bool kHasCodebook = true;
    static constexpr int kGridEntries = 256;
    static constexpr int kSignLoOff = 256;
    static constexpr int kSignHiOff = 384;
    static constexpr int kWords = STRATA_HY4_IQ_SMEM_SIGN_TABLES ? 512 : 256;
};

// IQ3_S (type 21): grid[512] (+ 512 sign-mask words on sm_120+)
template <>
struct IqSmemLayout<kTypeIQ3_S> {
    static constexpr bool kHasCodebook = true;
    static constexpr int kGridEntries = 512;
    static constexpr int kSignLoOff = 512;
    static constexpr int kSignHiOff = 768;
    static constexpr int kWords = STRATA_HY4_IQ_SMEM_SIGN_TABLES ? 1024 : 512;
};

/// 16-byte vectorized split of `N` 64-bit codebook entries into `s_buf[0..N-1]` (lo) and `s_buf[N..2*N-1]` (hi).
template <int N>
__device__ __forceinline__ void stage_iq2_split16(uint32_t* __restrict__ s_buf,
                                                  const uint64_t* __restrict__ src,
                                                  int tid, int nthreads) {
    if (((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(s_buf) & 7u) == 0u)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint2* dst_lo = reinterpret_cast<uint2*>(s_buf);
        uint2* dst_hi = reinterpret_cast<uint2*>(s_buf + N);
        for (int i = tid; i < N / 2; i += nthreads) {
            const uint4 v = __ldg(src4 + i);
            dst_lo[i] = make_uint2(v.x, v.z);
            dst_hi[i] = make_uint2(v.y, v.w);
        }
    } else {
        const uint2* src2 = reinterpret_cast<const uint2*>(src);
        for (int i = tid; i < N; i += nthreads) {
            const uint2 v = __ldg(src2 + i);
            s_buf[i] = v.x;
            s_buf[N + i] = v.y;
        }
    }
}

/// Populate 128-entry 7-bit-parity sign-mask tables (`ml` at `dst_lo`, `mh` at `dst_hi`).
__device__ __forceinline__ void stage_iq_parity7_masks(uint32_t* __restrict__ dst_lo,
                                                       uint32_t* __restrict__ dst_hi,
                                                       int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = static_cast<uint32_t>(u) |
                           ((static_cast<uint32_t>(__popc(static_cast<uint32_t>(u))) & 1u) << 7);
        uint32_t ml = 0u, mh = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xFFu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xFFu << (8 * i));
        }
        dst_lo[u] = ml;
        dst_hi[u] = mh;
    }
}

/// Populate 256-entry explicit 8-bit sign-mask tables for IQ3_S (`ml` at `dst_lo`, `mh` at `dst_hi`).
__device__ __forceinline__ void stage_iq3s_byte_masks(uint32_t* __restrict__ dst_lo,
                                                      uint32_t* __restrict__ dst_hi,
                                                      int tid, int nthreads) {
    for (int u = tid; u < 256; u += nthreads) {
        const uint32_t s = static_cast<uint32_t>(u);
        uint32_t ml = 0u, mh = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xFFu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xFFu << (8 * i));
        }
        dst_lo[u] = ml;
        dst_hi[u] = mh;
    }
}

/// Copy `N` 32-bit codebook words with 16-byte vectorized loads when aligned.
template <int N>
__device__ __forceinline__ void stage_u32_vec16(uint32_t* __restrict__ dst,
                                                const uint32_t* __restrict__ src,
                                                int tid, int nthreads) {
    if (((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < N / 4; i += nthreads) dst4[i] = __ldg(src4 + i);
    } else {
        for (int i = tid; i < N; i += nthreads) dst[i] = __ldg(src + i);
    }
}

/// Apply precomputed per-byte 0x00/0xFF sign mask to 4 strictly non-zero positive magnitudes in `g`.
__device__ __forceinline__ int iq_apply_mask4(uint32_t g, uint32_t mask) {
    return static_cast<int>((g ^ mask) + (mask & 0x01010101u));
}

/// Apply 4-bit sign nibble directly via branchless SWAR two's complement (zero LUT/SMEM reads).
__device__ __forceinline__ int iq_apply_nibble4(uint32_t g, uint32_t sign_nibble) {
    const uint32_t m01 = ((sign_nibble & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (m01 * 0xFFu)) + m01);
}

/// Expand 7-bit IQ sign field into 8-bit sign byte (bit 7 = odd parity of bits 0..6) in 2 ALU instructions.
__device__ __forceinline__ uint32_t iq_parity7_byte(uint32_t sign7) {
    const uint32_t v = sign7 & 127u;
    return v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
}

/// Cooperative CTA staging of the codebook (and sign masks on sm_120+) for quant type `T`.
template <int T>
__device__ __forceinline__ void stage_iq_codebook(uint32_t* __restrict__ s_buf,
                                                  int tid, int nthreads,
                                                  const uint64_t* iq2xxs_tbl,
                                                  const uint64_t* iq2xs_tbl,
                                                  const uint64_t* iq2s_tbl,
                                                  const uint32_t* iq3xxs_tbl,
                                                  const uint32_t* iq3s_tbl) {
    if constexpr (T == kTypeIQ2_XXS) {
        stage_iq2_split16<256>(s_buf, iq2xxs_tbl, tid, nthreads);
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
        stage_iq_parity7_masks(s_buf + IqSmemLayout<kTypeIQ2_XXS>::kSignLoOff,
                               s_buf + IqSmemLayout<kTypeIQ2_XXS>::kSignHiOff,
                               tid, nthreads);
#endif
        __syncthreads();
    } else if constexpr (T == kTypeIQ2_XS) {
        stage_iq2_split16<512>(s_buf, iq2xs_tbl, tid, nthreads);
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
        stage_iq_parity7_masks(s_buf + IqSmemLayout<kTypeIQ2_XS>::kSignLoOff,
                               s_buf + IqSmemLayout<kTypeIQ2_XS>::kSignHiOff,
                               tid, nthreads);
#endif
        __syncthreads();
    } else if constexpr (T == kTypeIQ2_S) {
        stage_iq2_split16<1024>(s_buf, iq2s_tbl, tid, nthreads);
        __syncthreads();
    } else if constexpr (T == kTypeIQ3_XXS) {
        stage_u32_vec16<256>(s_buf, iq3xxs_tbl, tid, nthreads);
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
        stage_iq_parity7_masks(s_buf + IqSmemLayout<kTypeIQ3_XXS>::kSignLoOff,
                               s_buf + IqSmemLayout<kTypeIQ3_XXS>::kSignHiOff,
                               tid, nthreads);
#endif
        __syncthreads();
    } else if constexpr (T == kTypeIQ3_S) {
        stage_u32_vec16<512>(s_buf, iq3s_tbl, tid, nthreads);
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
        stage_iq3s_byte_masks(s_buf + IqSmemLayout<kTypeIQ3_S>::kSignLoOff,
                              s_buf + IqSmemLayout<kTypeIQ3_S>::kSignHiOff,
                              tid, nthreads);
#endif
        __syncthreads();
    } else {
        (void) s_buf; (void) tid; (void) nthreads;
        (void) iq2xxs_tbl; (void) iq2xs_tbl; (void) iq2s_tbl;
        (void) iq3xxs_tbl; (void) iq3s_tbl;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Bank-conflict-free SMEM codebook lookups returning packed signed int8x4 words ready for __dp4a.
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void iq2xxs_smem_decode8(const uint32_t* __restrict__ s_buf,
                                                    uint32_t gidx, uint32_t sign7,
                                                    int& w_lo, int& w_hi) {
    const uint32_t glo = s_buf[gidx];
    const uint32_t ghi = s_buf[IqSmemLayout<kTypeIQ2_XXS>::kHiOff + gidx];
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
    const uint32_t s7 = sign7 & 127u;
    w_lo = iq_apply_mask4(glo, s_buf[IqSmemLayout<kTypeIQ2_XXS>::kSignLoOff + s7]);
    w_hi = iq_apply_mask4(ghi, s_buf[IqSmemLayout<kTypeIQ2_XXS>::kSignHiOff + s7]);
#else
    const uint32_t s8 = iq_parity7_byte(sign7);
    w_lo = iq_apply_nibble4(glo, s8 & 0x0Fu);
    w_hi = iq_apply_nibble4(ghi, s8 >> 4);
#endif
}

__device__ __forceinline__ void iq2xs_smem_decode8(const uint32_t* __restrict__ s_buf,
                                                   uint32_t gidx9, uint32_t sign7,
                                                   int& w_lo, int& w_hi) {
    const uint32_t glo = s_buf[gidx9];
    const uint32_t ghi = s_buf[IqSmemLayout<kTypeIQ2_XS>::kHiOff + gidx9];
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
    const uint32_t s7 = sign7 & 127u;
    w_lo = iq_apply_mask4(glo, s_buf[IqSmemLayout<kTypeIQ2_XS>::kSignLoOff + s7]);
    w_hi = iq_apply_mask4(ghi, s_buf[IqSmemLayout<kTypeIQ2_XS>::kSignHiOff + s7]);
#else
    const uint32_t s8 = iq_parity7_byte(sign7);
    w_lo = iq_apply_nibble4(glo, s8 & 0x0Fu);
    w_hi = iq_apply_nibble4(ghi, s8 >> 4);
#endif
}

__device__ __forceinline__ void iq2s_smem_decode8(const uint32_t* __restrict__ s_buf,
                                                  uint32_t gidx10, uint32_t sign8,
                                                  int& w_lo, int& w_hi) {
    const uint32_t glo = s_buf[gidx10];
    const uint32_t ghi = s_buf[IqSmemLayout<kTypeIQ2_S>::kHiOff + gidx10];
    w_lo = iq_apply_nibble4(glo, sign8 & 0x0Fu);
    w_hi = iq_apply_nibble4(ghi, (sign8 >> 4) & 0x0Fu);
}

__device__ __forceinline__ void iq3xxs_smem_decode8(const uint32_t* __restrict__ s_buf,
                                                    uint32_t gidx0, uint32_t gidx1, uint32_t sign7,
                                                    int& w_lo, int& w_hi) {
    const uint32_t g0 = s_buf[gidx0];
    const uint32_t g1 = s_buf[gidx1];
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
    const uint32_t s7 = sign7 & 127u;
    w_lo = iq_apply_mask4(g0, s_buf[IqSmemLayout<kTypeIQ3_XXS>::kSignLoOff + s7]);
    w_hi = iq_apply_mask4(g1, s_buf[IqSmemLayout<kTypeIQ3_XXS>::kSignHiOff + s7]);
#else
    const uint32_t s8 = iq_parity7_byte(sign7);
    w_lo = iq_apply_nibble4(g0, s8 & 0x0Fu);
    w_hi = iq_apply_nibble4(g1, s8 >> 4);
#endif
}

__device__ __forceinline__ void iq3s_smem_decode8(const uint32_t* __restrict__ s_buf,
                                                  uint32_t gidx0, uint32_t gidx1, uint32_t sign8,
                                                  int& w_lo, int& w_hi) {
    const uint32_t g0 = s_buf[gidx0];
    const uint32_t g1 = s_buf[gidx1];
#if STRATA_HY4_IQ_SMEM_SIGN_TABLES
    const uint32_t s8 = sign8 & 0xFFu;
    w_lo = iq_apply_mask4(g0, s_buf[IqSmemLayout<kTypeIQ3_S>::kSignLoOff + s8]);
    w_hi = iq_apply_mask4(g1, s_buf[IqSmemLayout<kTypeIQ3_S>::kSignHiOff + s8]);
#else
    w_lo = iq_apply_nibble4(g0, sign8 & 0x0Fu);
    w_hi = iq_apply_nibble4(g1, (sign8 >> 4) & 0x0Fu);
#endif
}

}  // namespace strata::hy4_flash::own
