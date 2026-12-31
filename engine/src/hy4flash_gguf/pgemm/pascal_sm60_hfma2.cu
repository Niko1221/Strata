// Cleanroom Pascal GP100 (sm_60, Tesla P100) Native FP16x2 (__hfma2) Kernel Suite for Hy4.1-Flash.
//
// STRICT HARDWARE INVARIANT:
//   - ZERO integer-dot-4 instructions anywhere in this translation unit (GP100 lacks hardware IDP4A).
//   - Uses GP100's 2:1 native 18.7 TFLOPS FP16x2 (__hfma2) pipeline for:
//       1) MoE & Dense GEMM across IQ2_XXS, IQ2_S, Q2_K, Q3_K, Q8_0 (+ Q4_K, Q6_K) + FP16 cuBLAS helper.
//       2) SMEM-staged FP16x2 Decode MMVQ across all supported formats.
//       3) Head-Grouped G = 8 FP16x2 Split-K MLA Attention with CUDA-Graph per-query `d_n_kv_q`.
//   - Overflow-immune power-of-2 /128 exact s8 -> __half2 conversion (`0x4800 | (s8 ^ 0x80) + (-9.0h)`):
//     maps int8 [-128..+127] bit-exactly to [-1.0, +127/128], bounding 32-element half2 sub-block dots
//     to <= 2,048 << 65,504 with FP32 accumulation every 32 elements.
//
// See strata/hy4flash_gguf/pascal_sm60_hfma2.hpp for the API contract.
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "../own/act_format.hpp"
#include "../own/iq_smem_codebooks.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::sm60 {

namespace {

namespace iqtab_p60 {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_p60

constexpr int kTypeQ8_0    = own::kTypeQ8_0;
constexpr int kTypeQ2_K    = own::kTypeQ2_K;
constexpr int kTypeQ3_K    = own::kTypeQ3_K;
constexpr int kTypeQ4_K    = own::kTypeQ4_K;
constexpr int kTypeQ6_K    = own::kTypeQ6_K;
constexpr int kTypeIQ2_XXS = own::kTypeIQ2_XXS;
constexpr int kTypeIQ2_S   = own::kTypeIQ2_S;

constexpr int kMaxDevices = 32;
constexpr int kMlaThreads = 256;
constexpr int kMlaR = 512;
constexpr int kMlaP = 64;
constexpr int kMlaG = 8;
constexpr int kMlaMaxSplit = 256;

std::atomic<std::uint64_t> g_gemm_launches{0};
std::atomic<std::uint64_t> g_fp16_cublas_launches{0};
std::atomic<std::uint64_t> g_mmvq_launches{0};
std::atomic<std::uint64_t> g_mla_partial_launches{0};
std::atomic<std::uint64_t> g_mla_merge_launches{0};

// ---------------------------------------------------------------------------------------------------------------
// Native FP16x2 (__hfma2) conversion & reduction primitives (ZERO IDP4A instructions!)

// Convert 4 packed signed int8 bytes -> two __half2 in [-128.0, +127.0] (exact in FP16).
__device__ __forceinline__ void p60_s8x4_to_h2(std::uint32_t u, __half2& lo, __half2& hi) {
    const std::uint32_t x = u ^ 0x80808080u;
    const std::uint32_t a = __byte_perm(x, 0x64646464u, 0x5140u);
    const std::uint32_t b = __byte_perm(x, 0x64646464u, 0x7362u);
    const __half2 bias = __halves2half2(__ushort_as_half(0xE480u), __ushort_as_half(0xE480u));  // -1152.0h
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

// Convert 4 packed signed int8 bytes -> two __half2 scaled by 1/128 in [-1.0, +127/128] (bit-exact in FP16!).
// Guarantees 32-element __hfma2 dots never exceed 2,048 << 65,504 even on worst-case +/-128 Q8_0 weights.
__device__ __forceinline__ void p60_s8x4_to_h2_div128(std::uint32_t u, __half2& lo, __half2& hi) {
    const std::uint32_t x = u ^ 0x80808080u;
    const std::uint32_t a = __byte_perm(x, 0x48484848u, 0x5140u);
    const std::uint32_t b = __byte_perm(x, 0x48484848u, 0x7362u);
    const __half2 bias = __halves2half2(__ushort_as_half(0xC880u), __ushort_as_half(0xC880u));  // -9.0h
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

// Convert 4 packed unsigned uint8 bytes [0..255] -> two __half2 in [0.0, 255.0] (exact in FP16).
__device__ __forceinline__ void p60_u8x4_to_h2(std::uint32_t u, __half2& lo, __half2& hi) {
    const std::uint32_t a = __byte_perm(u, 0x64646464u, 0x5140u);
    const std::uint32_t b = __byte_perm(u, 0x64646464u, 0x7362u);
    const __half2 bias = __halves2half2(__ushort_as_half(0xE400u), __ushort_as_half(0xE400u));  // -1024.0h
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

// Convert 4 unsigned 4-bit nibbles (in bytes [0..3], values 0..15) -> two __half2 in [-8.0, +7.0].
__device__ __forceinline__ void p60_u4x4_to_h2(std::uint32_t nibs, __half2& lo, __half2& hi) {
    const std::uint32_t a = __byte_perm(nibs, 0x64646464u, 0x5140u);
    const std::uint32_t b = __byte_perm(nibs, 0x64646464u, 0x7362u);
    const __half2 bias = __halves2half2(__ushort_as_half(0xE408u), __ushort_as_half(0xE408u));  // -1032.0h
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

__device__ __forceinline__ float p60_h2_sum(const __half2& h) {
    const float2 f = __half22float2(h);
    return f.x + f.y;
}

__device__ __forceinline__ float p60_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float p60_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float p60_neg_inf() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ std::uint32_t p60_ld16_g(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(p)));
}

__device__ __forceinline__ std::uint32_t p60_ld32_g(const std::uint8_t* p) {
    return p60_ld16_g(p) | (p60_ld16_g(p + 2) << 16);
}

__device__ __forceinline__ std::uint32_t p60_ld16_s(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

__device__ __forceinline__ std::uint32_t p60_ld32_s(const std::uint8_t* p) {
    return p60_ld16_s(p) | (p60_ld16_s(p + 2) << 16);
}

__device__ __forceinline__ float p60_h2f(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

constexpr __host__ __device__ int p60_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

constexpr __host__ __device__ int p60_block_elems(int type) {
    return (type == kTypeQ8_0) ? 32 : 256;
}

constexpr __host__ __device__ int p60_wsw(int type) {
    return (p60_block_bytes(type) + 3) / 4;
}

constexpr __host__ __device__ int p60_grid_words(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 512;
        case kTypeIQ2_S:   return 2048;
        default:           return 1;
    }
}

constexpr __host__ __device__ bool p60_is_k16(int type) {
    return type == kTypeIQ2_S || type == kTypeQ3_K || type == kTypeQ6_K;
}

template <int TYPE>
__device__ __forceinline__ void p60_stage_sgrid(std::uint32_t* __restrict__ s_grid, int tid, int nt) {
    if constexpr (TYPE == kTypeIQ2_XXS) {
        own::stage_iq2_split16<256>(s_grid, iqtab_p60::iq2xxs_grid, tid, nt);
        __syncthreads();
    } else if constexpr (TYPE == kTypeIQ2_S) {
        own::stage_iq2_split16<1024>(s_grid, iqtab_p60::iq2s_grid, tid, nt);
        __syncthreads();
    } else {
        (void) s_grid;
        (void) tid;
        (void) nt;
    }
}

__device__ __forceinline__ void p60_q3k_scales_s(const std::uint8_t* sc, int ib, int& s0, int& s1) {
    const int is0 = 2 * ib;
    const std::uint32_t lo16 = p60_ld16_s(sc + (is0 & 7));
    const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
    const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
    const std::uint32_t hi16 = p60_ld16_s(sc + 8 + (is0 & 3));
    const int sh = 2 * (is0 >> 2);
    const std::uint32_t hi0 = (hi16 >> sh) & 3u;
    const std::uint32_t hi1 = ((hi16 >> 8) >> sh) & 3u;
    s0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
    s1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
}

// Decode 32 elements of a sub-block from 4-byte-aligned SMEM `wr` into 16 __half2 values (`wh[16]`)
// plus scale factors `(f0, f1, f2)`. Weight magnitudes stay exact integers; activation half2 values are /128.
template <int TYPE>
__device__ __forceinline__ void p60_decode_smem_sb_h2(const std::uint32_t* __restrict__ wr,
                                                      int kb,
                                                      const std::uint32_t* __restrict__ s_grid,
                                                      __half2 (&wh)[16],
                                                      float& f0, float& f1, float& f2) {
    const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
    f1 = 0.0f;
    f2 = 0.0f;
    if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint32_t a0 = p60_ld32_s(blk + 2 + 8 * kb);
        const std::uint32_t a1 = p60_ld32_s(blk + 6 + 8 * kb);
        int q[8];
        own::iq2xxs_smem_decode8(s_grid, a0 & 255u, a1 & 127u, q[0], q[1]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 255u, (a1 >> 7) & 127u, q[2], q[3]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 255u, (a1 >> 14) & 127u, q[4], q[5]);
        own::iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, q[6], q[7]);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(q[k]), wh[2 * k], wh[2 * k + 1]);
        const float d = __fmul_rn(p60_h2f(wr[0]), 0.125f);
        f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(a1 >> 28) + 1));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const std::uint32_t qs4 = p60_ld32_s(blk + 2 + 4 * kb);
        const std::uint32_t sn4 = p60_ld32_s(blk + 34 + 4 * kb);
        const std::uint32_t qhb = blk[66 + kb];
        const std::uint32_t scb = blk[74 + kb];
        int q[8];
        own::iq2s_smem_decode8(s_grid, (qs4 & 255u) | ((qhb << 8) & 0x300u), sn4 & 255u, q[0], q[1]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 8) & 255u) | ((qhb << 6) & 0x300u), (sn4 >> 8) & 255u, q[2], q[3]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 16) & 255u) | ((qhb << 4) & 0x300u), (sn4 >> 16) & 255u, q[4], q[5]);
        own::iq2s_smem_decode8(s_grid, (qs4 >> 24) | ((qhb << 2) & 0x300u), sn4 >> 24, q[6], q[7]);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(q[k]), wh[2 * k], wh[2 * k + 1]);
        const float d = p60_h2f(wr[0]);
        f0 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb & 15u)), 0.25f);
        f1 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb >> 4)), 0.25f);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const std::uint32_t sb16 = p60_ld16_s(blk + 2 * kb);
        const std::uint32_t sc0 = sb16 & 15u;
        const std::uint32_t m0 = (sb16 >> 4) & 15u;
        const std::uint32_t sc1 = (sb16 >> 8) & 15u;
        const std::uint32_t m1 = sb16 >> 12;
        const int n128 = kb >> 2;
        const int sh = 2 * (kb & 3);
        const std::uint32_t* qp = wr + 4 + 8 * n128;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t folded = ((qp[k] >> sh) & 0x03030303u) * sc0;
            p60_u8x4_to_h2(folded, wh[2 * k], wh[2 * k + 1]);
        }
#pragma unroll
        for (int k = 4; k < 8; ++k) {
            const std::uint32_t folded = ((qp[k] >> sh) & 0x03030303u) * sc1;
            p60_u8x4_to_h2(folded, wh[2 * k], wh[2 * k + 1]);
        }
        const std::uint32_t dm = wr[20];
        f0 = p60_h2f(dm);
        const float dmin = p60_h2f(dm >> 16);
        f1 = __fmul_rn(dmin, static_cast<float>(m0));
        f2 = __fmul_rn(dmin, static_cast<float>(m1));
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n128 = kb >> 2;
        const int sh = 2 * (kb & 3);
        const std::uint32_t* hmp = wr;
        const std::uint32_t* qp = wr + 8 + 8 * n128;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (qp[k] >> sh) & 0x03030303u;
            const std::uint32_t neg = ((~hmp[k]) >> kb) & 0x01010101u;
            p60_s8x4_to_h2(ql | (neg * 0xFCu), wh[2 * k], wh[2 * k + 1]);
        }
        int sc0, sc1;
        p60_q3k_scales_s(blk + 96, kb, sc0, sc1);
        const float d = p60_h2f(p60_ld16_s(blk + 108));
        f0 = __fmul_rn(d, static_cast<float>(sc0));
        f1 = __fmul_rn(d, static_cast<float>(sc1));
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t dm = wr[0];
        const std::uint32_t* qp = wr + 4 + 8 * (kb >> 1);
        const int sh = 4 * (kb & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_u8x4_to_h2((qp[k] >> sh) & 0x0F0F0F0Fu, wh[2 * k], wh[2 * k + 1]);
        const std::uint8_t* sc_b = blk + 4;
        int sc, m;
        if (kb < 4) { sc = sc_b[kb] & 63; m = sc_b[kb + 4] & 63; }
        else { sc = (sc_b[kb + 4] & 15) | ((sc_b[kb - 4] >> 6) << 4); m = (sc_b[kb + 4] >> 4) | ((sc_b[kb] >> 6) << 4); }
        f0 = __fmul_rn(p60_h2f(dm), static_cast<float>(sc));
        f1 = __fmul_rn(p60_h2f(dm >> 16), static_cast<float>(m));
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2;
        const int p = kb & 3;
        const std::uint32_t* qlp = wr + 16 * n + 8 * (p & 1);
        const std::uint32_t* qhp = wr + 32 + 8 * n;
        const int sl = 4 * (p >> 1);
        const int sh = 2 * p;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t v = ((qlp[k] >> sl) & 0x0F0F0F0Fu) | (((qhp[k] >> sh) & 0x03030303u) << 4);
            const std::uint32_t q = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            p60_s8x4_to_h2(q, wh[2 * k], wh[2 * k + 1]);
        }
        const float d = p60_h2f(p60_ld16_s(blk + 208));
        f0 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk[192 + 2 * kb])));
        f1 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk[192 + 2 * kb + 1])));
    }
}

template <int TYPE, int BM, int NT>
__device__ __forceinline__ void p60_load_w_raw(const std::uint8_t* __restrict__ wbase,
                                               std::int64_t j0, std::int64_t w_rows,
                                               std::int64_t row_bytes, int sb,
                                               std::uint32_t* __restrict__ s_w_raw, int tid) {
    constexpr int SB = p60_block_bytes(TYPE);
    constexpr int WSW = p60_wsw(TYPE);
    const std::int64_t sb_off = static_cast<std::int64_t>(sb) * SB;
    for (int u = tid; u < BM * WSW; u += NT) {
        const int row = u / WSW;
        const int w = u - row * WSW;
        std::uint32_t val = 0u;
        const std::int64_t jr = j0 + row;
        if (jr < w_rows) {
            const std::uint8_t* ptr = wbase + jr * row_bytes + sb_off + 4 * w;
            val = (4 * w + 4 <= SB) ? p60_ld32_g(ptr) : p60_ld16_g(ptr);
        }
        s_w_raw[u] = val;
    }
}

// ===============================================================================================================
// PART 1: GP100 sm_60 FP16x2 (__hfma2) MoE & Dense GEMM (Small 32x8, Med 64x32, Large 64x64)
// ===============================================================================================================

struct DevParams60 {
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
    const Sm60TileDesc* tiles;
    int n_tiles;
    std::int64_t max_rows;
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ bool p60_resolve_tile(const DevParams60& p, int bn,
                                                 int& z, int& row0, int& tok0, int& cnt,
                                                 const std::uint8_t*& wbase) {
    if (p.tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= p.n_tiles) return false;
        const Sm60TileDesc td = p.tiles[ti];
        z = td.z;
        tok0 = td.tok0;
    } else {
        z = static_cast<int>(blockIdx.z);
        tok0 = static_cast<int>(blockIdx.y) * bn;
    }
    row0 = (p.bounds != nullptr) ? p.bounds[z] : 0;
    const int rows = (p.bounds != nullptr) ? (p.bounds[z + 1] - row0) : static_cast<int>(p.max_rows);
    if (tok0 >= rows) return false;
    cnt = min(bn, rows - tok0);
    if (p.w_ptrs != nullptr) {
        const void* ptr = p.w_ptrs[z];
        if (ptr == nullptr) return false;
        wbase = static_cast<const std::uint8_t*>(ptr) + p.w_ptr_byte_offset;
    } else {
        wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    }
    return true;
}

__device__ __forceinline__ const std::uint8_t* p60_act_ptr(const DevParams60& p, int row0, int tok, int kb) {
    const int r = row0 + tok;
    const int src = (p.xq_row_map != nullptr) ? p.xq_row_map[r] : r;
    return p.xq + static_cast<std::int64_t>(src) * p.act_row_bytes + static_cast<std::int64_t>(kb) * 40;
}

// Convert one Rule-E ActBlock to 16 __half2 (/128) + optional half-block integer sums via __hadd2 (ZERO IDP4A!).
__device__ __forceinline__ void p60_load_act_h2(const std::uint8_t* ab, __half2 (&xh)[16],
                                                float& d_x128, float& s_val,
                                                float& qsum0, float& qsum1) {
    d_x128 = __fmul_rn(*reinterpret_cast<const float*>(ab), 128.0f);
    s_val = *reinterpret_cast<const float*>(ab + 4);
    const std::uint32_t* qp = reinterpret_cast<const std::uint32_t*>(ab + 8);
    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p60_s8x4_to_h2_div128(qp[k], xh[2 * k], xh[2 * k + 1]);
        sum0 = __hadd2(sum0, __hadd2(xh[2 * k], xh[2 * k + 1]));
    }
#pragma unroll
    for (int k = 4; k < 8; ++k) {
        p60_s8x4_to_h2_div128(qp[k], xh[2 * k], xh[2 * k + 1]);
        sum1 = __hadd2(sum1, __hadd2(xh[2 * k], xh[2 * k + 1]));
    }
    qsum0 = p60_h2_sum(sum0);  // exact sum(q_0..15) / 128 -> scales with d_x128 (= 128*da)!
    qsum1 = p60_h2_sum(sum1);  // exact sum(q_16..31) / 128
}

// ---- Small-T (32x8, NT=128) Warp-Broadcast HFMA2 GEMM (for 256-elem quants)
template <int TYPE>
struct Smem60Small {
    static constexpr int WSW = p60_wsw(TYPE);
    static constexpr int GW  = p60_grid_words(TYPE);
    std::uint32_t s_grid[GW];
    union {
        struct {
            std::uint32_t w_raw[32 * WSW];
            __half2 x_h2[8][8][16];    // [kb][tok][16] = 4,096 B
            float x_d128[8][8];        // 256 B
            float x_s0[8][8];          // 256 B
            float x_s1[8][8];          // 256 B
        } stg;
        float red[4][32][8];           // 4,096 B
    } u;
};

template <int TYPE>
__global__ void __launch_bounds__(128)
k_sm60_hfma2_small(const DevParams60 p) {
    constexpr int BM = 32;
    constexpr int BN = 8;
    constexpr int NT = 128;
    constexpr int WSW = p60_wsw(TYPE);
    __shared__ __align__(16) Smem60Small<TYPE> sm;
    static_assert(sizeof(Smem60Small<TYPE>) <= 48 * 1024, "Smem60Small exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p60_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    p60_stage_sgrid<TYPE>(sm.s_grid, tid, NT);

    float acc[BN];
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    const __half2 z2 = __float2half2_rn(0.0f);
    const int nsb = p.kb_total >> 3;
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb > 0) __syncthreads();
        p60_load_w_raw<TYPE, BM, NT>(wbase, j0, p.w_rows, p.row_bytes, sb, sm.u.stg.w_raw, tid);

        if (tid < cnt * 8) {
            const int t_idx = tid >> 3;
            const int kb_idx = tid & 7;
            const std::uint8_t* ab = p60_act_ptr(p, row0, tok0 + t_idx, sb * 8 + kb_idx);
            __half2 xh[16];
            float d128, sv, qs0, qs1;
            p60_load_act_h2(ab, xh, d128, sv, qs0, qs1);
#pragma unroll
            for (int k = 0; k < 16; ++k) sm.u.stg.x_h2[kb_idx][t_idx][k] = xh[k];
            sm.u.stg.x_d128[kb_idx][t_idx] = d128;
            if constexpr (TYPE == kTypeQ4_K) sm.u.stg.x_s0[kb_idx][t_idx] = sv;
            else if constexpr (TYPE == kTypeQ2_K) {
                sm.u.stg.x_s0[kb_idx][t_idx] = qs0;
                sm.u.stg.x_s1[kb_idx][t_idx] = qs1;
            }
        }
        __syncthreads();

        if (j0 + lane < p.w_rows) {
            const std::uint32_t* wr = sm.u.stg.w_raw + lane * WSW;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kb = 2 * wid + u;
                __half2 wh[16];
                float f0, f1, f2;
                p60_decode_smem_sb_h2<TYPE>(wr, kb, sm.s_grid, wh, f0, f1, f2);
                for (int t = 0; t < cnt; ++t) {
                    const float d128 = sm.u.stg.x_d128[kb][t];
                    if constexpr (p60_is_k16(TYPE)) {
                        __half2 h0 = z2, h1 = z2;
#pragma unroll
                        for (int k = 0; k < 8; ++k) h0 = __hfma2(wh[k], sm.u.stg.x_h2[kb][t][k], h0);
#pragma unroll
                        for (int k = 8; k < 16; ++k) h1 = __hfma2(wh[k], sm.u.stg.x_h2[kb][t][k], h1);
                        acc[t] = fmaf(p60_h2_sum(h0), f0 * d128, acc[t]);
                        acc[t] = fmaf(p60_h2_sum(h1), f1 * d128, acc[t]);
                    } else {
                        __half2 h0 = z2, h1 = z2;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            h0 = __hfma2(wh[2 * k], sm.u.stg.x_h2[kb][t][2 * k], h0);
                            h1 = __hfma2(wh[2 * k + 1], sm.u.stg.x_h2[kb][t][2 * k + 1], h1);
                        }
                        acc[t] = fmaf(p60_h2_sum(__hadd2(h0, h1)), f0 * d128, acc[t]);
                        if constexpr (TYPE == kTypeQ4_K) {
                            acc[t] = fmaf(-f1, sm.u.stg.x_s0[kb][t], acc[t]);
                        } else if constexpr (TYPE == kTypeQ2_K) {
                            acc[t] = fmaf(-(f1 * sm.u.stg.x_s0[kb][t] + f2 * sm.u.stg.x_s1[kb][t]), d128, acc[t]);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < BN; ++t) sm.u.red[wid][lane][t] = acc[t];
    __syncthreads();

    if (wid == 0 && j0 + lane < p.w_rows) {
        for (int t = 0; t < cnt; ++t) {
            const float sum = (sm.u.red[0][lane][t] + sm.u.red[1][lane][t]) +
                              (sm.u.red[2][lane][t] + sm.u.red[3][lane][t]);
            const int r = row0 + tok0 + t;
            const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r]) : static_cast<std::int64_t>(r);
            p.dst[o * p.ld_dst + (j0 + lane)] = sum;
        }
    }
}

// ---- Tiled 64x32 (4x2) & 64x64 (4x4) HFMA2 GEMM (1 sub-block = 32 elems per stage -> <= 31 KiB SMEM!)
template <int TYPE, int BN>
struct Smem60Tiled {
    static constexpr int WSW = p60_wsw(TYPE);
    static constexpr int GW  = p60_grid_words(TYPE);
    static constexpr int W_STRIDE = 66;
    static constexpr int X_STRIDE = BN + 2;
    std::uint32_t s_grid[GW];
    std::uint32_t w_raw[64 * WSW];
    __half2 w_h2[16][W_STRIDE];     // 4,224 B (16 half2 = 32 elems x 64 rows)
    __half2 x_h2[16][X_STRIDE];     // 2,176 B (BN=32) or 4,224 B (BN=64)
    float w_f0[64], w_f1[64], w_f2[64];
    float x_d128[BN], x_s0[BN], x_s1[BN];
};

template <int TYPE, int BN>
__global__ void __launch_bounds__(256)
k_sm60_hfma2_tiled(const DevParams60 p) {
    constexpr int BM = 64;
    constexpr int NT = 256;
    constexpr int RM = 4;
    constexpr int RN = BN / 16;
    constexpr int WSW = p60_wsw(TYPE);
    __shared__ __align__(16) Smem60Tiled<TYPE, BN> sm;
    static_assert(sizeof(Smem60Tiled<TYPE, BN>) <= 48 * 1024, "Smem60Tiled exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p60_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;

    p60_stage_sgrid<TYPE>(sm.s_grid, tid, NT);

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;

    const __half2 z2 = __float2half2_rn(0.0f);
    const int nsb = p.kb_total >> 3;
    for (int sb = 0; sb < nsb; ++sb) {
        p60_load_w_raw<TYPE, BM, NT>(wbase, j0, p.w_rows, p.row_bytes, sb, sm.w_raw, tid);
        __syncthreads();

        for (int kb = 0; kb < 8; ++kb) {
            if (kb > 0) __syncthreads();
            if (tid < 64) {
                __half2 wh[16];
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                if (j0 + tid < p.w_rows) {
                    p60_decode_smem_sb_h2<TYPE>(sm.w_raw + tid * WSW, kb, sm.s_grid, wh, f0, f1, f2);
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) wh[k] = z2;
                }
#pragma unroll
                for (int k = 0; k < 16; ++k) sm.w_h2[k][tid] = wh[k];
                sm.w_f0[tid] = f0;
                if constexpr (p60_is_k16(TYPE) || TYPE == kTypeQ4_K || TYPE == kTypeQ2_K) sm.w_f1[tid] = f1;
                if constexpr (TYPE == kTypeQ2_K) sm.w_f2[tid] = f2;
            } else if (tid >= 128 && tid < 128 + BN) {
                const int tok = tid - 128;
                if (tok < cnt) {
                    const std::uint8_t* ab = p60_act_ptr(p, row0, tok0 + tok, sb * 8 + kb);
                    __half2 xh[16];
                    float d128, sv, qs0, qs1;
                    p60_load_act_h2(ab, xh, d128, sv, qs0, qs1);
#pragma unroll
                    for (int k = 0; k < 16; ++k) sm.x_h2[k][tok] = xh[k];
                    sm.x_d128[tok] = d128;
                    if constexpr (TYPE == kTypeQ4_K) sm.x_s0[tok] = sv;
                    else if constexpr (TYPE == kTypeQ2_K) {
                        sm.x_s0[tok] = qs0;
                        sm.x_s1[tok] = qs1;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) sm.x_h2[k][tok] = z2;
                    sm.x_d128[tok] = 0.0f;
                    if constexpr (TYPE == kTypeQ4_K || TYPE == kTypeQ2_K) sm.x_s0[tok] = 0.0f;
                    if constexpr (TYPE == kTypeQ2_K) sm.x_s1[tok] = 0.0f;
                }
            }
            __syncthreads();

            float xd[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) xd[j] = sm.x_d128[tx + j * 16];

            if constexpr (p60_is_k16(TYPE)) {
                __half2 h0[RM][RN], h1[RM][RN];
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RN; ++j) { h0[i][j] = z2; h1[i][j] = z2; }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    __half2 wv[RM], xv[RN];
#pragma unroll
                    for (int i = 0; i < RM; ++i) wv[i] = sm.w_h2[k][ty + i * 16];
#pragma unroll
                    for (int j = 0; j < RN; ++j) xv[j] = sm.x_h2[k][tx + j * 16];
#pragma unroll
                    for (int i = 0; i < RM; ++i)
#pragma unroll
                        for (int j = 0; j < RN; ++j) h0[i][j] = __hfma2(wv[i], xv[j], h0[i][j]);
                }
#pragma unroll
                for (int k = 8; k < 16; ++k) {
                    __half2 wv[RM], xv[RN];
#pragma unroll
                    for (int i = 0; i < RM; ++i) wv[i] = sm.w_h2[k][ty + i * 16];
#pragma unroll
                    for (int j = 0; j < RN; ++j) xv[j] = sm.x_h2[k][tx + j * 16];
#pragma unroll
                    for (int i = 0; i < RM; ++i)
#pragma unroll
                        for (int j = 0; j < RN; ++j) h1[i][j] = __hfma2(wv[i], xv[j], h1[i][j]);
                }
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float wf0 = sm.w_f0[ty + i * 16];
                    const float wf1 = sm.w_f1[ty + i * 16];
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        acc[i][j] = fmaf(p60_h2_sum(h0[i][j]), wf0 * xd[j], acc[i][j]);
                        acc[i][j] = fmaf(p60_h2_sum(h1[i][j]), wf1 * xd[j], acc[i][j]);
                    }
                }
            } else {
                __half2 h[RM][RN];
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RN; ++j) h[i][j] = z2;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    __half2 wv[RM], xv[RN];
#pragma unroll
                    for (int i = 0; i < RM; ++i) wv[i] = sm.w_h2[k][ty + i * 16];
#pragma unroll
                    for (int j = 0; j < RN; ++j) xv[j] = sm.x_h2[k][tx + j * 16];
#pragma unroll
                    for (int i = 0; i < RM; ++i)
#pragma unroll
                        for (int j = 0; j < RN; ++j) h[i][j] = __hfma2(wv[i], xv[j], h[i][j]);
                }
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float wf0 = sm.w_f0[ty + i * 16];
                    const float wf1 = (TYPE == kTypeQ4_K || TYPE == kTypeQ2_K) ? sm.w_f1[ty + i * 16] : 0.0f;
                    const float wf2 = (TYPE == kTypeQ2_K) ? sm.w_f2[ty + i * 16] : 0.0f;
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        acc[i][j] = fmaf(p60_h2_sum(h[i][j]), wf0 * xd[j], acc[i][j]);
                        if constexpr (TYPE == kTypeQ4_K) {
                            acc[i][j] = fmaf(-wf1, sm.x_s0[tx + j * 16], acc[i][j]);
                        } else if constexpr (TYPE == kTypeQ2_K) {
                            acc[i][j] = fmaf(-(wf1 * sm.x_s0[tx + j * 16] + wf2 * sm.x_s1[tx + j * 16]),
                                             xd[j], acc[i][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const std::int64_t jrow = j0 + ty + i * 16;
        if (jrow < p.w_rows) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int tok = tx + j * 16;
                if (tok < cnt) {
                    const int r = row0 + tok0 + tok;
                    const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r])
                                                              : static_cast<std::int64_t>(r);
                    p.dst[o * p.ld_dst + jrow] = acc[i][j];
                }
            }
        }
    }
}

// ---- Q8_0 Dedicated Direct-Transposed HFMA2 GEMM (Small 32x8 + Med 64x32 + Large 64x64)
struct Smem60Q80Small {
    union {
        struct {
            __half2 x_h2[4][8][16];  // 2,048 B
            float x_d128[4][8];      // 128 B
        } stg;
        float red[4][32][8];         // 4,096 B
    } u;
};

__global__ void __launch_bounds__(128)
k_sm60_hfma2_q80_small(const DevParams60 p) {
    constexpr int BM = 32;
    constexpr int BN = 8;
    __shared__ __align__(16) Smem60Q80Small sm;
    static_assert(sizeof(Smem60Q80Small) <= 48 * 1024, "Smem60Q80Small exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p60_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool row_ok = (j0 + lane) < p.w_rows;
    const std::uint8_t* wrow = row_ok ? (wbase + (j0 + lane) * p.row_bytes) : nullptr;

    float acc[BN];
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    const __half2 z2 = __float2half2_rn(0.0f);
    for (int kb0 = 0; kb0 < p.kb_total; kb0 += 4) {
        if (kb0 > 0) __syncthreads();
        if (tid < cnt * 4) {
            const int t_idx = tid >> 2;
            const int sub = tid & 3;
            if (kb0 + sub < p.kb_total) {
                const std::uint8_t* ab = p60_act_ptr(p, row0, tok0 + t_idx, kb0 + sub);
                sm.u.stg.x_d128[sub][t_idx] = __fmul_rn(*reinterpret_cast<const float*>(ab), 128.0f);
                const std::uint32_t* qp = reinterpret_cast<const std::uint32_t*>(ab + 8);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    __half2 lo, hi;
                    p60_s8x4_to_h2_div128(qp[k], lo, hi);
                    sm.u.stg.x_h2[sub][t_idx][2 * k] = lo;
                    sm.u.stg.x_h2[sub][t_idx][2 * k + 1] = hi;
                }
            }
        }
        __syncthreads();

        const int kb = kb0 + wid;
        if (row_ok && kb < p.kb_total) {
            const std::uint8_t* blk = wrow + static_cast<std::size_t>(kb) * 34u;
            const float dw = p60_h2f(p60_ld16_g(blk));
            __half2 wh[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(p60_ld32_g(blk + 2 + 4 * k), wh[2 * k], wh[2 * k + 1]);
            for (int t = 0; t < cnt; ++t) {
                __half2 h0 = z2, h1 = z2;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    h0 = __hfma2(wh[2 * k], sm.u.stg.x_h2[wid][t][2 * k], h0);
                    h1 = __hfma2(wh[2 * k + 1], sm.u.stg.x_h2[wid][t][2 * k + 1], h1);
                }
                acc[t] = fmaf(p60_h2_sum(__hadd2(h0, h1)), dw * sm.u.stg.x_d128[wid][t], acc[t]);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < BN; ++t) sm.u.red[wid][lane][t] = acc[t];
    __syncthreads();

    if (wid == 0 && row_ok) {
        for (int t = 0; t < cnt; ++t) {
            const float sum = (sm.u.red[0][lane][t] + sm.u.red[1][lane][t]) +
                              (sm.u.red[2][lane][t] + sm.u.red[3][lane][t]);
            const int r = row0 + tok0 + t;
            const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r]) : static_cast<std::int64_t>(r);
            p.dst[o * p.ld_dst + (j0 + lane)] = sum;
        }
    }
}

template <int BN>
struct Smem60Q80Tiled {
    static constexpr int W_STRIDE = 66;
    static constexpr int X_STRIDE = BN + 2;
    __half2 w_h2[2][16][W_STRIDE];  // 8,448 B
    __half2 x_h2[2][16][X_STRIDE];  // 4,352 B or 8,448 B
    float w_d[2][64];
    float x_d128[2][BN];
};

template <int BN>
__global__ void __launch_bounds__(256)
k_sm60_hfma2_q80_tiled(const DevParams60 p) {
    constexpr int BM = 64;
    constexpr int RM = 4;
    constexpr int RN = BN / 16;
    __shared__ __align__(16) Smem60Q80Tiled<BN> sm;
    static_assert(sizeof(Smem60Q80Tiled<BN>) <= 48 * 1024, "Smem60Q80Tiled exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p60_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;

    const __half2 z2 = __float2half2_rn(0.0f);
    for (int kb0 = 0; kb0 < p.kb_total; kb0 += 2) {
        if (kb0 > 0) __syncthreads();
        if (tid < 128) {
            const int sub = tid >> 6;
            const int row = tid & 63;
            const int kb = kb0 + sub;
            if (j0 + row < p.w_rows && kb < p.kb_total) {
                const std::uint8_t* blk = wbase + (j0 + row) * p.row_bytes + static_cast<std::size_t>(kb) * 34u;
                sm.w_d[sub][row] = p60_h2f(p60_ld16_g(blk));
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    __half2 lo, hi;
                    p60_s8x4_to_h2(p60_ld32_g(blk + 2 + 4 * k), lo, hi);
                    sm.w_h2[sub][2 * k][row] = lo;
                    sm.w_h2[sub][2 * k + 1][row] = hi;
                }
            } else {
                sm.w_d[sub][row] = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) sm.w_h2[sub][k][row] = z2;
            }
        } else {
            const int u = tid - 128;
            const int sub = u / BN;
            const int tok = u - sub * BN;
            const int kb = kb0 + sub;
            if (sub < 2) {
                if (tok < cnt && kb < p.kb_total) {
                    const std::uint8_t* ab = p60_act_ptr(p, row0, tok0 + tok, kb);
                    sm.x_d128[sub][tok] = __fmul_rn(*reinterpret_cast<const float*>(ab), 128.0f);
                    const std::uint32_t* qp = reinterpret_cast<const std::uint32_t*>(ab + 8);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        __half2 lo, hi;
                        p60_s8x4_to_h2_div128(qp[k], lo, hi);
                        sm.x_h2[sub][2 * k][tok] = lo;
                        sm.x_h2[sub][2 * k + 1][tok] = hi;
                    }
                } else {
                    sm.x_d128[sub][tok] = 0.0f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) sm.x_h2[sub][k][tok] = z2;
                }
            }
        }
        __syncthreads();

        const int nsub = min(2, p.kb_total - kb0);
        for (int sub = 0; sub < nsub; ++sub) {
            __half2 h[RM][RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) h[i][j] = z2;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                __half2 wv[RM], xv[RN];
#pragma unroll
                for (int i = 0; i < RM; ++i) wv[i] = sm.w_h2[sub][k][ty + i * 16];
#pragma unroll
                for (int j = 0; j < RN; ++j) xv[j] = sm.x_h2[sub][k][tx + j * 16];
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RN; ++j) h[i][j] = __hfma2(wv[i], xv[j], h[i][j]);
            }
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float dw = sm.w_d[sub][ty + i * 16];
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(p60_h2_sum(h[i][j]), dw * sm.x_d128[sub][tx + j * 16], acc[i][j]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const std::int64_t jrow = j0 + ty + i * 16;
        if (jrow < p.w_rows) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int tok = tx + j * 16;
                if (tok < cnt) {
                    const int r = row0 + tok0 + tok;
                    const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r])
                                                              : static_cast<std::int64_t>(r);
                    p.dst[o * p.ld_dst + jrow] = acc[i][j];
                }
            }
        }
    }
}

// Decode 32 elements directly from global memory `blk` into 16 __half2 values (0 B stack frame, 0 B spills!).
template <int TYPE>
__device__ __forceinline__ void p60_decode_gmem_sb_h2(const std::uint8_t* __restrict__ blk,
                                                      int ib,
                                                      const std::uint32_t* __restrict__ s_grid,
                                                      __half2 (&wh)[16],
                                                      float& f0, float& f1, float& f2) {
    f0 = 0.0f;
    f1 = 0.0f;
    f2 = 0.0f;
    if constexpr (TYPE == kTypeIQ2_XXS) {
        const float d = __fmul_rn(p60_h2f(p60_ld16_g(blk)), 0.125f);
        const std::uint32_t a0 = p60_ld32_g(blk + 2 + 8 * ib);
        const std::uint32_t a1 = p60_ld32_g(blk + 6 + 8 * ib);
        f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(a1 >> 28) + 1));
        int wq[8];
        own::iq2xxs_smem_decode8(s_grid, a0 & 255u, a1 & 127u, wq[0], wq[1]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 255u, (a1 >> 7) & 127u, wq[2], wq[3]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 255u, (a1 >> 14) & 127u, wq[4], wq[5]);
        own::iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, wq[6], wq[7]);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(wq[k]), wh[2 * k], wh[2 * k + 1]);
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const float d = p60_h2f(p60_ld16_g(blk));
        const std::uint32_t qs4 = p60_ld32_g(blk + 2 + 4 * ib);
        const std::uint32_t sn4 = p60_ld32_g(blk + 34 + 4 * ib);
        const std::uint32_t qhb = __ldg(blk + 66 + ib);
        const std::uint32_t scb = __ldg(blk + 74 + ib);
        f0 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb & 15u)), 0.25f);
        f1 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb >> 4)), 0.25f);
        int wq[8];
        own::iq2s_smem_decode8(s_grid, (qs4 & 255u) | ((qhb << 8) & 0x300u), sn4 & 255u, wq[0], wq[1]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 8) & 255u) | ((qhb << 6) & 0x300u), (sn4 >> 8) & 255u, wq[2], wq[3]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 16) & 255u) | ((qhb << 4) & 0x300u), (sn4 >> 16) & 255u, wq[4], wq[5]);
        own::iq2s_smem_decode8(s_grid, (qs4 >> 24) | ((qhb << 2) & 0x300u), sn4 >> 24, wq[6], wq[7]);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(wq[k]), wh[2 * k], wh[2 * k + 1]);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const std::uint32_t sb16 = p60_ld16_g(blk + 2 * ib);
        const std::uint32_t sc0 = sb16 & 15u, m0 = (sb16 >> 4) & 15u;
        const std::uint32_t sc1 = (sb16 >> 8) & 15u, m1 = sb16 >> 12;
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        const std::uint8_t* qp = blk + 16 + 32 * n128;
#pragma unroll
        for (int k = 0; k < 4; ++k) p60_u8x4_to_h2(((p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u) * sc0, wh[2 * k], wh[2 * k + 1]);
#pragma unroll
        for (int k = 4; k < 8; ++k) p60_u8x4_to_h2(((p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u) * sc1, wh[2 * k], wh[2 * k + 1]);
        const std::uint32_t dm = p60_ld32_g(blk + 80);
        f0 = p60_h2f(dm);
        const float dmin = p60_h2f(dm >> 16);
        f1 = __fmul_rn(dmin, static_cast<float>(m0));
        f2 = __fmul_rn(dmin, static_cast<float>(m1));
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n128 = ib >> 2, sh = 2 * (ib & 3);
        const std::uint8_t* qp = blk + 32 + 32 * n128;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u;
            const std::uint32_t neg = ((~p60_ld32_g(blk + 4 * k)) >> ib) & 0x01010101u;
            p60_s8x4_to_h2(ql | (neg * 0xFCu), wh[2 * k], wh[2 * k + 1]);
        }
        const int is0 = 2 * ib;
        const std::uint32_t lo16 = p60_ld16_g(blk + 96 + (is0 & 7));
        const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
        const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
        const std::uint32_t hi16 = p60_ld16_g(blk + 104 + (is0 & 3));
        const int hish = 2 * (is0 >> 2);
        const int sc0 = static_cast<int>(lo0 | (((hi16 >> hish) & 3u) << 4)) - 32;
        const int sc1 = static_cast<int>(lo1 | ((((hi16 >> 8) >> hish) & 3u) << 4)) - 32;
        const float d = p60_h2f(p60_ld16_g(blk + 108));
        f0 = __fmul_rn(d, static_cast<float>(sc0));
        f1 = __fmul_rn(d, static_cast<float>(sc1));
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t dm = p60_ld32_g(blk);
        const int sh = 4 * (ib & 1);
        const std::uint8_t* qp = blk + 16 + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) p60_u8x4_to_h2((p60_ld32_g(qp + 4 * k) >> sh) & 0x0F0F0F0Fu, wh[2 * k], wh[2 * k + 1]);
        int sc, m;
        if (ib < 4) {
            sc = __ldg(blk + 4 + ib) & 63;
            m = __ldg(blk + 8 + ib) & 63;
        } else {
            sc = (__ldg(blk + 4 + ib + 4) & 15) | ((__ldg(blk + 4 + ib - 4) >> 6) << 4);
            m = (__ldg(blk + 4 + ib + 4) >> 4) | ((__ldg(blk + 4 + ib) >> 6) << 4);
        }
        f0 = __fmul_rn(p60_h2f(dm), static_cast<float>(sc));
        f1 = __fmul_rn(p60_h2f(dm >> 16), static_cast<float>(m));
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = ib >> 2, p = ib & 3;
        const int sl = 4 * (p >> 1), sh = 2 * p;
        const std::uint8_t* qlp = blk + 64 * n + 32 * (p & 1);
        const std::uint8_t* qhp = blk + 128 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t v = ((p60_ld32_g(qlp + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                                    (((p60_ld32_g(qhp + 4 * k) >> sh) & 0x03030303u) << 4);
            const std::uint32_t q = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            p60_s8x4_to_h2(q, wh[2 * k], wh[2 * k + 1]);
        }
        const float d = p60_h2f(p60_ld16_g(blk + 208));
        f0 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(__ldg(blk + 192 + 2 * ib))));
        f1 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(__ldg(blk + 192 + 2 * ib + 1))));
    }
}

// ---- FP16 Weight Dequantizer (for GP100 fat_rows cublasGemmEx CUDA_R_16F path)
template <int TYPE>
__global__ void __launch_bounds__(256)
k_sm60_dequant_f16(const std::uint8_t* __restrict__ w, __half* __restrict__ dst,
                   std::int64_t w_rows, std::int64_t w_cols, std::int64_t row_bytes) {
    __shared__ __align__(16) std::uint32_t s_grid[p60_grid_words(TYPE)];
    p60_stage_sgrid<TYPE>(s_grid, static_cast<int>(threadIdx.x), 256);

    const std::int64_t nblk_row = w_cols / 32;
    const std::int64_t total_blk = w_rows * nblk_row;
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blk) return;

    const std::int64_t row = idx / nblk_row;
    const int kb_global = static_cast<int>(idx - row * nblk_row);
    __half2* out_h2 = reinterpret_cast<__half2*>(dst + row * w_cols + static_cast<std::int64_t>(kb_global) * 32);

    if constexpr (TYPE == kTypeQ8_0) {
        const std::uint8_t* blk = w + row * row_bytes + static_cast<std::size_t>(kb_global) * 34u;
        const __half2 d2 = __half2half2(__ushort_as_half(static_cast<unsigned short>(p60_ld16_g(blk))));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            __half2 lo, hi;
            p60_s8x4_to_h2(p60_ld32_g(blk + 2 + 4 * k), lo, hi);
            out_h2[2 * k] = __hmul2(lo, d2);
            out_h2[2 * k + 1] = __hmul2(hi, d2);
        }
    } else {
        const int sb = kb_global >> 3;
        const int kb = kb_global & 7;
        const std::uint8_t* blk = w + row * row_bytes + static_cast<std::size_t>(sb) * p60_block_bytes(TYPE);
        __half2 wh[16];
        float f0, f1, f2;
        p60_decode_gmem_sb_h2<TYPE>(blk, kb, s_grid, wh, f0, f1, f2);
        if constexpr (p60_is_k16(TYPE)) {
            const __half2 s0 = __float2half2_rn(f0);
            const __half2 s1 = __float2half2_rn(f1);
#pragma unroll
            for (int k = 0; k < 8; ++k) out_h2[k] = __hmul2(wh[k], s0);
#pragma unroll
            for (int k = 8; k < 16; ++k) out_h2[k] = __hmul2(wh[k], s1);
        } else if constexpr (TYPE == kTypeQ2_K) {
            const __half2 s0 = __float2half2_rn(f0);
            const __half2 m0 = __float2half2_rn(-f1);
            const __half2 m1 = __float2half2_rn(-f2);
#pragma unroll
            for (int k = 0; k < 8; ++k) out_h2[k] = __hfma2(wh[k], s0, m0);
#pragma unroll
            for (int k = 8; k < 16; ++k) out_h2[k] = __hfma2(wh[k], s0, m1);
        } else if constexpr (TYPE == kTypeQ4_K) {
            const __half2 s0 = __float2half2_rn(f0);
            const __half2 m0 = __float2half2_rn(-f1);
#pragma unroll
            for (int k = 0; k < 16; ++k) out_h2[k] = __hfma2(wh[k], s0, m0);
        } else {
            const __half2 s0 = __float2half2_rn(f0);
#pragma unroll
            for (int k = 0; k < 16; ++k) out_h2[k] = __hmul2(wh[k], s0);
        }
    }
}

// ===============================================================================================================
// PART 2: GP100 sm_60 Native FP16x2 (__hfma2) Decode MMVQ (ZERO IDP4A!)
// ===============================================================================================================

template <int TYPE, int R, int NC>
__global__ void __launch_bounds__(128)
k_sm60_hfma2_mmvq(const char* __restrict__ weights, std::size_t w_stride_bytes,
                  const char* __restrict__ x_dec, std::size_t x_stride_bytes,
                  float* __restrict__ y, int n_in, int n_out, int n_group,
                  const std::int32_t* __restrict__ w_index) {
    __shared__ __align__(16) std::uint32_t s_grid[p60_grid_words(TYPE)];
    static_assert(sizeof(s_grid) <= 48 * 1024, "SMEM codebook exceeds 48 KiB");

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= n_group) return;

    const int wi = (w_index != nullptr) ? __ldg(w_index + grp) : grp;
    if (wi < 0) return;

    p60_stage_sgrid<TYPE>(s_grid, tid, 128);

    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wid) * R;
    if (row0 >= n_out) return;

    const int nb = n_in / p60_block_elems(TYPE);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * static_cast<std::size_t>(p60_block_bytes(TYPE));
    const std::size_t dsz = ((static_cast<std::size_t>(n_in) / 8u + 15u) / 16u) * 16u;
    const std::size_t cs = static_cast<std::size_t>(n_in) + 2u * dsz;

    const std::uint8_t* wbase = reinterpret_cast<const std::uint8_t*>(weights) +
                                static_cast<std::size_t>(wi) * w_stride_bytes +
                                static_cast<std::size_t>(row0) * row_bytes;
    const char* xb = x_dec + static_cast<std::size_t>(grp) * x_stride_bytes;
    const int max_r = min(R - 1, n_out - 1 - row0);

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    const __half2 z2 = __float2half2_rn(0.0f);

    if constexpr (TYPE == kTypeQ8_0) {
        const int part = lane & 1;
        const int bl = lane >> 1;
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                __half2 xh[NC][8];
                float dx128[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const char* xc = xb + static_cast<std::size_t>(c) * cs;
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        xc + 32u * static_cast<std::size_t>(b) + static_cast<std::size_t>(16 * part)));
                    p60_s8x4_to_h2_div128(xv.x, xh[c][0], xh[c][1]);
                    p60_s8x4_to_h2_div128(xv.y, xh[c][2], xh[c][3]);
                    p60_s8x4_to_h2_div128(xv.z, xh[c][4], xh[c][5]);
                    p60_s8x4_to_h2_div128(xv.w, xh[c][6], xh[c][7]);
                    dx128[c] = __fmul_rn(__ldg(reinterpret_cast<const float*>(xc + n_in + 4 * b)), 128.0f);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::uint8_t* blk = wbase + static_cast<std::size_t>(min(r, max_r)) * row_bytes +
                                              static_cast<std::size_t>(b) * 34u;
                    const float dw = p60_h2f(p60_ld16_g(blk));
                    const std::uint8_t* qp = blk + 2 + 16 * part;
                    __half2 wh[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) p60_s8x4_to_h2(p60_ld32_g(qp + 4 * k), wh[2 * k], wh[2 * k + 1]);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        __half2 h0 = __hmul2(wh[0], xh[c][0]);
                        __half2 h1 = __hmul2(wh[1], xh[c][1]);
                        h0 = __hfma2(wh[2], xh[c][2], h0); h1 = __hfma2(wh[3], xh[c][3], h1);
                        h0 = __hfma2(wh[4], xh[c][4], h0); h1 = __hfma2(wh[5], xh[c][5], h1);
                        h0 = __hfma2(wh[6], xh[c][6], h0); h1 = __hfma2(wh[7], xh[c][7], h1);
                        acc[r][c] = fmaf(p60_h2_sum(__hadd2(h0, h1)), dw * dx128[c], acc[r][c]);
                    }
                }
            }
        }
    } else {
        // Unified 256-elem superblock HFMA2 decode (lane = 8*sb_off + ib32 -> 1 sub-block of 32 elems per lane!)
        const int ib = lane & 7;
        const int sb_off = lane >> 3;
#pragma unroll 1
        for (int sb = sb_off; sb < nb; sb += 4) {
            const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib);
            const std::size_t q_off = blk_i * 32u;
            const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;

            // Load & convert NC activation columns into __half2 (/128) once (reused across all R rows)
            __half2 xh[NC][16];
            float dx128[NC], sx0[NC], sx1[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const char* xc = xb + static_cast<std::size_t>(c) * cs;
                const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(xc + q_off));
                const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(xc + q_off + 16u));
                p60_s8x4_to_h2_div128(xa0.x, xh[c][0], xh[c][1]);
                p60_s8x4_to_h2_div128(xa0.y, xh[c][2], xh[c][3]);
                p60_s8x4_to_h2_div128(xa0.z, xh[c][4], xh[c][5]);
                p60_s8x4_to_h2_div128(xa0.w, xh[c][6], xh[c][7]);
                p60_s8x4_to_h2_div128(xa1.x, xh[c][8], xh[c][9]);
                p60_s8x4_to_h2_div128(xa1.y, xh[c][10], xh[c][11]);
                p60_s8x4_to_h2_div128(xa1.z, xh[c][12], xh[c][13]);
                p60_s8x4_to_h2_div128(xa1.w, xh[c][14], xh[c][15]);
                dx128[c] = __fmul_rn(__ldg(reinterpret_cast<const float*>(xc + d_off)), 128.0f);
                if constexpr (TYPE == kTypeQ4_K) {
                    sx0[c] = __ldg(reinterpret_cast<const float*>(xc + d_off + dsz));
                    sx1[c] = 0.0f;
                } else if constexpr (TYPE == kTypeQ2_K) {
                    __half2 s0 = __hadd2(__hadd2(xh[c][0], xh[c][1]), __hadd2(xh[c][2], xh[c][3]));
                    s0 = __hadd2(s0, __hadd2(__hadd2(xh[c][4], xh[c][5]), __hadd2(xh[c][6], xh[c][7])));
                    __half2 s1 = __hadd2(__hadd2(xh[c][8], xh[c][9]), __hadd2(xh[c][10], xh[c][11]));
                    s1 = __hadd2(s1, __hadd2(__hadd2(xh[c][12], xh[c][13]), __hadd2(xh[c][14], xh[c][15])));
                    sx0[c] = p60_h2_sum(s0);
                    sx1[c] = p60_h2_sum(s1);
                } else {
                    sx0[c] = 0.0f;
                    sx1[c] = 0.0f;
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint8_t* blk = wbase + static_cast<std::size_t>(min(r, max_r)) * row_bytes +
                                          static_cast<std::size_t>(sb) * p60_block_bytes(TYPE);
                __half2 wh[16];
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;

                if constexpr (TYPE == kTypeIQ2_XXS) {
                    const float d = __fmul_rn(p60_h2f(p60_ld16_g(blk)), 0.125f);
                    const std::uint32_t a0 = p60_ld32_g(blk + 2 + 8 * ib);
                    const std::uint32_t a1 = p60_ld32_g(blk + 6 + 8 * ib);
                    f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(a1 >> 28) + 1));
                    int wq[8];
                    own::iq2xxs_smem_decode8(s_grid, a0 & 255u, a1 & 127u, wq[0], wq[1]);
                    own::iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 255u, (a1 >> 7) & 127u, wq[2], wq[3]);
                    own::iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 255u, (a1 >> 14) & 127u, wq[4], wq[5]);
                    own::iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, wq[6], wq[7]);
#pragma unroll
                    for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(wq[k]), wh[2 * k], wh[2 * k + 1]);
                } else if constexpr (TYPE == kTypeIQ2_S) {
                    const float d = p60_h2f(p60_ld16_g(blk));
                    const std::uint32_t qs4 = p60_ld32_g(blk + 2 + 4 * ib);
                    const std::uint32_t sn4 = p60_ld32_g(blk + 34 + 4 * ib);
                    const std::uint32_t qhb = __ldg(blk + 66 + ib);
                    const std::uint32_t scb = __ldg(blk + 74 + ib);
                    f0 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb & 15u)), 0.25f);
                    f1 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb >> 4)), 0.25f);
                    int wq[8];
                    own::iq2s_smem_decode8(s_grid, (qs4 & 255u) | ((qhb << 8) & 0x300u), sn4 & 255u, wq[0], wq[1]);
                    own::iq2s_smem_decode8(s_grid, ((qs4 >> 8) & 255u) | ((qhb << 6) & 0x300u), (sn4 >> 8) & 255u, wq[2], wq[3]);
                    own::iq2s_smem_decode8(s_grid, ((qs4 >> 16) & 255u) | ((qhb << 4) & 0x300u), (sn4 >> 16) & 255u, wq[4], wq[5]);
                    own::iq2s_smem_decode8(s_grid, (qs4 >> 24) | ((qhb << 2) & 0x300u), sn4 >> 24, wq[6], wq[7]);
#pragma unroll
                    for (int k = 0; k < 8; ++k) p60_s8x4_to_h2(static_cast<std::uint32_t>(wq[k]), wh[2 * k], wh[2 * k + 1]);
                } else if constexpr (TYPE == kTypeQ2_K) {
                    const std::uint32_t sb16 = p60_ld16_g(blk + 2 * ib);
                    const std::uint32_t sc0 = sb16 & 15u, m0 = (sb16 >> 4) & 15u;
                    const std::uint32_t sc1 = (sb16 >> 8) & 15u, m1 = sb16 >> 12;
                    const int n128 = ib >> 2, sh = 2 * (ib & 3);
                    const std::uint8_t* qp = blk + 16 + 32 * n128;
#pragma unroll
                    for (int k = 0; k < 4; ++k) p60_u8x4_to_h2(((p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u) * sc0, wh[2 * k], wh[2 * k + 1]);
#pragma unroll
                    for (int k = 4; k < 8; ++k) p60_u8x4_to_h2(((p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u) * sc1, wh[2 * k], wh[2 * k + 1]);
                    const std::uint32_t dm = p60_ld32_g(blk + 80);
                    f0 = p60_h2f(dm);
                    const float dmin = p60_h2f(dm >> 16);
                    f1 = __fmul_rn(dmin, static_cast<float>(m0));
                    f2 = __fmul_rn(dmin, static_cast<float>(m1));
                } else if constexpr (TYPE == kTypeQ3_K) {
                    const int n128 = ib >> 2, sh = 2 * (ib & 3);
                    const std::uint8_t* qp = blk + 32 + 32 * n128;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const std::uint32_t ql = (p60_ld32_g(qp + 4 * k) >> sh) & 0x03030303u;
                        const std::uint32_t neg = ((~p60_ld32_g(blk + 4 * k)) >> ib) & 0x01010101u;
                        p60_s8x4_to_h2(ql | (neg * 0xFCu), wh[2 * k], wh[2 * k + 1]);
                    }
                    const int is0 = 2 * ib;
                    const std::uint32_t lo16 = p60_ld16_g(blk + 96 + (is0 & 7));
                    const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
                    const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
                    const std::uint32_t hi16 = p60_ld16_g(blk + 104 + (is0 & 3));
                    const int hish = 2 * (is0 >> 2);
                    const int sc0 = static_cast<int>(lo0 | (((hi16 >> hish) & 3u) << 4)) - 32;
                    const int sc1 = static_cast<int>(lo1 | ((((hi16 >> 8) >> hish) & 3u) << 4)) - 32;
                    const float d = p60_h2f(p60_ld16_g(blk + 108));
                    f0 = __fmul_rn(d, static_cast<float>(sc0));
                    f1 = __fmul_rn(d, static_cast<float>(sc1));
                } else if constexpr (TYPE == kTypeQ4_K) {
                    const std::uint32_t dm = p60_ld32_g(blk);
                    const int sh = 4 * (ib & 1);
                    const std::uint8_t* qp = blk + 16 + 32 * (ib >> 1);
#pragma unroll
                    for (int k = 0; k < 8; ++k) p60_u8x4_to_h2((p60_ld32_g(qp + 4 * k) >> sh) & 0x0F0F0F0Fu, wh[2 * k], wh[2 * k + 1]);
                    int sc, m;
                    if (ib < 4) {
                        sc = __ldg(blk + 4 + ib) & 63;
                        m = __ldg(blk + 8 + ib) & 63;
                    } else {
                        sc = (__ldg(blk + 4 + ib + 4) & 15) | ((__ldg(blk + 4 + ib - 4) >> 6) << 4);
                        m = (__ldg(blk + 4 + ib + 4) >> 4) | ((__ldg(blk + 4 + ib) >> 6) << 4);
                    }
                    f0 = __fmul_rn(p60_h2f(dm), static_cast<float>(sc));
                    f1 = __fmul_rn(p60_h2f(dm >> 16), static_cast<float>(m));
                } else if constexpr (TYPE == kTypeQ6_K) {
                    const int n = ib >> 2, p = ib & 3;
                    const int sl = 4 * (p >> 1), sh = 2 * p;
                    const std::uint8_t* qlp = blk + 64 * n + 32 * (p & 1);
                    const std::uint8_t* qhp = blk + 128 + 32 * n;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const std::uint32_t v = ((p60_ld32_g(qlp + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                                                (((p60_ld32_g(qhp + 4 * k) >> sh) & 0x03030303u) << 4);
                        const std::uint32_t q = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        p60_s8x4_to_h2(q, wh[2 * k], wh[2 * k + 1]);
                    }
                    const float d = p60_h2f(p60_ld16_g(blk + 208));
                    f0 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(__ldg(blk + 192 + 2 * ib))));
                    f1 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(__ldg(blk + 192 + 2 * ib + 1))));
                }

#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if constexpr (p60_is_k16(TYPE)) {
                        __half2 h0 = z2, h1 = z2;
#pragma unroll
                        for (int k = 0; k < 8; ++k) h0 = __hfma2(wh[k], xh[c][k], h0);
#pragma unroll
                        for (int k = 8; k < 16; ++k) h1 = __hfma2(wh[k], xh[c][k], h1);
                        acc[r][c] = fmaf(p60_h2_sum(h0), f0 * dx128[c], acc[r][c]);
                        acc[r][c] = fmaf(p60_h2_sum(h1), f1 * dx128[c], acc[r][c]);
                    } else {
                        __half2 h0 = z2, h1 = z2;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            h0 = __hfma2(wh[2 * k], xh[c][2 * k], h0);
                            h1 = __hfma2(wh[2 * k + 1], xh[c][2 * k + 1], h1);
                        }
                        acc[r][c] = fmaf(p60_h2_sum(__hadd2(h0, h1)), f0 * dx128[c], acc[r][c]);
                        if constexpr (TYPE == kTypeQ4_K) {
                            acc[r][c] = fmaf(-f1, sx0[c], acc[r][c]);
                        } else if constexpr (TYPE == kTypeQ2_K) {
                            acc[r][c] = fmaf(-(f1 * sx0[c] + f2 * sx1[c]), dx128[c], acc[r][c]);
                        }
                    }
                }
            }
        }
    }

    float* yg = y + static_cast<std::size_t>(grp) * static_cast<std::size_t>(NC) * static_cast<std::size_t>(n_out);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = row0 + r;
        if (gr < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float sum = p60_wsum(acc[r][c]);
                if (lane == 0) yg[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out) + gr] = sum;
            }
        }
    }
}

// ===============================================================================================================
// PART 3: GP100 sm_60 Native FP16x2 (__hfma2) Head-Grouped G = 8 Split-K MLA Attention (ZERO IDP4A!)
// ===============================================================================================================

struct Sm60MlaDevArgs {
    const float* q_abs;
    const float* q_rope;
    std::int64_t qa_tok, qa_head;
    std::int64_t qr_tok, qr_head;
    const void* kv_cmpr;
    const void* k_pe;
    const std::int32_t* d_n_kv;
    const std::int32_t* d_n_kv_q;
    const std::int32_t* q_pos;
    const std::int32_t* kv_pos;
    const std::int32_t* sel_slots;
    const std::uint32_t* sel_mask;
    const float* sinks;
    float* part;
    float* pmd;
    float* latent_out;
    int n_head, n_tok, n_kv, n_kv_max, n_split;
    int causal_window, n_sel, mask_words, direct;
    float kq_scale;
};

__device__ __forceinline__ int mla60_live_n_kv(const Sm60MlaDevArgs& a, int t) {
    if (a.d_n_kv_q != nullptr) return min(__ldg(a.d_n_kv_q + t), a.n_kv_max);
    if (a.d_n_kv != nullptr) return min(__ldg(a.d_n_kv), a.n_kv_max);
    return min(a.n_kv, a.n_kv_max);
}

__device__ __forceinline__ int mla60_resolve_slot(const Sm60MlaDevArgs& a, int t, int nkv, int qpos,
                                                  int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel_slots != nullptr) {
        slot = __ldg(a.sel_slots + static_cast<std::int64_t>(t) * a.n_sel + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask != nullptr) {
        const std::uint32_t w = __ldg(a.sel_mask + static_cast<std::int64_t>(t) * a.mask_words + (slot >> 5));
        if (((w >> (slot & 31)) & 1u) == 0u) return -1;
    }
    if (a.kv_pos != nullptr) {
        const int kp = __ldg(a.kv_pos + slot);
        if (kp > qpos) return -1;
        if (a.causal_window > 0 && (qpos - kp) >= a.causal_window) return -1;
    } else if (a.q_pos != nullptr) {
        if (slot > qpos) return -1;
        if (a.causal_window > 0 && (qpos - slot) >= a.causal_window) return -1;
    }
    return slot;
}

__device__ __forceinline__ float mla60_final_mult(float m, float l, const float* sinks, int h) {
    if (sinks != nullptr) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == p60_neg_inf()) ? 0.0f : __expf(m - m2);
        const float den = l * f + __expf(sk - m2);
        return (den > 0.0f) ? (f / den) : 0.0f;
    }
    return (l > 0.0f) ? (1.0f / l) : 0.0f;
}

struct SmemMla60 {
    static constexpr int RT = 16;
    static constexpr int kW2 = (kMlaR + kMlaP) / 2;  // 288 __half2 = 576 halves
    __half2 sq_h2[kMlaG][kW2];      // 9,216 B
    __half2 sk_h2[RT][kW2];         // 18,432 B
    float sq_fac[kMlaG];            // 32 B
    float sc[kMlaG][RT];            // 512 B
    __half2 spt_h2[RT][kMlaG];      // 512 B (pre-broadcast probabilities)
    int srow[RT];
    int sany[RT];
    float m_run[kMlaG];
    float l_run[kMlaG];
    float corr[kMlaG];
};

template <int FMT>
__global__ void __launch_bounds__(kMlaThreads)
k_sm60_hfma2_mla_g8(const Sm60MlaDevArgs a) {
    constexpr int RT = SmemMla60::RT;
    __shared__ __align__(16) SmemMla60 sm;
    static_assert(sizeof(SmemMla60) <= 48 * 1024, "SmemMla60 exceeds 48 KiB");

    const int t = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * kMlaG;
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int nkv = mla60_live_n_kv(a, t);
    const int end_idx = (a.sel_slots != nullptr) ? a.n_sel : nkv;
    const int per = (end_idx + a.n_split - 1) / a.n_split;
    const int begin = sp * per;
    const int end = min(end_idx, begin + per);

    if (begin >= end) {
        if (a.direct) {
            for (int g = 0; g < kMlaG; ++g) {
                const int h = h0 + g;
                const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
                float* out = a.latent_out + hi * kMlaR;
                out[2 * tid] = 0.0f;
                out[2 * tid + 1] = 0.0f;
            }
        } else if (tid < kMlaG) {
            const int h = h0 + tid;
            const std::int64_t pm = (static_cast<std::int64_t>(h * a.n_tok + t) * a.n_split + sp) * 2;
            a.pmd[pm] = p60_neg_inf();
            a.pmd[pm + 1] = 0.0f;
        }
        return;
    }

    // Load G = 8 query heads into sq_h2 with per-head [-16, +16] absmax normalization (immune to FP16 overflow/underflow)
    {
        const int h = h0 + wid;
        const float* qa = a.q_abs + static_cast<std::int64_t>(h) * a.qa_head + static_cast<std::int64_t>(t) * a.qa_tok;
        const float* qr = a.q_rope + static_cast<std::int64_t>(t) * a.qr_tok + static_cast<std::int64_t>(h) * a.qr_head;
        float qv[18];
        float amax = 0.0f;
#pragma unroll
        for (int r = 0; r < 9; ++r) {
            const int idx2 = lane * 9 + r;
            const float v0 = (idx2 < 256) ? __ldg(qa + 2 * idx2) : __ldg(qr + 2 * (idx2 - 256));
            const float v1 = (idx2 < 256) ? __ldg(qa + 2 * idx2 + 1) : __ldg(qr + 2 * (idx2 - 256) + 1);
            qv[2 * r] = v0;
            qv[2 * r + 1] = v1;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        amax = p60_wmax(amax);
        const float fac = (amax > 1e-30f) ? (amax * (1.0f / 16.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (16.0f / amax) : 1.0f;
        if (lane == 0) {
            sm.sq_fac[wid] = fac * a.kq_scale;
            sm.m_run[wid] = p60_neg_inf();
            sm.l_run[wid] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 9; ++r) {
            sm.sq_h2[wid][lane * 9 + r] = __floats2half2_rn(qv[2 * r] * inv, qv[2 * r + 1] * inv);
        }
    }
    __syncthreads();

    const int qpos = (a.q_pos != nullptr) ? __ldg(a.q_pos + t) : (nkv - 1);
    const __half2 z2 = __float2half2_rn(0.0f);

    float2 out_acc[kMlaG];
#pragma unroll
    for (int g = 0; g < kMlaG; ++g) out_acc[g] = make_float2(0.0f, 0.0f);

    for (int j0 = begin; j0 < end; j0 += RT) {
        const int nt = min(RT, end - j0);
        if (tid < RT) {
            sm.srow[tid] = (tid < nt) ? mla60_resolve_slot(a, t, nkv, qpos, j0 + tid, end) : -1;
        }
        __syncthreads();

        // 1. Stage RT keys into SMEM sk_h2[jj][288] (shared by Q.K and P.V across 8 heads!)
        // 8 warps x 2 keys/warp = 16 keys.
        for (int u = 0; u < 2; ++u) {
            const int jj = wid + 8 * u;
            const int pr = (jj < nt) ? sm.srow[jj] : -1;
            if (pr < 0) continue;

            if constexpr (FMT == kSm60MlaQ8_0) {
                const std::uint8_t* row = static_cast<const std::uint8_t*>(a.kv_cmpr) + static_cast<std::size_t>(pr) * 544u;
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(row + lane * 16));
                const __half2 sc2 = __half2half2(__ldg(reinterpret_cast<const __half*>(row + 512) + (lane >> 1)));
                __half2 h0, h1, h2, h3, h4, h5, h6, h7;
                p60_s8x4_to_h2(kv.x, h0, h1);
                p60_s8x4_to_h2(kv.y, h2, h3);
                p60_s8x4_to_h2(kv.z, h4, h5);
                p60_s8x4_to_h2(kv.w, h6, h7);
                __half2* dst = &sm.sk_h2[jj][lane * 8];
                dst[0] = __hmul2(h0, sc2); dst[1] = __hmul2(h1, sc2);
                dst[2] = __hmul2(h2, sc2); dst[3] = __hmul2(h3, sc2);
                dst[4] = __hmul2(h4, sc2); dst[5] = __hmul2(h5, sc2);
                dst[6] = __hmul2(h6, sc2); dst[7] = __hmul2(h7, sc2);
                sm.sk_h2[jj][256 + lane] = __ldg(reinterpret_cast<const __half2*>(a.k_pe) +
                                                 static_cast<std::int64_t>(pr) * 32 + lane);
            } else if constexpr (FMT == kSm60MlaQ4_0) {
                const std::uint8_t* row = static_cast<const std::uint8_t*>(a.kv_cmpr) + static_cast<std::size_t>(pr) * 288u;
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(row + lane * 8));
                const __half2 sc2 = __half2half2(__ldg(reinterpret_cast<const __half*>(row + 256) + (lane >> 1)));
                auto unpack_nibs = [](std::uint32_t w16) -> std::uint32_t {
                    return (w16 & 0x0Fu) | (((w16 >> 4) & 0x0Fu) << 8) |
                           (((w16 >> 8) & 0x0Fu) << 16) | (((w16 >> 12) & 0x0Fu) << 24);
                };
                __half2 h0, h1, h2, h3, h4, h5, h6, h7;
                p60_u4x4_to_h2(unpack_nibs(pk.x & 0xFFFFu), h0, h1);
                p60_u4x4_to_h2(unpack_nibs(pk.x >> 16), h2, h3);
                p60_u4x4_to_h2(unpack_nibs(pk.y & 0xFFFFu), h4, h5);
                p60_u4x4_to_h2(unpack_nibs(pk.y >> 16), h6, h7);
                __half2* dst = &sm.sk_h2[jj][lane * 8];
                dst[0] = __hmul2(h0, sc2); dst[1] = __hmul2(h1, sc2);
                dst[2] = __hmul2(h2, sc2); dst[3] = __hmul2(h3, sc2);
                dst[4] = __hmul2(h4, sc2); dst[5] = __hmul2(h5, sc2);
                dst[6] = __hmul2(h6, sc2); dst[7] = __hmul2(h7, sc2);
                sm.sk_h2[jj][256 + lane] = __ldg(reinterpret_cast<const __half2*>(a.k_pe) +
                                                 static_cast<std::int64_t>(pr) * 32 + lane);
            } else if constexpr (FMT == kSm60MlaF16) {
                const __half2* lat = reinterpret_cast<const __half2*>(a.kv_cmpr) + static_cast<std::int64_t>(pr) * 256;
                const __half2* pe  = reinterpret_cast<const __half2*>(a.k_pe) + static_cast<std::int64_t>(pr) * 32;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.sk_h2[jj][r * 32 + lane] = __ldg(lat + r * 32 + lane);
                sm.sk_h2[jj][256 + lane] = __ldg(pe + lane);
            } else {
                const float2* lat = reinterpret_cast<const float2*>(a.kv_cmpr) + static_cast<std::int64_t>(pr) * 256;
                const float2* pe  = reinterpret_cast<const float2*>(a.k_pe) + static_cast<std::int64_t>(pr) * 32;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float2 fv = __ldg(lat + r * 32 + lane);
                    sm.sk_h2[jj][r * 32 + lane] = __floats2half2_rn(fv.x, fv.y);
                }
                const float2 fp = __ldg(pe + lane);
                sm.sk_h2[jj][256 + lane] = __floats2half2_rn(fp.x, fp.y);
            }
        }
        __syncthreads();

        // 2. Q.K scores using native 18.7 TFLOPS __hfma2 across all 8 heads (lane owns 9 half2 = 18 dims)
        for (int u = 0; u < 2; ++u) {
            const int jj = wid + 8 * u;
            if (jj >= nt) continue;
            if (sm.srow[jj] < 0) {
                if (lane < kMlaG) sm.sc[lane][jj] = p60_neg_inf();
                continue;
            }
            __half2 kh[9];
#pragma unroll
            for (int r = 0; r < 9; ++r) kh[r] = sm.sk_h2[jj][lane * 9 + r];
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                __half2 a0 = __hmul2(kh[0], sm.sq_h2[g][lane * 9 + 0]);
                __half2 a1 = __hmul2(kh[1], sm.sq_h2[g][lane * 9 + 1]);
                a0 = __hfma2(kh[2], sm.sq_h2[g][lane * 9 + 2], a0);
                a1 = __hfma2(kh[3], sm.sq_h2[g][lane * 9 + 3], a1);
                a0 = __hfma2(kh[4], sm.sq_h2[g][lane * 9 + 4], a0);
                a1 = __hfma2(kh[5], sm.sq_h2[g][lane * 9 + 5], a1);
                a0 = __hfma2(kh[6], sm.sq_h2[g][lane * 9 + 6], a0);
                a1 = __hfma2(kh[7], sm.sq_h2[g][lane * 9 + 7], a1);
                a0 = __hfma2(kh[8], sm.sq_h2[g][lane * 9 + 8], a0);
                const float s = p60_wsum(p60_h2_sum(__hadd2(a0, a1))) * sm.sq_fac[g];
                if (lane == 0) sm.sc[g][jj] = s;
            }
        }
        __syncthreads();

        // 3. Online softmax (1 warp per head) + pre-broadcast __half2 probabilities
        {
            const float s_val = (lane < nt) ? sm.sc[wid][lane] : p60_neg_inf();
            const float m_tile = p60_wmax(s_val);
            const float m_old = sm.m_run[wid];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == p60_neg_inf() || m_new == p60_neg_inf()) ? 1.0f : __expf(m_old - m_new);
            const float e = (lane < nt && s_val != p60_neg_inf() && m_new != p60_neg_inf()) ? __expf(s_val - m_new) : 0.0f;
            const float l_tile = p60_wsum(e);
            if (lane < RT) sm.spt_h2[lane][wid] = __float2half2_rn(e);
            if (lane == 0) {
                sm.corr[wid] = alpha;
                sm.m_run[wid] = m_new;
                sm.l_run[wid] = sm.l_run[wid] * alpha + l_tile;
            }
        }
        __syncthreads();

        if (tid < nt) {
            int any = 0;
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                const std::uint32_t bits = *reinterpret_cast<const std::uint32_t*>(&sm.spt_h2[tid][g]);
                any |= ((bits & 0x7FFF7FFFu) != 0u);
            }
            sm.sany[tid] = any;
        }
        __syncthreads();

        // 4. P.V using native __hfma2 tile accumulators folded into FP32 running out_acc[8] per tile (zero overflow!)
        __half2 tacc[kMlaG];
#pragma unroll
        for (int g = 0; g < kMlaG; ++g) tacc[g] = z2;

        for (int jj = 0; jj < nt; ++jj) {
            if (!sm.sany[jj]) continue;
            const __half2 vh = sm.sk_h2[jj][tid];
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                tacc[g] = __hfma2(sm.spt_h2[jj][g], vh, tacc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < kMlaG; ++g) {
            const float al = sm.corr[g];
            const float2 tf = __half22float2(tacc[g]);
            out_acc[g].x = fmaf(out_acc[g].x, al, tf.x);
            out_acc[g].y = fmaf(out_acc[g].y, al, tf.y);
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < kMlaG; ++g) {
        const int h = h0 + g;
        const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
        if (a.direct) {
            const float mult = mla60_final_mult(sm.m_run[g], sm.l_run[g], a.sinks, h);
            float* out = a.latent_out + hi * kMlaR;
            out[2 * tid] = out_acc[g].x * mult;
            out[2 * tid + 1] = out_acc[g].y * mult;
        } else {
            const std::int64_t bi = hi * a.n_split + sp;
            if (tid == 0) {
                a.pmd[bi * 2] = sm.m_run[g];
                a.pmd[bi * 2 + 1] = sm.l_run[g];
            }
            if (sm.m_run[g] != p60_neg_inf()) {
                float* out = a.part + bi * kMlaR;
                out[2 * tid] = out_acc[g].x;
                out[2 * tid + 1] = out_acc[g].y;
            }
        }
    }
}

__global__ void __launch_bounds__(kMlaThreads)
k_sm60_mla_merge(const float* __restrict__ part, const float* __restrict__ pmd,
                 const float* __restrict__ sinks, int kv_lora, int n_head, int n_tok,
                 int n_split, float* __restrict__ latent) {
    const int hi = static_cast<int>(blockIdx.x);
    if (hi >= n_head * n_tok) return;
    const int h = hi / n_tok;
    const float* pm = pmd + static_cast<std::int64_t>(hi) * n_split * 2;

    __shared__ float w_s[kMlaMaxSplit];
    __shared__ float inv_s;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (threadIdx.x < 32) {
        float m = (sinks != nullptr) ? __ldg(sinks + h) : p60_neg_inf();
        for (int s = lane; s < n_split; s += 32) m = fmaxf(m, pm[2 * s]);
        m = p60_wmax(m);
        float den = 0.0f;
        for (int s = lane; s < n_split; s += 32) {
            const float ms = pm[2 * s];
            const float w = (ms == p60_neg_inf() || m == p60_neg_inf()) ? 0.0f : __expf(ms - m);
            w_s[s] = w;
            den = fmaf(pm[2 * s + 1], w, den);
        }
        den = p60_wsum(den);
        if (lane == 0) {
            if (sinks != nullptr && m != p60_neg_inf()) den += __expf(__ldg(sinks + h) - m);
            inv_s = (den > 0.0f) ? (1.0f / den) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = inv_s;
    const std::int64_t base = static_cast<std::int64_t>(hi) * n_split * kv_lora;
    float* out = latent + static_cast<std::int64_t>(hi) * kv_lora;
    for (int d2 = static_cast<int>(threadIdx.x); d2 < kv_lora / 2; d2 += kMlaThreads) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int s = 0; s < n_split; ++s) {
            const float w = w_s[s];
            if (w == 0.0f) continue;
            const float2 v = reinterpret_cast<const float2*>(part + base + static_cast<std::int64_t>(s) * kv_lora)[d2];
            acc.x = fmaf(v.x, w, acc.x);
            acc.y = fmaf(v.y, w, acc.y);
        }
        reinterpret_cast<float2*>(out)[d2] = make_float2(acc.x * inv, acc.y * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side caps & dispatch helpers

struct DevCaps60 {
    bool init = false;
    int cc = 0;
    int sm_count = 0;
};

DevCaps60 query_caps_60(int device) {
    static DevCaps60 cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    DevCaps60& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            c.sm_count = prop.multiProcessorCount;
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

template <int TYPE>
bool launch_gemm60_type(const DevParams60& dp, int cfg, int n_groups, cudaStream_t st) {
    const int bm = (cfg == 0) ? 32 : 64;
    const int bn = (cfg == 0) ? 8 : (cfg == 1 ? 32 : 64);
    const unsigned gx = static_cast<unsigned>((dp.w_rows + bm - 1) / bm);
    const unsigned gy = (dp.tiles != nullptr)
        ? static_cast<unsigned>(dp.n_tiles)
        : static_cast<unsigned>((dp.max_rows + bn - 1) / bn);
    const unsigned gz = (dp.tiles != nullptr) ? 1u : static_cast<unsigned>(n_groups);
    if (gx == 0 || gy == 0 || gz == 0 || gy > 65535u || gz > 65535u) return false;
    const dim3 grid(gx, gy, gz);
    if constexpr (TYPE == kTypeQ8_0) {
        if (cfg == 0) k_sm60_hfma2_q80_small<<<grid, 128, 0, st>>>(dp);
        else if (cfg == 1) k_sm60_hfma2_q80_tiled<32><<<grid, 256, 0, st>>>(dp);
        else k_sm60_hfma2_q80_tiled<64><<<grid, 256, 0, st>>>(dp);
    } else {
        if (cfg == 0) k_sm60_hfma2_small<TYPE><<<grid, 128, 0, st>>>(dp);
        else if (cfg == 1) k_sm60_hfma2_tiled<TYPE, 32><<<grid, 256, 0, st>>>(dp);
        else k_sm60_hfma2_tiled<TYPE, 64><<<grid, 256, 0, st>>>(dp);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int TYPE>
bool launch_mmvq60_type(const char* w, std::size_t ws, const char* x, std::size_t xs, float* y,
                        int n_in, int n_out, int n_group, int nc, const std::int32_t* w_idx, cudaStream_t st) {
    constexpr int R = (TYPE == kTypeQ8_0) ? 4 : 2;
    const unsigned gx = static_cast<unsigned>((n_out + 4 * R - 1) / (4 * R));
    const dim3 grid(gx, static_cast<unsigned>(n_group));
    switch (nc) {
        case 1: k_sm60_hfma2_mmvq<TYPE, R, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 2: k_sm60_hfma2_mmvq<TYPE, R, 2><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 3: k_sm60_hfma2_mmvq<TYPE, R, 3><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 4: k_sm60_hfma2_mmvq<TYPE, R, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool validate_gemm60(const Sm60GemmProduct& p) {
    if (!sm60_type_supported(p.type)) return false;
    if ((p.w == nullptr && p.w_ptrs == nullptr) || p.xq == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.ld_dst < p.w_rows) return false;
    if (p.n > 1 && p.bounds == nullptr) return false;
    if (p.tiles != nullptr && p.n_tiles <= 0) return false;
    if (p.tiles == nullptr && p.max_rows <= 0) return false;
    if (p.w_cols % p60_block_elems(p.type) != 0) return false;
    if (p.w != nullptr && (reinterpret_cast<std::uintptr_t>(p.w) & 1u) != 0u) return false;
    if (p.w == nullptr && (p.w_ptr_byte_offset & 1u) != 0u) return false;
    if ((p.expert_bytes & 1u) != 0u) return false;
    if ((reinterpret_cast<std::uintptr_t>(p.xq) & 3u) != 0u) return false;
    return true;
}

bool format_ok_60(int fmt) {
    return fmt == kSm60MlaF32 || fmt == kSm60MlaF16 || fmt == kSm60MlaQ8_0 || fmt == kSm60MlaQ4_0;
}

bool validate_mla60(const Sm60MlaArgs& a, bool direct) {
    if (a.kv_lora != kMlaR || a.n_rot != kMlaP || a.n_head <= 0 || (a.n_head % kMlaG) != 0 || a.n_tok <= 0) return false;
    if (!format_ok_60(a.kv_format)) return false;
    if (!a.q_absorbed || !a.q_pe || !a.kv_cmpr || !a.k_pe) return false;
    if (direct && !a.latent_out) return false;
    if (!direct && (!a.part || !a.pmd)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    if (cap <= 0 && (a.sel_slots == nullptr || a.n_sel <= 0)) return false;
    return true;
}

Sm60MlaDevArgs build_mla60_dev_args(const Sm60MlaArgs& a, int ns, bool direct) {
    Sm60MlaDevArgs d{};
    d.q_abs = a.q_absorbed;
    d.q_rope = a.q_pe;
    d.qa_tok = (a.qa_tok > 0) ? a.qa_tok : kMlaR;
    d.qa_head = (a.qa_head > 0) ? a.qa_head : static_cast<std::int64_t>(a.n_tok) * kMlaR;
    d.qr_tok = (a.qr_tok > 0) ? a.qr_tok : static_cast<std::int64_t>(a.n_head) * kMlaP;
    d.qr_head = (a.qr_head > 0) ? a.qr_head : kMlaP;
    d.kv_cmpr = a.kv_cmpr;
    d.k_pe = a.k_pe;
    d.d_n_kv = a.d_n_kv;
    d.d_n_kv_q = a.d_n_kv_q;
    d.q_pos = a.q_pos;
    d.kv_pos = a.kv_pos;
    d.sel_slots = a.sel_slots;
    d.sel_mask = a.sel_mask;
    d.sinks = a.sinks;
    d.part = a.part;
    d.pmd = a.pmd;
    d.latent_out = a.latent_out;
    d.n_head = a.n_head;
    d.n_tok = a.n_tok;
    d.n_kv = (a.n_kv > 0) ? a.n_kv : a.n_kv_max;
    d.n_kv_max = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    d.n_split = ns;
    d.causal_window = a.causal_window;
    d.n_sel = a.n_sel;
    d.mask_words = a.mask_words;
    d.direct = direct ? 1 : 0;
    d.kq_scale = a.kq_scale;
    return d;
}

bool launch_mla60_impl(const Sm60MlaArgs& a, bool direct, cudaStream_t st) {
    if (!validate_mla60(a, direct)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMlaMaxSplit)
                                   : sm60_hfma2_mla_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const Sm60MlaDevArgs d = build_mla60_dev_args(a, ns, direct);
    const dim3 grid(static_cast<unsigned>(d.n_tok),
                    static_cast<unsigned>(d.n_head / kMlaG),
                    static_cast<unsigned>(d.n_split));
    switch (a.kv_format) {
        case kSm60MlaQ8_0: k_sm60_hfma2_mla_g8<kSm60MlaQ8_0><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm60MlaQ4_0: k_sm60_hfma2_mla_g8<kSm60MlaQ4_0><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm60MlaF16:  k_sm60_hfma2_mla_g8<kSm60MlaF16><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm60MlaF32:  k_sm60_hfma2_mla_g8<kSm60MlaF32><<<grid, kMlaThreads, 0, st>>>(d); break;
        default:           return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_mla_partial_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

bool sm60_device_is_gp100(int device) {
    return query_caps_60(device).cc == 60;
}

bool sm60_type_supported(int type) {
    return p60_block_bytes(type) > 0;
}

bool sm60_hfma2_gemm_can_run(const Sm60GemmProduct& p, int device, bool allow_any_fp16x2) {
    const DevCaps60 c = query_caps_60(device);
    const bool dev_ok = allow_any_fp16x2 ? (c.cc >= 53) : (c.cc == 60);
    return dev_ok && validate_gemm60(p);
}

bool sm60_hfma2_gemm_run(const Sm60GemmProduct& p, void* stream, int cfg_override) {
    if (!validate_gemm60(p)) return false;
    DevParams60 dp{};
    dp.w = static_cast<const std::uint8_t*>(p.w);
    dp.w_ptrs = p.w_ptrs;
    dp.w_ptr_byte_offset = p.w_ptr_byte_offset;
    dp.w_rows = p.w_rows;
    dp.row_bytes = (p.w_cols / p60_block_elems(p.type)) * p60_block_bytes(p.type);
    dp.expert_bytes = p.expert_bytes;
    dp.kb_total = static_cast<int>(p.w_cols / 32);
    dp.xq = static_cast<const std::uint8_t*>(p.xq);
    dp.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    dp.xq_row_map = p.xq_row_map;
    dp.bounds = p.bounds;
    dp.ids = p.ids;
    dp.tiles = p.tiles;
    dp.n_tiles = p.n_tiles;
    dp.max_rows = p.max_rows;
    dp.dst = p.dst;
    dp.ld_dst = p.ld_dst;

    const std::int64_t typ = (p.opt_rows > 0) ? p.opt_rows : p.max_rows;
    const int cfg = (cfg_override >= 0 && cfg_override <= 2) ? cfg_override
                                                             : (typ <= 8 ? 0 : (typ <= 32 ? 1 : 2));
    const auto st = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (p.type) {
        case kTypeIQ2_XXS: ok = launch_gemm60_type<kTypeIQ2_XXS>(dp, cfg, p.n, st); break;
        case kTypeIQ2_S:   ok = launch_gemm60_type<kTypeIQ2_S>(dp, cfg, p.n, st); break;
        case kTypeQ2_K:    ok = launch_gemm60_type<kTypeQ2_K>(dp, cfg, p.n, st); break;
        case kTypeQ3_K:    ok = launch_gemm60_type<kTypeQ3_K>(dp, cfg, p.n, st); break;
        case kTypeQ4_K:    ok = launch_gemm60_type<kTypeQ4_K>(dp, cfg, p.n, st); break;
        case kTypeQ6_K:    ok = launch_gemm60_type<kTypeQ6_K>(dp, cfg, p.n, st); break;
        case kTypeQ8_0:    ok = launch_gemm60_type<kTypeQ8_0>(dp, cfg, p.n, st); break;
        default:           return false;
    }
    if (ok) g_gemm_launches.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool sm60_dequant_to_f16(int type, const void* w, void* dst_f16,
                         std::int64_t w_rows, std::int64_t w_cols, void* stream) {
    if (!sm60_type_supported(type) || !w || !dst_f16 || w_rows <= 0 || w_cols <= 0) return false;
    if (w_cols % p60_block_elems(type) != 0) return false;
    const std::int64_t row_bytes = (w_cols / p60_block_elems(type)) * p60_block_bytes(type);
    const std::int64_t total_blk = w_rows * (w_cols / 32);
    const unsigned blocks = static_cast<unsigned>((total_blk + 255) / 256);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* wp = static_cast<const std::uint8_t*>(w);
    auto* dp = static_cast<__half*>(dst_f16);
    switch (type) {
        case kTypeIQ2_XXS: k_sm60_dequant_f16<kTypeIQ2_XXS><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeIQ2_S:   k_sm60_dequant_f16<kTypeIQ2_S><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeQ2_K:    k_sm60_dequant_f16<kTypeQ2_K><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeQ3_K:    k_sm60_dequant_f16<kTypeQ3_K><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeQ4_K:    k_sm60_dequant_f16<kTypeQ4_K><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeQ6_K:    k_sm60_dequant_f16<kTypeQ6_K><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        case kTypeQ8_0:    k_sm60_dequant_f16<kTypeQ8_0><<<blocks, 256, 0, st>>>(wp, dp, w_rows, w_cols, row_bytes); break;
        default:           return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool sm60_fp16_cublas_gemm(void* cublas_handle, const void* w_f16, const void* x_f16, float* y_f32,
                           std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok,
                           std::int64_t ld_dst, void* stream) {
    if (!cublas_handle || !w_f16 || !x_f16 || !y_f32 || n_in <= 0 || n_out <= 0 || n_tok <= 0 || ld_dst < n_out) return false;
    auto blas = static_cast<cublasHandle_t>(cublas_handle);
    if (cublasSetStream(blas, static_cast<cudaStream_t>(stream)) != CUBLAS_STATUS_SUCCESS) return false;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t rc = cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(n_out), static_cast<int>(n_tok), static_cast<int>(n_in),
        &alpha,
        w_f16, CUDA_R_16F, static_cast<int>(n_in),
        x_f16, CUDA_R_16F, static_cast<int>(n_in),
        &beta,
        y_f32, CUDA_R_32F, static_cast<int>(ld_dst),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) return false;
    g_fp16_cublas_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm60_hfma2_mmvq(int type, const void* weights, const void* x_dec, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    if (!sm60_type_supported(type) || !weights || !x_dec || !y) return false;
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % p60_block_elems(type)) != 0) return false;
    const std::size_t cs = own::act_row_size(n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nc = std::min(4, ncols - c0);
        const char* xc = static_cast<const char*>(x_dec) + static_cast<std::size_t>(c0) * cs;
        float* yc = y + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out);
        bool ok = false;
        switch (type) {
            case kTypeIQ2_XXS: ok = launch_mmvq60_type<kTypeIQ2_XXS>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeIQ2_S:   ok = launch_mmvq60_type<kTypeIQ2_S>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeQ2_K:    ok = launch_mmvq60_type<kTypeQ2_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeQ3_K:    ok = launch_mmvq60_type<kTypeQ3_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeQ4_K:    ok = launch_mmvq60_type<kTypeQ4_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeQ6_K:    ok = launch_mmvq60_type<kTypeQ6_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            case kTypeQ8_0:    ok = launch_mmvq60_type<kTypeQ8_0>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, st); break;
            default:           return false;
        }
        if (!ok) return false;
    }
    g_mmvq_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm60_hfma2_mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes,
                             const void* x_dec, std::size_t x_stride_bytes, float* y,
                             int n_in, int n_out, int n_group, int ncols,
                             const std::int32_t* w_index, void* stream) {
    if (!sm60_type_supported(type) || !weights || !x_dec || !y) return false;
    if (n_in <= 0 || n_out <= 0 || n_group <= 0 || ncols < 1 || ncols > 4 || (n_in % p60_block_elems(type)) != 0) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (type) {
        case kTypeIQ2_XXS: ok = launch_mmvq60_type<kTypeIQ2_XXS>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeIQ2_S:   ok = launch_mmvq60_type<kTypeIQ2_S>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeQ2_K:    ok = launch_mmvq60_type<kTypeQ2_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeQ3_K:    ok = launch_mmvq60_type<kTypeQ3_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeQ4_K:    ok = launch_mmvq60_type<kTypeQ4_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeQ6_K:    ok = launch_mmvq60_type<kTypeQ6_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        case kTypeQ8_0:    ok = launch_mmvq60_type<kTypeQ8_0>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, st); break;
        default:           return false;
    }
    if (ok) g_mmvq_launches.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool sm60_hfma2_mla_supported(int kv_lora, int n_rot, int n_head, int kv_format,
                              int device, bool allow_any_fp16x2) {
    if (kv_lora != kMlaR || n_rot != kMlaP || n_head <= 0 || (n_head % kMlaG) != 0) return false;
    if (!format_ok_60(kv_format)) return false;
    const DevCaps60 c = query_caps_60(device);
    return allow_any_fp16x2 ? (c.cc >= 53) : (c.cc == 60);
}

int sm60_hfma2_mla_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel, int device) {
    const DevCaps60 c = query_caps_60(device);
    const int sms = (c.sm_count > 0) ? c.sm_count : 56;
    const int eff_kv = (n_sel > 0) ? n_sel : max_kv;
    const int tiles = std::max(1, (eff_kv + 63) / 64);
    const int h_groups = std::max(1, n_head / kMlaG);
    const int base_blocks = std::max(1, n_tok) * h_groups;
    const int target_blocks = sms * 2;  // 2 CTAs/SM on GP100 (56 SMs, 64 KiB SMEM/SM)
    int ns = (target_blocks + base_blocks - 1) / base_blocks;
    if (eff_kv >= 65536 && n_tok <= 4) ns = std::max(ns, std::min(std::max(1, 64 / std::max(1, n_tok)), tiles));
    ns = std::max(1, std::min(ns, std::min(tiles, kMlaMaxSplit)));
    return ns;
}

bool sm60_hfma2_mla_partials(const Sm60MlaArgs& a, void* stream) {
    return launch_mla60_impl(a, false, static_cast<cudaStream_t>(stream));
}

bool sm60_hfma2_mla_merge(const float* part, const float* pmd, const float* sinks,
                           int kv_lora, int n_head, int n_tok, int n_split,
                           float* latent_out, void* stream) {
    if (!part || !pmd || !latent_out || kv_lora <= 0 || (kv_lora & 1) != 0 ||
        n_head <= 0 || n_tok <= 0 || n_split <= 0 || n_split > kMlaMaxSplit) {
        return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    k_sm60_mla_merge<<<static_cast<unsigned>(n_head * n_tok), kMlaThreads, 0, st>>>(
        part, pmd, sinks, kv_lora, n_head, n_tok, n_split, latent_out);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_mla_merge_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm60_hfma2_mla_run(const Sm60MlaArgs& a, void* stream) {
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMlaMaxSplit)
                                   : sm60_hfma2_mla_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const auto st = static_cast<cudaStream_t>(stream);
    if (ns == 1) return launch_mla60_impl(a, true, st);
    Sm60MlaArgs copy = a;
    copy.n_split = ns;
    if (!launch_mla60_impl(copy, false, st)) return false;
    return sm60_hfma2_mla_merge(a.part, a.pmd, a.sinks, a.kv_lora, a.n_head, a.n_tok, ns, a.latent_out, stream);
}

PascalSm60Hfma2Stats pascal_sm60_hfma2_stats() {
    PascalSm60Hfma2Stats s;
    s.gemm_launches = g_gemm_launches.load(std::memory_order_relaxed);
    s.fp16_cublas_launches = g_fp16_cublas_launches.load(std::memory_order_relaxed);
    s.mmvq_launches = g_mmvq_launches.load(std::memory_order_relaxed);
    s.mla_partial_launches = g_mla_partial_launches.load(std::memory_order_relaxed);
    s.mla_merge_launches = g_mla_merge_launches.load(std::memory_order_relaxed);
    return s;
}

void pascal_sm60_hfma2_reset_stats() {
    g_gemm_launches.store(0, std::memory_order_relaxed);
    g_fp16_cublas_launches.store(0, std::memory_order_relaxed);
    g_mmvq_launches.store(0, std::memory_order_relaxed);
    g_mla_partial_launches.store(0, std::memory_order_relaxed);
    g_mla_merge_launches.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::sm60
