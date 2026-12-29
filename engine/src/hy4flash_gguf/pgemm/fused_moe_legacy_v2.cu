// Cleanroom Pre-Blackwell Phase B (46-2): Zero-Sync GPU-Grouped Fused Gate+Up+SwiGLU MoE Pipeline
// + Batched BF16->FP16 Strided-Batched cuBLAS Helper (wk_b / wv_b) for Volta (sm_70) & Turing (sm_75).
//
// See include/strata/hy4flash_gguf/fused_moe_legacy_v2.hpp for API contract and invariants.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "strata/hy4flash_gguf/fused_moe_legacy_v2.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "../own/act_format.hpp"

namespace strata::hy4_flash::fused_moe_legacy_v2 {
namespace {

namespace iqtab_fmleg {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_fmleg

constexpr int kMaxDevices = 32;
[[maybe_unused]] constexpr int kMagicI2F = 0x4B400000;      // 1.5 * 2^23 = 12582912.0f
[[maybe_unused]] constexpr float kMagicI2FF = 12582912.0f;
constexpr float kActFlush = own::kActFlush;

std::atomic<std::uint64_t> g_group_launches{0};
std::atomic<std::uint64_t> g_sm70_gu_launches{0};
std::atomic<std::uint64_t> g_sm70_down_launches{0};
std::atomic<std::uint64_t> g_sm75_gu_launches{0};
std::atomic<std::uint64_t> g_sm75_down_launches{0};
std::atomic<std::uint64_t> g_fused_scatter_down{0};
std::atomic<std::uint64_t> g_combine_launches{0};
std::atomic<std::uint64_t> g_q3k_folded_launches{0};
std::atomic<std::uint64_t> g_q2k_folded_launches{0};
std::atomic<std::uint64_t> g_bf16_batched_gemms{0};

constexpr std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

// ---------------------------------------------------------------------------------------------------------------
// Format metadata & exact cleanroom block decoders (with 0-ULP Q3_K and Q2_K int8 folding!)

constexpr __host__ __device__ int fm_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

constexpr __host__ __device__ int fm_block_elems(int type) {
    return (type == kTypeQ8_0) ? 32 : 256;
}

// With 0-ULP bit-exact int8 folding for Q3_K (-sc*q in [-128,+124]) and Q2_K (sc*q in [0,45]),
// ONLY IQ2_S requires per-16 scale separation across all 6 supported quant formats!
constexpr __host__ __device__ bool fm_is_k16(int type) {
    return type == kTypeIQ2_S;
}

[[maybe_unused]] constexpr __host__ __device__ bool fm_has_min32(int type) {
    return type == kTypeQ4_K;
}

constexpr __host__ __device__ int fm_grid_bytes(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 256 * 8;   // 2,048 B
        case kTypeIQ2_S:   return 1024 * 8;  // 8,192 B
        default:           return 0;
    }
}

template <int TYPE>
__device__ __forceinline__ const void* fm_grid_src() {
    if constexpr (TYPE == kTypeIQ2_XXS) return iqtab_fmleg::iq2xxs_grid;
    else if constexpr (TYPE == kTypeIQ2_S) return iqtab_fmleg::iq2s_grid;
    else return nullptr;
}

__device__ __forceinline__ std::uint32_t ld16_g(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

__device__ __forceinline__ std::uint32_t ld32_g(const std::uint8_t* p) {
    return ld16_g(p) | (ld16_g(p + 2) << 16);
}

[[maybe_unused]] __device__ __forceinline__ void ld32x2_u16_safe(const std::uint8_t* p,
                                                                 std::uint32_t& out0,
                                                                 std::uint32_t& out1) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);
    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t(3));
    const std::uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
    out0 = __funnelshift_r(w0, w1, sh);
    out1 = __funnelshift_r(w1, w2, sh);
}

[[maybe_unused]] __device__ __forceinline__ void ld32x4_u16_safe(const std::uint8_t* p, std::uint32_t (&out)[4]) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);
    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t(3));
    std::uint32_t w0 = w[0];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint32_t w1 = w[k + 1];
        out[k] = __funnelshift_r(w0, w1, sh);
        w0 = w1;
    }
}

[[maybe_unused]] __device__ __forceinline__ void ld32x8_u16_safe(const std::uint8_t* p, std::uint32_t (&out)[8]) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>((addr & 2u) << 3);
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

// Exact 0-ULP 4-lane Q3_K int8_t fold: maps r = (q + 4) in [0..7] -> signed int8 (-s * q) in [-128, +124].
struct Fold3Params {
    std::uint32_t a, flip, bias;
};

__device__ __forceinline__ Fold3Params make_fold3(int s) {
    const std::uint32_t a    = static_cast<std::uint32_t>(s < 0 ? -s : s);
    const std::uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const std::uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return Fold3Params{a, flip, bias};
}

__device__ __forceinline__ std::uint32_t fold3_apply(std::uint32_t r4, const Fold3Params& fp) {
    return (((r4 ^ fp.flip) * fp.a) + fp.bias) ^ 0x80808080u;
}

// Exact 0-ULP 4-lane Q2_K int8_t fold: lo4 in [0..3], scale in [0..15] -> bytes in [0..45].
__device__ __forceinline__ std::uint32_t fold_q2k_u32(std::uint32_t lo4, std::uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

[[maybe_unused]] __device__ __forceinline__ void prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
#else
    (void) p;
#endif
}

__device__ __forceinline__ float silu_clamped(float g, float u, float clamp_lim) {
    if (clamp_lim > 0.0f) {
        g = g < clamp_lim ? g : clamp_lim;
        u = u < -clamp_lim ? -clamp_lim : (u > clamp_lim ? clamp_lim : u);
    }
    const float h = __fdividef(g, 1.0f + __expf(-g)) * u;
    return isfinite(h) ? h : 0.0f;
}

__device__ __forceinline__ int rule_e_round_clamp(float v) {
    const float r = (v >= 0.0f) ? floorf(v + 0.5f) : -floorf(-v + 0.5f);
    return max(-127, min(127, static_cast<int>(r)));
}

template <int TYPE>
__device__ __forceinline__ void decode_subblock_single(const std::uint8_t* __restrict__ row_ptr,
                                                       int kb,
                                                       const void* __restrict__ sgrid,
                                                       std::uint32_t (&q)[8],
                                                       float& f0, float& f1, float& f2) {
    f0 = 0.0f;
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
    }
}

template <int TYPE>
__device__ __forceinline__ void decode_subblock_pair(const std::uint8_t* __restrict__ row_ptr,
                                                     int kb, int uj, bool valid,
                                                     unsigned shfl_mask,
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
            ld32x8_u16_safe(uj ? (blk + 32 + 32 * n128) : blk, mine);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) mine[k] = 0u;
        }
        std::uint32_t peer[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) peer[k] = __shfl_xor_sync(shfl_mask, mine[k], 1);
        if (valid) {
            int sc0, sc1;
            q3k_scales_pair(blk + 96, ib, sc0, sc1);
            const Fold3Params fp0 = make_fold3(sc0);
            const Fold3Params fp1 = make_fold3(sc1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t hmw = uj ? peer[k] : mine[k];
                const std::uint32_t qsw = uj ? mine[k] : peer[k];
                const std::uint32_t r4 = ((qsw >> sh) & 0x03030303u) | (((hmw >> ib) & 0x01010101u) << 2);
                q[k] = fold3_apply(r4, fp0);
            }
#pragma unroll
            for (int k = 4; k < 8; ++k) {
                const std::uint32_t hmw = uj ? peer[k] : mine[k];
                const std::uint32_t qsw = uj ? mine[k] : peer[k];
                const std::uint32_t r4 = ((qsw >> sh) & 0x03030303u) | (((hmw >> ib) & 0x01010101u) << 2);
                q[k] = fold3_apply(r4, fp1);
            }
            f0 = -h2f_u16(ld16_g(blk + 108));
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
        for (int k = 0; k < 4; ++k) peer4[k] = __shfl_xor_sync(shfl_mask, half4[k], 1);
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
        for (int k = 0; k < 4; ++k) peer4[k] = __shfl_xor_sync(shfl_mask, half4[k], 1);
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
    } else {
        if (valid) {
            decode_subblock_single<TYPE>(row_ptr, kb, sgrid, q, f0, f1, f2);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU-Side Zero-Sync Grouping & Compact LegacyTileDesc Prefix-Sum (3 buckets: BN=64, BN=32, BN=16)

__device__ __forceinline__ int map_slot(const std::int32_t* slot_of, int e, int n_expert, int n_slot) {
    if (slot_of == nullptr) return (static_cast<unsigned>(e) < static_cast<unsigned>(n_slot)) ? e : -1;
    if (static_cast<unsigned>(e) >= static_cast<unsigned>(n_expert)) return -1;
    const int s = slot_of[e];
    return (static_cast<unsigned>(s) < static_cast<unsigned>(n_slot)) ? s : -1;
}

__global__ void __launch_bounds__(256)
group_count_legacy_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int n_expert,
                     const std::int32_t* __restrict__ slot_of, int n_slot, std::int32_t* __restrict__ cnt) {
    extern __shared__ std::int32_t hist[];
    for (int s = static_cast<int>(threadIdx.x); s < n_slot; s += static_cast<int>(blockDim.x)) hist[s] = 0;
    __syncthreads();
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_ent;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int s = map_slot(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) atomicAdd(&hist[s], 1);
    }
    __syncthreads();
    for (int s = static_cast<int>(threadIdx.x); s < n_slot; s += static_cast<int>(blockDim.x)) {
        const std::int32_t h = hist[s];
        if (h > 0) atomicAdd(&cnt[s], h);
    }
}

__device__ __forceinline__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    const int nw = static_cast<int>(blockDim.x) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = (lane < nw) ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + ((w > 0) ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(512)
group_scan_legacy_k(GroupTables tb, int n_slot) {
    __shared__ int sh[32];
    const int e = static_cast<int>(threadIdx.x);
    const int c = (e < n_slot) ? tb.cnt[e] : 0;
    const int n64 = (c > 32) ? ((c + 31) / 64) : 0;
    const int rem = c - n64 * 64;
    const int n32 = (rem > 16 || (n64 > 0 && rem > 0)) ? 1 : 0;
    const int n16 = (n64 == 0 && rem > 0 && rem <= 16) ? 1 : 0;

    int tot_rows = 0, tot_64 = 0, tot_32 = 0, tot_16 = 0;
    const int o   = block_excl_sum(c,   &tot_rows, sh);
    const int t64 = block_excl_sum(n64, &tot_64,   sh);
    const int t32 = block_excl_sum(n32, &tot_32,   sh);
    const int t16 = block_excl_sum(n16, &tot_16,   sh);

    if (e < n_slot) {
        tb.off[e]  = o;
        tb.fill[e] = o;
        tb.ts64[e] = t64;
        tb.ts32[e] = t32;
        tb.ts16[e] = t16;
        for (int i = 0; i < n64; ++i) {
            tb.tiles64[t64 + i] = LegacyTileDesc{e, i * 64};
        }
        if (n32 > 0) {
            tb.tiles32[t32] = LegacyTileDesc{e, n64 * 64};
        }
        if (n16 > 0) {
            tb.tiles16[t16] = LegacyTileDesc{e, n64 * 64};
        }
    }
    if (e == 0) {
        tb.off[n_slot]  = tot_rows;
        tb.ts64[n_slot] = tot_64;
        tb.ts32[n_slot] = tot_32;
        tb.ts16[n_slot] = tot_16;
    }
}

__global__ void __launch_bounds__(32)
group_scan_legacy_large_k(GroupTables tb, int n_slot) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int o = 0, t64 = 0, t32 = 0, t16 = 0;
    for (int e = 0; e < n_slot; ++e) {
        const int c = tb.cnt[e];
        tb.off[e]  = o;
        tb.fill[e] = o;
        tb.ts64[e] = t64;
        tb.ts32[e] = t32;
        tb.ts16[e] = t16;
        int pos = 0;
        while (c - pos > 32) {
            tb.tiles64[t64++] = LegacyTileDesc{e, pos};
            pos += 64;
        }
        const int rem = c - pos;
        if (rem > 16 || (pos > 0 && rem > 0)) {
            tb.tiles32[t32++] = LegacyTileDesc{e, pos};
        } else if (rem > 0) {
            tb.tiles16[t16++] = LegacyTileDesc{e, pos};
        }
        o += c;
    }
    tb.off[n_slot]  = o;
    tb.ts64[n_slot] = t64;
    tb.ts32[n_slot] = t32;
    tb.ts16[n_slot] = t16;
}

__global__ void __launch_bounds__(256)
group_place_legacy_k(const std::int32_t* __restrict__ ids, const float* __restrict__ rw,
                     std::int64_t n_ent, int top_k, int n_expert,
                     const std::int32_t* __restrict__ slot_of, int n_slot, GroupTables tb) {
    extern __shared__ std::int32_t sm[];
    std::int32_t* const sm_cnt = sm;
    std::int32_t* const sm_off = sm + n_slot;
    for (int s = static_cast<int>(threadIdx.x); s < n_slot; s += static_cast<int>(blockDim.x)) sm_cnt[s] = 0;
    __syncthreads();

    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int s = -1;
    int local_idx = 0;
    if (i < n_ent) {
        s = map_slot(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) {
            local_idx = atomicAdd(&sm_cnt[s], 1);
        } else {
            tb.slot[i] = -1;
        }
    }
    __syncthreads();

    for (int ex = static_cast<int>(threadIdx.x); ex < n_slot; ex += static_cast<int>(blockDim.x)) {
        const int c = sm_cnt[ex];
        if (c > 0) sm_off[ex] = atomicAdd(&tb.fill[ex], c);
    }
    __syncthreads();

    if (s >= 0) {
        const int p = sm_off[s] + local_idx;
        tb.slot[i]   = p;
        tb.src[p]    = static_cast<std::int32_t>(i / top_k);
        tb.row_rw[p] = (rw != nullptr) ? rw[i] : 1.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1x Rule-E Token Quantization & Deterministic Combine

__global__ void __launch_bounds__(256)
quant_tokens_rule_e_k(const float* __restrict__ x, std::int64_t n_blocks, own::ActBlock* __restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         b < n_blocks; b += stride) {
        const float rv = x[b * 32 + lane];
        const float v = isfinite(rv) ? rv : 0.0f;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const bool live = (amax >= kActFlush && isfinite(amax));
        const float id = live ? (127.0f / amax) : 0.0f;
        const int q = live ? rule_e_round_clamp(v * id) : 0;
        int sq = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        own::ActBlock* dst = out + b;
        dst->q[lane] = static_cast<std::int8_t>(q);
        if (lane == 0) {
            const float d = live ? (amax / 127.0f) : 0.0f;
            dst->d = d;
            dst->s = d * static_cast<float>(sq);
        }
    }
}

template <bool DM16, bool ACCUM>
__global__ void __launch_bounds__(256)
combine_rows_legacy_k(const void* __restrict__ dm_raw, const std::int32_t* __restrict__ slot,
                      const float* __restrict__ rw, int top_k, int dim4, int n_tok,
                      float* __restrict__ latent) {
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    auto* lat4 = reinterpret_cast<float4*>(latent);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int t  = static_cast<int>(i / dim4);
        const std::int32_t* sl = slot + static_cast<std::int64_t>(t) * top_k;
        const float* w = rw + static_cast<std::int64_t>(t) * top_k;
        float4 acc = ACCUM ? lat4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < top_k; ++j) {
            const std::int32_t r = sl[j];
            if (r < 0) continue;
            const float wj = w[j];
            if constexpr (DM16) {
                const uint2 pk = reinterpret_cast<const uint2*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                const __half2 lo = *reinterpret_cast<const __half2*>(&pk.x);
                const __half2 hi = *reinterpret_cast<const __half2*>(&pk.y);
                const float2 fl = __half22float2(lo);
                const float2 fh = __half22float2(hi);
                acc.x = __fmaf_rn(fl.x, wj, acc.x);
                acc.y = __fmaf_rn(fl.y, wj, acc.y);
                acc.z = __fmaf_rn(fh.x, wj, acc.z);
                acc.w = __fmaf_rn(fh.y, wj, acc.w);
            } else {
                const float4 v = reinterpret_cast<const float4*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                acc.x = __fmaf_rn(v.x, wj, acc.x);
                acc.y = __fmaf_rn(v.y, wj, acc.y);
                acc.z = __fmaf_rn(v.z, wj, acc.z);
                acc.w = __fmaf_rn(v.w, wj, acc.w);
            }
        }
        lat4[i] = acc;
    }
}

__device__ __forceinline__ const std::uint8_t* resolve_gate(const WeightSource& ws, int e) {
    if (ws.gate_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.gate_ptrs[e]);
    if (ws.blob_ptrs != nullptr) {
        const void* b = ws.blob_ptrs[e];
        return b ? (static_cast<const std::uint8_t*>(b) + ws.blob_gate_off) : nullptr;
    }
    return ws.gate_base ? (static_cast<const std::uint8_t*>(ws.gate_base) + static_cast<std::size_t>(e) * ws.gate_stride)
                        : nullptr;
}

__device__ __forceinline__ const std::uint8_t* resolve_up(const WeightSource& ws, int e) {
    if (ws.up_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.up_ptrs[e]);
    if (ws.blob_ptrs != nullptr) {
        const void* b = ws.blob_ptrs[e];
        return b ? (static_cast<const std::uint8_t*>(b) + ws.blob_up_off) : nullptr;
    }
    return ws.up_base ? (static_cast<const std::uint8_t*>(ws.up_base) + static_cast<std::size_t>(e) * ws.up_stride)
                      : nullptr;
}

__device__ __forceinline__ const std::uint8_t* resolve_down(const WeightSource& ws, int e) {
    if (ws.down_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.down_ptrs[e]);
    if (ws.blob_ptrs != nullptr) {
        const void* b = ws.blob_ptrs[e];
        return b ? (static_cast<const std::uint8_t*>(b) + ws.blob_down_off) : nullptr;
    }
    return ws.down_base ? (static_cast<const std::uint8_t*>(ws.down_base) + static_cast<std::size_t>(e) * ws.down_stride)
                        : nullptr;
}

// ---------------------------------------------------------------------------------------------------------------
// PART 1: Turing (sm_75) Fused MoE Kernel — mma.sync.aligned.m8n8k16 + ldmatrix.m8n8.x4 / x2
//
// ALL 3 tile buckets execute 1-pass weight decode (2 * BM == NT!) with 0 spills:
//   - BN = 64: BM=128, WM=64, WN=16, NT=256, NBUF=1 (17.7..29.9 KiB -> 2 CTAs/SM, 2x act reuse, in-reg SwiGLU!)
//   - BN = 32: BM=64,  WM=32, WN=16, NT=128, NBUF=2 (DOUBLE-BUFFERED! 17.5..29.8 KiB -> 2 CTAs/SM, ~60 regs!)
//   - BN = 16: BM=64,  WM=32, WN=8,  NT=128, NBUF=2 (DOUBLE-BUFFERED! 14.9..23.1 KiB -> 3 CTAs/SM, ~48 regs!)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm4_t75(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
}

__device__ __forceinline__ void ldsm2_t75(std::uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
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

constexpr int kT75Wld = 80;
constexpr int kT75Ald = 80;
[[maybe_unused]] constexpr int kT75EpStride = 36;
[[maybe_unused]] constexpr std::size_t kT75EpWarpBytes = 8u * kT75EpStride * sizeof(float);  // 1,152 B/warp

template <int WT_G, int WT_U, bool GU, int BM, int BN, int NBUF>
struct T75FusedSmem {
    static constexpr bool MIXED   = GU && (WT_G != WT_U);
    static constexpr bool ANY_Q2K = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);
    using WsT = typename std::conditional<ANY_Q2K, float4, float2>::type;
    static constexpr std::size_t off_wt    = 0;
    static constexpr std::size_t sz_wt     = static_cast<std::size_t>(NBUF) * BM * kT75Wld;
    static constexpr std::size_t off_ws    = (off_wt + sz_wt + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_ws     = static_cast<std::size_t>(NBUF) * BM * 2u * sizeof(WsT);
    static constexpr std::size_t off_sa    = (off_ws + sz_ws + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_sa     = static_cast<std::size_t>(NBUF) * BN * kT75Ald;
    static constexpr std::size_t off_srow  = (off_sa + sz_sa + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_srow   = static_cast<std::size_t>(BN) * sizeof(std::int32_t);
    static constexpr std::size_t off_gridg = (off_srow + sz_srow + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_gridg  = static_cast<std::size_t>(fm_grid_bytes(WT_G));
    static constexpr std::size_t off_gridu = (off_gridg + sz_gridg + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_gridu  = MIXED ? static_cast<std::size_t>(fm_grid_bytes(WT_U)) : 0u;
    static constexpr std::size_t bytes     = (off_gridu + sz_gridu + 15u) & ~std::size_t(15);
};

template <int WT_G, int WT_U, bool GU, int BM, int BN, int WM, int WN, int NBUF, int MIN_CTA>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, MIN_CTA)
fused_moe_sm75_k(WeightSource ws_src, GroupTables tb,
                 const std::int32_t* __restrict__ ts_arr,
                 const LegacyTileDesc* __restrict__ tiles_arr,
                 int e0, int e1, int dim, int hidden,
                 std::size_t g_row_bytes, std::size_t u_row_bytes, std::size_t d_row_bytes,
                 const std::uint8_t* __restrict__ act_in,
                 own::ActBlock* __restrict__ ha_out,
                 void* __restrict__ dm_out,
                 float* __restrict__ latent_out,
                 float swiglu_clamp, int fused_scatter, int dm16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool MIXED   = GU && (WT_G != WT_U);
    constexpr bool K16_G   = fm_is_k16(WT_G);
    constexpr bool K16_U   = fm_is_k16(WT_U);
    constexpr bool ANY_Q2K = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);
    constexpr bool ANY_MIN = fm_has_min32(WT_G) || (MIXED && fm_has_min32(WT_U));
    constexpr int WM_WARPS = BM / WM;        // 2
    constexpr int WN_WARPS = BN / WN;        // 4 or 2
    constexpr int NT       = WM_WARPS * WN_WARPS * 32;
    constexpr int NW       = NT / 32;
    constexpr int MI       = WM / 16;        // 4 (BM=128) or 2 (BM=64)
    constexpr int NI       = WN / 8;         // 2 (WN=16) or 1 (WN=8)
    constexpr int FEAT_TILE = BM / 2;        // 64 (BM=128) or 32 (BM=64)
    using SM = T75FusedSmem<WT_G, WT_U, GU, BM, BN, NBUF>;
    using WsT = typename SM::WsT;
    static_assert(2 * BM == NT, "T75 1-pass weight decode invariant (2*BM == NT)");
    static_assert(SM::bytes <= 32768u, "T75 fused SMEM must stay <= 32 KiB for >=2 CTAs/SM");
    static_assert(NI == 1 || NI == 2, "T75 NI must be 1 or 2");

    const int rows_k = GU ? dim : hidden;
    const int rows_n = GU ? (2 * hidden) : dim;
    const int nfb    = (rows_n + BM - 1) / BM;
    const int t0     = ts_arr[e0];
    const int nwork  = (ts_arr[e1] - t0) * nfb;
    if (nwork <= 0) return;

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint8_t* const wt      = smem_raw + SM::off_wt;
    WsT* const          ws      = reinterpret_cast<WsT*>(smem_raw + SM::off_ws);
    std::uint8_t* const sA      = smem_raw + SM::off_sa;
    std::int32_t* const srow    = reinterpret_cast<std::int32_t*>(smem_raw + SM::off_srow);
    std::uint8_t* const sgrid_g = smem_raw + SM::off_gridg;
    std::uint8_t* const sgrid_u = smem_raw + SM::off_gridu;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int wm   = warp % WM_WARPS;
    const int wn   = warp / WM_WARPS;
    const int lm   = lane >> 3;
    const int l8   = lane & 7;
    const int a_off = (wm * WM + 8 * (lm & 1) + l8) * kT75Wld + 16 * (lm >> 1);
    const int b_off = (NI == 2)
        ? ((wn * WN + 8 * (lm >> 1) + l8) * kT75Ald + 16 * (lm & 1))
        : ((wn * WN + l8) * kT75Ald + 16 * (lm & 1));
    const unsigned shfl_mask = MIXED ? ((lane & 16) ? 0xFFFF0000u : 0x0000FFFFu) : 0xFFFFFFFFu;
    const int ur = tid >> 1;
    const int uj = tid & 1;

    if constexpr (SM::sz_gridg > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fm_grid_src<WT_G>());
        auto* gd = reinterpret_cast<std::uint32_t*>(sgrid_g);
        for (int i = tid; i < static_cast<int>(SM::sz_gridg / 4); i += NT) gd[i] = gs[i];
    }
    if constexpr (SM::sz_gridu > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fm_grid_src<WT_U>());
        auto* gd = reinterpret_cast<std::uint32_t*>(sgrid_u);
        for (int i = tid; i < static_cast<int>(SM::sz_gridu / 4); i += NT) gd[i] = gs[i];
    }
    __syncthreads();

    const int kb_total = rows_k / 32;
    const int nstages  = (kb_total + 1) >> 1;
    const std::int64_t act_row_bytes = static_cast<std::int64_t>(kb_total) * 40;
    const int n_hblks = hidden / 32;

    for (int work = static_cast<int>(blockIdx.x); work < nwork; work += static_cast<int>(gridDim.x)) {
        const LegacyTileDesc td = tiles_arr[t0 + work / nfb];
        const int fb    = work % nfb;
        const int z     = td.z;
        const int row0  = tb.off[z] + td.tok0;
        const int nrows = min(BN, tb.off[z + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* const g_base = GU ? resolve_gate(ws_src, z) : nullptr;
        const std::uint8_t* const u_base = GU ? resolve_up(ws_src, z)   : nullptr;
        const std::uint8_t* const d_base = GU ? nullptr : resolve_down(ws_src, z);

        if constexpr (GU) {
            if (g_base == nullptr || u_base == nullptr) {
                constexpr int kBlksPerTile = FEAT_TILE / 32;  // 2 for BM=128, 1 for BM=64
                for (int idx = tid; idx < nrows * kBlksPerTile; idx += NT) {
                    const int tk = (kBlksPerTile == 2) ? (idx >> 1) : idx;
                    const int b_loc = (kBlksPerTile == 2) ? (idx & 1) : 0;
                    own::ActBlock* dst = ha_out + static_cast<std::size_t>(row0 + tk) * n_hblks +
                                         (kBlksPerTile * fb + b_loc);
                    dst->d = 0.0f;
                    dst->s = 0.0f;
                    uint2* q2 = reinterpret_cast<uint2*>(dst->q);
                    q2[0] = make_uint2(0, 0); q2[1] = make_uint2(0, 0);
                    q2[2] = make_uint2(0, 0); q2[3] = make_uint2(0, 0);
                }
                __syncthreads();
                continue;
            }
        } else {
            if (d_base == nullptr) {
                if (!fused_scatter && dm_out != nullptr) {
                    const int j0 = fb * BM;
                    for (int idx = tid; idx < nrows * BM; idx += NT) {
                        const int tk = idx / BM;
                        const int jl = idx - tk * BM;
                        if (j0 + jl < dim) {
                            if (dm16) {
                                reinterpret_cast<std::uint16_t*>(dm_out)[static_cast<std::size_t>(row0 + tk) * dim + j0 + jl] = 0u;
                            } else {
                                reinterpret_cast<float*>(dm_out)[static_cast<std::size_t>(row0 + tk) * dim + j0 + jl] = 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }

        if (tid < BN) {
            srow[tid] = (tid < nrows) ? (GU ? tb.src[row0 + tid] : (row0 + tid)) : -1;
        }
        __syncthreads();

        const int j0 = fb * BM;
        const std::uint8_t* w_row_ptr = nullptr;
        bool w_valid = false;
        bool w_is_up = false;
        if constexpr (GU) {
            const int feat = fb * FEAT_TILE + 8 * (ur >> 4) + (ur & 7);
            w_is_up = ((ur & 8) != 0);
            w_valid = (feat < hidden);
            w_row_ptr = w_valid
                ? (w_is_up ? (u_base + static_cast<std::size_t>(feat) * u_row_bytes)
                           : (g_base + static_cast<std::size_t>(feat) * g_row_bytes))
                : nullptr;
        } else {
            w_valid = (j0 + ur < dim);
            w_row_ptr = w_valid ? (d_base + static_cast<std::size_t>(j0 + ur) * d_row_bytes) : nullptr;
        }

        const int my_bs = (MIXED && w_is_up) ? fm_block_bytes(WT_U) : fm_block_bytes(WT_G);
        const int my_sb_b = ((MIXED && w_is_up) ? (WT_U == kTypeQ8_0) : (WT_G == kTypeQ8_0)) ? (8 * 34) : my_bs;
        if (w_valid) {
            prefetch_l2(w_row_ptr + (uj ? my_sb_b - 1 : 0));
            if (kb_total > 8) prefetch_l2(w_row_ptr + my_sb_b + (uj ? my_sb_b - 1 : 0));
        }

        auto load_stage = [&](int s, int buf) {
            const int kb = 2 * s + uj;
            std::uint32_t q[8];
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
            const bool valid = w_valid && (kb < kb_total);
            if constexpr (MIXED) {
                if (w_is_up) decode_subblock_pair<WT_U>(w_row_ptr, kb, uj, valid, shfl_mask, sgrid_u, q, f0, f1, f2);
                else         decode_subblock_pair<WT_G>(w_row_ptr, kb, uj, valid, shfl_mask, sgrid_g, q, f0, f1, f2);
            } else {
                decode_subblock_pair<WT_G>(w_row_ptr, kb, uj, valid, 0xFFFFFFFFu, sgrid_g, q, f0, f1, f2);
            }
            uint4* dst_w = reinterpret_cast<uint4*>(wt + (static_cast<std::size_t>(buf) * BM + ur) * kT75Wld + 32 * uj);
            dst_w[0] = make_uint4(q[0], q[1], q[2], q[3]);
            dst_w[1] = make_uint4(q[4], q[5], q[6], q[7]);
            WsT* dst_s = ws + (static_cast<std::size_t>(buf) * BM + ur) * 2 + uj;
            if constexpr (ANY_Q2K) *dst_s = make_float4(f0, f1, f2, 0.0f);
            else                   *dst_s = make_float2(f0, f1);

            std::uint8_t* const sa_buf = sA + static_cast<std::size_t>(buf) * BN * kT75Ald;
            if (tid < 2 * BN) {
                const int tk = tid >> 1;
                const int h  = tid & 1;
                const int sr = srow[tk];
                const int kba = 2 * s + h;
                uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
                float da = 0.0f;
                [[maybe_unused]] float sa_v = 0.0f;
                if (sr >= 0 && kba < kb_total) {
                    const std::uint8_t* ap = act_in + static_cast<std::int64_t>(sr) * act_row_bytes +
                                             static_cast<std::int64_t>(kba) * 40;
                    const float* apf = reinterpret_cast<const float*>(ap);
                    da = apf[0];
                    if constexpr (ANY_MIN) sa_v = apf[1];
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
                if constexpr (ANY_MIN) df_dst[2 + h] = sa_v;
            }
        };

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
        const bool n1_active   = (NI == 2) && (wn * WN + 8 < nrows);

        for (int s = 0; s < nstages; ++s) {
            const int cur = (NBUF == 2) ? (s & 1) : 0;
            if constexpr (NBUF == 1) {
                load_stage(s, 0);
                __syncthreads();
            }

            if (w_valid && (s & 3) == 0) {
                const int next_sb = (s >> 2) + 2;
                if (next_sb * 8 < kb_total) {
                    prefetch_l2(w_row_ptr + static_cast<std::size_t>(next_sb) * my_sb_b + (uj ? my_sb_b - 1 : 0));
                }
            }

            if (warp_active) {
                const std::uint8_t* const W = wt + static_cast<std::size_t>(cur) * BM * kT75Wld;
                const WsT* const          S = ws + static_cast<std::size_t>(cur) * BM * 2;
                const std::uint8_t* const A = sA + static_cast<std::size_t>(cur) * BN * kT75Ald;

#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    float dxh[NI][2];
                    [[maybe_unused]] float sxh[NI][2];
#pragma unroll
                    for (int n = 0; n < NI; ++n) {
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int tk = wn * WN + 8 * n + 2 * tig + cc;
                            const float* af = reinterpret_cast<const float*>(A + tk * kT75Ald + 64);
                            dxh[n][cc] = af[h];
                            if constexpr (ANY_MIN) sxh[n][cc] = af[2 + h];
                        }
                    }

                    std::uint32_t bq[2 * NI];
                    if constexpr (NI == 2) ldsm4_t75(bq, A + b_off + 32 * h);
                    else                   ldsm2_t75(bq, A + b_off + 32 * h);

                    [[maybe_unused]] float q2_s0[NI][2], q2_s1[NI][2];
                    if constexpr (ANY_Q2K) {
#pragma unroll
                        for (int n = 0; n < NI; ++n) {
                            int t0_s = __dp4a(static_cast<int>(bq[2 * n]), 0x01010101, 0);
                            int t1_s = __dp4a(static_cast<int>(bq[2 * n + 1]), 0x01010101, 0);
                            t0_s += __shfl_xor_sync(0xffffffffu, t0_s, 1);
                            t0_s += __shfl_xor_sync(0xffffffffu, t0_s, 2);
                            t1_s += __shfl_xor_sync(0xffffffffu, t1_s, 1);
                            t1_s += __shfl_xor_sync(0xffffffffu, t1_s, 2);
                            q2_s0[n][0] = static_cast<float>(__shfl_sync(0xffffffffu, t0_s, 8 * tig)) * dxh[n][0];
                            q2_s0[n][1] = static_cast<float>(__shfl_sync(0xffffffffu, t0_s, 8 * tig + 4)) * dxh[n][1];
                            q2_s1[n][0] = static_cast<float>(__shfl_sync(0xffffffffu, t1_s, 8 * tig)) * dxh[n][0];
                            q2_s1[n][1] = static_cast<float>(__shfl_sync(0xffffffffu, t1_s, 8 * tig + 4)) * dxh[n][1];
                        }
                    }

#pragma unroll
                    for (int im = 0; im < MI; ++im) {
                        std::uint32_t a[4];
                        ldsm4_t75(a, W + a_off + 16 * im * kT75Wld + 32 * h);
                        const WsT swa = S[(wm * WM + 16 * im + g) * 2 + h];
                        const WsT swb = S[(wm * WM + 16 * im + 8 + g) * 2 + h];

#pragma unroll
                        for (int n = 0; n < NI; ++n) {
                            if constexpr (NI == 2) {
                                if (n == 1 && !n1_active) break;
                            }
                            if constexpr (!MIXED) {
                                if constexpr (K16_G) {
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
                                } else if constexpr (WT_G == kTypeQ2_K) {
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
                                        if constexpr (fm_has_min32(WT_G)) {
                                            const float w_mn = (q < 2) ? swa.y : swb.y;
                                            acc[im][n][q] = fmaf(-w_mn, sxh[n][cc], acc[im][n][q]);
                                        }
                                    }
                                }
                            } else {
                                if constexpr (K16_G || K16_U) {
                                    int d0[4], d1[4];
                                    mma16_t75(d0, a[0], a[1], bq[2 * n]);
                                    mma16_t75(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        if (q < 2) {
                                            if constexpr (K16_G) {
                                                const float v = fmaf(swa.y, dotf_t75(d1[q]), swa.x * dotf_t75(d0[q]));
                                                acc[im][n][q] = fmaf(dxh[n][cc], v, acc[im][n][q]);
                                            } else if constexpr (WT_G == kTypeQ2_K) {
                                                const float df = dotf_t75(d0[q]) + dotf_t75(d1[q]);
                                                float r = fmaf(swa.x * dxh[n][cc], df, acc[im][n][q]);
                                                r = fmaf(-swa.y, q2_s0[n][cc], r);
                                                r = fmaf(-swa.z, q2_s1[n][cc], r);
                                                acc[im][n][q] = r;
                                            } else {
                                                const float df = dotf_t75(d0[q]) + dotf_t75(d1[q]);
                                                acc[im][n][q] = fmaf(swa.x * dxh[n][cc], df, acc[im][n][q]);
                                            }
                                        } else {
                                            if constexpr (K16_U) {
                                                const float v = fmaf(swb.y, dotf_t75(d1[q]), swb.x * dotf_t75(d0[q]));
                                                acc[im][n][q] = fmaf(dxh[n][cc], v, acc[im][n][q]);
                                            } else if constexpr (WT_U == kTypeQ2_K) {
                                                const float df = dotf_t75(d0[q]) + dotf_t75(d1[q]);
                                                float r = fmaf(swb.x * dxh[n][cc], df, acc[im][n][q]);
                                                r = fmaf(-swb.y, q2_s0[n][cc], r);
                                                r = fmaf(-swb.z, q2_s1[n][cc], r);
                                                acc[im][n][q] = r;
                                            } else {
                                                const float df = dotf_t75(d0[q]) + dotf_t75(d1[q]);
                                                acc[im][n][q] = fmaf(swb.x * dxh[n][cc], df, acc[im][n][q]);
                                            }
                                        }
                                    }
                                } else {
                                    int d[4];
                                    mma32_t75(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        if (q < 2) {
                                            if constexpr (WT_G == kTypeQ2_K) {
                                                float r = fmaf(swa.x * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                                r = fmaf(-swa.y, q2_s0[n][cc], r);
                                                r = fmaf(-swa.z, q2_s1[n][cc], r);
                                                acc[im][n][q] = r;
                                            } else {
                                                acc[im][n][q] = fmaf(swa.x * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                            }
                                        } else {
                                            if constexpr (WT_U == kTypeQ2_K) {
                                                float r = fmaf(swb.x * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                                r = fmaf(-swb.y, q2_s0[n][cc], r);
                                                r = fmaf(-swb.z, q2_s1[n][cc], r);
                                                acc[im][n][q] = r;
                                            } else {
                                                acc[im][n][q] = fmaf(swb.x * dxh[n][cc], dotf_t75(d[q]), acc[im][n][q]);
                                            }
                                        }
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

        // ---- Epilogue ----
        if constexpr (GU) {
            if constexpr (MI == 4) {
                // BM=128 (WM=64 -> 32 features/warp): 100% in-register SwiGLU + Rule-E ActBlock!
                if (warp_active) {
                    const int blk_idx = 2 * fb + wm;
                    if (blk_idx < n_hblks) {
#pragma unroll
                        for (int n = 0; n < NI; ++n) {
                            if constexpr (NI == 2) {
                                if (n == 1 && !n1_active) break;
                            }
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                float hv[4];
                                float am = 0.0f;
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    hv[im] = silu_clamped(acc[im][n][c], acc[im][n][2 + c], swiglu_clamp);
                                    am = fmaxf(am, fabsf(hv[im]));
                                }
#pragma unroll
                                for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                                const bool live = (am >= kActFlush && isfinite(am));
                                const float inv = live ? (127.0f / am) : 0.0f;
                                int code[4];
                                int cs = 0;
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    code[im] = live ? rule_e_round_clamp(hv[im] * inv) : 0;
                                    cs += code[im];
                                }
#pragma unroll
                                for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
                                const int tk = wn * WN + 8 * n + 2 * tig + c;
                                if (tk < nrows) {
                                    own::ActBlock* dst = ha_out + static_cast<std::size_t>(row0 + tk) * n_hblks + blk_idx;
#pragma unroll
                                    for (int im = 0; im < 4; ++im) dst->q[8 * im + g] = static_cast<std::int8_t>(code[im]);
                                    if (g == 0) {
                                        const float d = live ? (am / 127.0f) : 0.0f;
                                        dst->d = d;
                                        dst->s = d * static_cast<float>(cs);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                // BM=64 (WM=32 -> 16 features/warp): stage 32 SwiGLU floats/token into aliased wt SMEM (<= 4.2 KiB).
                constexpr int kHLd = 33;
                float* const s_h = reinterpret_cast<float*>(smem_raw);
                if (warp_active) {
#pragma unroll
                    for (int n = 0; n < NI; ++n) {
                        if constexpr (NI == 2) {
                            if (n == 1 && !n1_active) break;
                        }
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int tk = wn * WN + 8 * n + 2 * tig + c;
                            if (tk < nrows) {
#pragma unroll
                                for (int im = 0; im < MI; ++im) {
                                    s_h[tk * kHLd + 16 * wm + 8 * im + g] =
                                        silu_clamped(acc[im][n][c], acc[im][n][2 + c], swiglu_clamp);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                if (fb < n_hblks) {
                    for (int tk = warp; tk < nrows; tk += NW) {
                        const float hv = s_h[tk * kHLd + lane];
                        float am = fabsf(hv);
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                        const bool live = (am >= kActFlush && isfinite(am));
                        const float inv = live ? (127.0f / am) : 0.0f;
                        const int q = live ? rule_e_round_clamp(hv * inv) : 0;
                        int sq = q;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                        own::ActBlock* dst = ha_out + static_cast<std::size_t>(row0 + tk) * n_hblks + fb;
                        dst->q[lane] = static_cast<std::int8_t>(q);
                        if (lane == 0) {
                            const float d = live ? (am / 127.0f) : 0.0f;
                            dst->d = d;
                            dst->s = d * static_cast<float>(sq);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Down-proj epilogue: transpose into aliased wt SMEM (1,152 B/warp <= sz_wt = 10,240 B).
            if (warp_active) {
                float* const ep = reinterpret_cast<float*>(smem_raw + static_cast<std::size_t>(warp) * kT75EpWarpBytes);
                const int c_lane = lane & 7;
                const int r_off  = lane >> 3;
#pragma unroll
                for (int n = 0; n < NI; ++n) {
                    if constexpr (NI == 2) {
                        if (n == 1 && !n1_active) break;
                    }
                    const int tk_base = wn * WN + 8 * n;
#pragma unroll
                    for (int p32 = 0; p32 < MI; p32 += 2) {
#pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int lr = 2 * tig + (q & 1);
                                const int lc = 16 * ii + 8 * (q >> 1) + g;
                                ep[lr * kT75EpStride + lc] = acc[p32 + ii][n][q];
                            }
                        }
                        __syncwarp();
                        const int j_base = j0 + wm * WM + 16 * p32;
                        if (fused_scatter) {
                            if (j_base + lane < dim) {
#pragma unroll
                                for (int lr = 0; lr < 8; ++lr) {
                                    const int tk = tk_base + lr;
                                    if (tk < nrows) {
                                        const int r = row0 + tk;
                                        const int tok = tb.src[r];
                                        const float wr = tb.row_rw[r];
                                        atomicAdd(latent_out + static_cast<std::size_t>(tok) * dim + j_base + lane,
                                                  ep[lr * kT75EpStride + lane] * wr);
                                    }
                                }
                            }
                        } else if (j_base + 32 <= dim) {
#pragma unroll
                            for (int rh = 0; rh < 2; ++rh) {
                                const int lr = r_off + 4 * rh;
                                if (tk_base + lr < nrows) {
                                    const int r = row0 + tk_base + lr;
                                    const float4 v4 = *reinterpret_cast<const float4*>(ep + lr * kT75EpStride + 4 * c_lane);
                                    if (dm16) {
                                        const __half2 lo = __floats2half2_rn(fminf(fmaxf(v4.x, -65504.0f), 65504.0f),
                                                                             fminf(fmaxf(v4.y, -65504.0f), 65504.0f));
                                        const __half2 hi = __floats2half2_rn(fminf(fmaxf(v4.z, -65504.0f), 65504.0f),
                                                                             fminf(fmaxf(v4.w, -65504.0f), 65504.0f));
                                        const uint2 pk = make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                                                                    *reinterpret_cast<const std::uint32_t*>(&hi));
                                        *reinterpret_cast<uint2*>(reinterpret_cast<std::uint16_t*>(dm_out) +
                                                                  static_cast<std::size_t>(r) * dim + j_base + 4 * c_lane) = pk;
                                    } else {
                                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(dm_out) +
                                                                   static_cast<std::size_t>(r) * dim + j_base + 4 * c_lane) = v4;
                                    }
                                }
                            }
                        } else {
                            for (int idx = lane; idx < 8 * 32; idx += 32) {
                                const int lr = idx >> 5;
                                const int lc = idx & 31;
                                if (tk_base + lr < nrows && j_base + lc < dim) {
                                    const int r = row0 + tk_base + lr;
                                    const float v = ep[lr * kT75EpStride + lc];
                                    if (dm16) {
                                        const __half h = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                                        reinterpret_cast<std::uint16_t*>(dm_out)[static_cast<std::size_t>(r) * dim + j_base + lc] =
                                            __half_as_ushort(h);
                                    } else {
                                        reinterpret_cast<float*>(dm_out)[static_cast<std::size_t>(r) * dim + j_base + lc] = v;
                                    }
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) ws_src; (void) tb; (void) ts_arr; (void) tiles_arr;
    (void) e0; (void) e1; (void) dim; (void) hidden;
    (void) g_row_bytes; (void) u_row_bytes; (void) d_row_bytes;
    (void) act_in; (void) ha_out; (void) dm_out; (void) latent_out;
    (void) swiglu_clamp; (void) fused_scatter; (void) dm16;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 2: Volta (sm_70) Fused MoE Kernel — exact integer-in-FP16 mma.sync.aligned.m8n8k4 (96 KiB SMEM!)
//
// ALL 3 tile buckets use NT = 256 (8 warps -> 1-pass weight decode + 512 threads/SM @ 2 CTAs/SM!) + prefetch_l2:
//   - BN = 64: NT=256, J_ITERS=2, K_SPLIT=1 (37..47 KiB -> 2 CTAs/SM in Volta 96 KiB SMEM!)
//   - BN = 32: NT=256, J_ITERS=1, K_SPLIT=1 (28..38 KiB -> 2 CTAs/SM, 8 acc regs!)
//   - BN = 16: NT=256, J_ITERS=1, K_SPLIT=2 (24..34 KiB -> 2 CTAs/SM, 8 acc regs, 2x parallel K!)

constexpr int kV70Bm  = 64;
constexpr int kV70Ldh = 132;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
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
            int sc0, sc1;
            q3k_scales_pair(blk + 96, ib, sc0, sc1);
            const Fold3Params fp0 = make_fold3(sc0);
            const Fold3Params fp1 = make_fold3(sc1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t r4 = ((qsw[k] >> sh) & 0x03030303u) | (((hmw[k] >> ib) & 0x01010101u) << 2);
                q[k] = fold3_apply(r4, fp0);
            }
#pragma unroll
            for (int k = 4; k < 8; ++k) {
                const std::uint32_t r4 = ((qsw[k] >> sh) & 0x03030303u) | (((hmw[k] >> ib) & 0x01010101u) << 2);
                q[k] = fold3_apply(r4, fp1);
            }
            f0 = -h2f_u16(ld16_g(blk + 108));
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        decode_subblock_pair<kTypeQ4_K>(row_ptr, kb, wp & 1, valid, 0xFFFFFFFFu, sgrid, q, f0, f1, f2);
    } else {
        if (valid) {
            decode_subblock_single<TYPE>(row_ptr, kb, sgrid, q, f0, f1, f2);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0u;
        }
    }
}

__device__ __forceinline__ uint2 i8_to_h2x2(std::uint32_t w) {
    const std::uint32_t c = w ^ 0x80808080u;
    const std::uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140u);
    const std::uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362u);
    const std::uint32_t m_bits = 0x64806480u;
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

template <int TYPE, int J_ITERS, typename WfT, typename AfT>
__device__ __forceinline__ void v70_accum_subblock(
    float (&acc)[J_ITERS][8], const __half* a_row, const __half* b_col0, const __half* b_col1,
    const WfT* s_wf, const AfT (&afv)[J_ITERS][4], int blk, int r0, int gg, int hh, bool j1_active) {
    if constexpr (fm_is_k16(TYPE)) {
#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            float p0[J_ITERS][8];
#pragma unroll
            for (int j = 0; j < J_ITERS; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) p0[j][i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k = 32 * blk + 16 * half_idx + 4 * kk;
                const uint2 a = *reinterpret_cast<const uint2*>(a_row + k);
                const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
                mma884_v70(p0[0], a, b0);
                if constexpr (J_ITERS == 2) {
                    if (j1_active) {
                        const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                        mma884_v70(p0[1], a, b1);
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                const WfT wf = s_wf[row * 4 + blk];
                const float w_sc = (half_idx == 0) ? wf.x : wf.y;
#pragma unroll
                for (int j = 0; j < J_ITERS; ++j) {
                    if constexpr (J_ITERS == 2) {
                        if (j == 1 && !j1_active) break;
                    }
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                        float da_val;
                        if constexpr (std::is_same<AfT, float>::value) da_val = afv[j][cc];
                        else da_val = afv[j][cc].x;
                        acc[j][i] = fmaf(p0[j][i], w_sc * da_val, acc[j][i]);
                    }
                }
            }
        }
    } else {
        float p0[J_ITERS][8];
#pragma unroll
        for (int j = 0; j < J_ITERS; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) p0[j][i] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k = 32 * blk + 4 * kk;
            const uint2 a = *reinterpret_cast<const uint2*>(a_row + k);
            const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
            mma884_v70(p0[0], a, b0);
            if constexpr (J_ITERS == 2) {
                if (j1_active) {
                    const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                    mma884_v70(p0[1], a, b1);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
            const WfT wf = s_wf[row * 4 + blk];
#pragma unroll
            for (int j = 0; j < J_ITERS; ++j) {
                if constexpr (J_ITERS == 2) {
                    if (j == 1 && !j1_active) break;
                }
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
                        float da_val;
                        if constexpr (std::is_same<AfT, float>::value) da_val = afv[j][cc];
                        else da_val = afv[j][cc].x;
                        acc[j][i] = fmaf(p0[j][i], wf.x * da_val, acc[j][i]);
                    }
                }
            }
        }
    }
}
#endif

template <int WT_G, int WT_U, bool GU, int BN>
struct V70FusedSmem {
    static constexpr bool MIXED   = GU && (WT_G != WT_U);
    static constexpr bool ANY_Q2K = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);
    static constexpr bool ANY_Q4K = (WT_G == kTypeQ4_K) || (MIXED && WT_U == kTypeQ4_K);
    using WfT = typename std::conditional<ANY_Q2K, float3, float2>::type;
    using AfT = typename std::conditional<ANY_Q2K, float3,
                typename std::conditional<ANY_Q4K, float2, float>::type>::type;
    static constexpr std::size_t off_sw    = 0;
    static constexpr std::size_t sz_sw     = static_cast<std::size_t>(kV70Bm) * kV70Ldh * sizeof(__half);
    static constexpr std::size_t off_sa    = (off_sw + sz_sw + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_sa     = static_cast<std::size_t>(BN) * kV70Ldh * sizeof(__half);
    static constexpr std::size_t off_wf    = (off_sa + sz_sa + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_wf     = static_cast<std::size_t>(kV70Bm) * 4u * sizeof(WfT);
    static constexpr std::size_t off_af    = (off_wf + sz_wf + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_af     = static_cast<std::size_t>(BN) * 4u * sizeof(AfT);
    static constexpr std::size_t off_srow  = (off_af + sz_af + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_srow   = static_cast<std::size_t>(BN) * sizeof(std::int32_t);
    static constexpr std::size_t off_gridg = (off_srow + sz_srow + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_gridg  = static_cast<std::size_t>(fm_grid_bytes(WT_G));
    static constexpr std::size_t off_gridu = (off_gridg + sz_gridg + 15u) & ~std::size_t(15);
    static constexpr std::size_t sz_gridu  = MIXED ? static_cast<std::size_t>(fm_grid_bytes(WT_U)) : 0u;
    static constexpr std::size_t bytes     = (off_gridu + sz_gridu + 15u) & ~std::size_t(15);
};

template <int WT_G, int WT_U, bool GU, int BN, int J_ITERS, int K_SPLIT>
__global__ void __launch_bounds__(256, 2)
fused_moe_sm70_k(WeightSource ws_src, GroupTables tb,
                 const std::int32_t* __restrict__ ts_arr,
                 const LegacyTileDesc* __restrict__ tiles_arr,
                 int e0, int e1, int dim, int hidden,
                 std::size_t g_row_bytes, std::size_t u_row_bytes, std::size_t d_row_bytes,
                 const std::uint8_t* __restrict__ act_in,
                 own::ActBlock* __restrict__ ha_out,
                 void* __restrict__ dm_out,
                 float* __restrict__ latent_out,
                 float swiglu_clamp, int fused_scatter, int dm16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    constexpr int NT = 256;
    constexpr int NW = 8;
    constexpr bool MIXED   = GU && (WT_G != WT_U);
    constexpr bool ANY_Q2K = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);
    constexpr bool ANY_Q4K = (WT_G == kTypeQ4_K) || (MIXED && WT_U == kTypeQ4_K);
    using SM  = V70FusedSmem<WT_G, WT_U, GU, BN>;
    using WfT = typename SM::WfT;
    using AfT = typename SM::AfT;
    static_assert(SM::bytes <= 49152u, "V70 fused SMEM must fit 2 CTAs/SM in 96 KiB SMEM");
    static_assert((BN == 64 && J_ITERS == 2 && K_SPLIT == 1) ||
                  (BN == 32 && J_ITERS == 1 && K_SPLIT == 1) ||
                  (BN == 16 && J_ITERS == 1 && K_SPLIT == 2), "V70 fused tile invariants");

    const int rows_k = GU ? dim : hidden;
    const int rows_n = GU ? (2 * hidden) : dim;
    const int nfb    = (rows_n + kV70Bm - 1) / kV70Bm;
    const int t0     = ts_arr[e0];
    const int nwork  = (ts_arr[e1] - t0) * nfb;
    if (nwork <= 0) return;

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    __half* const       s_w     = reinterpret_cast<__half*>(smem_raw + SM::off_sw);
    __half* const       s_a     = reinterpret_cast<__half*>(smem_raw + SM::off_sa);
    WfT* const          s_wf    = reinterpret_cast<WfT*>(smem_raw + SM::off_wf);
    AfT* const          s_af    = reinterpret_cast<AfT*>(smem_raw + SM::off_af);
    std::int32_t* const srow    = reinterpret_cast<std::int32_t*>(smem_raw + SM::off_srow);
    std::uint8_t* const sgrid_g = smem_raw + SM::off_gridg;
    std::uint8_t* const sgrid_u = smem_raw + SM::off_gridu;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane & 15) >> 2;
    const int tl   = (lane & 3) + 4 * (lane >> 4);
    const int gg   = lane & 3;
    const int hh   = lane >> 4;
    const int r0   = 16 * (warp & 3) + 8 * (qp & 1);
    const int c_warp_base = (K_SPLIT == 2) ? 0 : ((BN == 64 ? 32 : 16) * (warp >> 2));
    const int c0   = c_warp_base + 8 * (qp >> 1);
    const __half* const a_row  = s_w + (r0 + tl) * kV70Ldh;
    const __half* const b_col0 = s_a + (c0 + tl) * kV70Ldh;
    const __half* const b_col1 = (J_ITERS == 2) ? (b_col0 + 16 * kV70Ldh) : b_col0;

    if constexpr (SM::sz_gridg > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fm_grid_src<WT_G>());
        auto* gd = reinterpret_cast<std::uint32_t*>(sgrid_g);
        for (int i = tid; i < static_cast<int>(SM::sz_gridg / 4); i += NT) gd[i] = gs[i];
    }
    if constexpr (SM::sz_gridu > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fm_grid_src<WT_U>());
        auto* gd = reinterpret_cast<std::uint32_t*>(sgrid_u);
        for (int i = tid; i < static_cast<int>(SM::sz_gridu / 4); i += NT) gd[i] = gs[i];
    }
    __syncthreads();

    const int kb_total = rows_k / 32;
    const int nstages  = (kb_total + 3) >> 2;
    const std::int64_t act_row_bytes = static_cast<std::int64_t>(kb_total) * 40;
    const int n_hblks = hidden / 32;
    const int wr = tid >> 2;
    const int wp = tid & 3;

    for (int work = static_cast<int>(blockIdx.x); work < nwork; work += static_cast<int>(gridDim.x)) {
        const LegacyTileDesc td = tiles_arr[t0 + work / nfb];
        const int fb    = work % nfb;
        const int z     = td.z;
        const int row0  = tb.off[z] + td.tok0;
        const int nrows = min(BN, tb.off[z + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* const g_base = GU ? resolve_gate(ws_src, z) : nullptr;
        const std::uint8_t* const u_base = GU ? resolve_up(ws_src, z)   : nullptr;
        const std::uint8_t* const d_base = GU ? nullptr : resolve_down(ws_src, z);

        if constexpr (GU) {
            if (g_base == nullptr || u_base == nullptr) {
                for (int tk = tid; tk < nrows; tk += NT) {
                    own::ActBlock* dst = ha_out + static_cast<std::size_t>(row0 + tk) * n_hblks + fb;
                    dst->d = 0.0f;
                    dst->s = 0.0f;
                    uint2* q2 = reinterpret_cast<uint2*>(dst->q);
                    q2[0] = make_uint2(0, 0); q2[1] = make_uint2(0, 0);
                    q2[2] = make_uint2(0, 0); q2[3] = make_uint2(0, 0);
                }
                __syncthreads();
                continue;
            }
        } else {
            if (d_base == nullptr) {
                if (!fused_scatter && dm_out != nullptr) {
                    const int j0 = fb * kV70Bm;
                    for (int idx = tid; idx < nrows * kV70Bm; idx += NT) {
                        const int tk = idx / kV70Bm;
                        const int jl = idx - tk * kV70Bm;
                        if (j0 + jl < dim) {
                            if (dm16) {
                                reinterpret_cast<std::uint16_t*>(dm_out)[static_cast<std::size_t>(row0 + tk) * dim + j0 + jl] = 0u;
                            } else {
                                reinterpret_cast<float*>(dm_out)[static_cast<std::size_t>(row0 + tk) * dim + j0 + jl] = 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }

        if (tid < BN) {
            srow[tid] = (tid < nrows) ? (GU ? tb.src[row0 + tid] : (row0 + tid)) : -1;
        }
        __syncthreads();

        const int j0 = fb * kV70Bm;
        const bool wr_is_up = GU && (wr >= 32);
        const int  wr_feat  = fb * 32 + (wr & 31);
        const bool wr_valid = GU ? (wr_feat < hidden) : (j0 + wr < dim);
        const std::uint8_t* const wr_ptr = wr_valid
            ? (GU ? (wr_is_up ? (u_base + static_cast<std::size_t>(wr_feat) * u_row_bytes)
                              : (g_base + static_cast<std::size_t>(wr_feat) * g_row_bytes))
                  : (d_base + static_cast<std::size_t>(j0 + wr) * d_row_bytes))
            : nullptr;
        const int my_sb_b = ((MIXED && wr_is_up) ? (WT_U == kTypeQ8_0 ? 8 * 34 : fm_block_bytes(WT_U))
                                                 : (WT_G == kTypeQ8_0 ? 8 * 34 : fm_block_bytes(WT_G)));

        if (wr_valid && wp == 0) {
            prefetch_l2(wr_ptr);
            if (kb_total > 8) prefetch_l2(wr_ptr + my_sb_b);
        }

        float acc[J_ITERS][8];
#pragma unroll
        for (int j = 0; j < J_ITERS; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

        const bool warp_active = (c_warp_base < nrows);
        const bool j1_active   = (J_ITERS == 2) && (c_warp_base + 16 < nrows);

        for (int st = 0; st < nstages; ++st) {
            // 1) Weights: 1-pass exact (256 threads == 64 rows x 4 sub-blocks)!
            {
                const int kb = 4 * st + wp;
                std::uint32_t q[8];
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                const bool valid = wr_valid && (kb < kb_total);
                if constexpr (MIXED) {
                    if (wr_is_up) decode_subblock_quad<WT_U>(wr_ptr, kb, wp, valid, sgrid_u, q, f0, f1, f2);
                    else          decode_subblock_quad<WT_G>(wr_ptr, kb, wp, valid, sgrid_g, q, f0, f1, f2);
                } else {
                    decode_subblock_quad<WT_G>(wr_ptr, kb, wp, valid, sgrid_g, q, f0, f1, f2);
                }
                uint2* dst = reinterpret_cast<uint2*>(s_w + wr * kV70Ldh + wp * 32);
#pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = i8_to_h2x2(q[k]);
                if constexpr (ANY_Q2K) s_wf[wr * 4 + wp] = make_float3(f0, f1, f2);
                else                   s_wf[wr * 4 + wp] = make_float2(f0, f1);
            }

            // 2) Activations: BN x 4 <= 256 -> 1 pass! Skip conversion ALU for empty rows (sr < 0)!
            if (tid < BN * 4) {
                const int ar = tid >> 2, ap = tid & 3;
                const int kb = 4 * st + ap;
                const int sr = srow[ar];
                uint2* dst = reinterpret_cast<uint2*>(s_a + ar * kV70Ldh + ap * 32);
                if (sr >= 0 && kb < kb_total) {
                    const std::uint8_t* ptr = act_in + static_cast<std::int64_t>(sr) * act_row_bytes +
                                              static_cast<std::int64_t>(kb) * 40;
                    const float* apf = reinterpret_cast<const float*>(ptr);
                    const float da = apf[0];
                    [[maybe_unused]] const float sa_v = ANY_Q4K ? apf[1] : 0.0f;
                    std::uint32_t aq[8];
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
#pragma unroll
                    for (int k = 0; k < 8; ++k) dst[k] = i8_to_h2x2(aq[k]);
                    if constexpr (ANY_Q2K) {
                        int qs0 = 0, qs1 = 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) qs0 = __dp4a(static_cast<int>(aq[k]), 0x01010101, qs0);
#pragma unroll
                        for (int k = 4; k < 8; ++k) qs1 = __dp4a(static_cast<int>(aq[k]), 0x01010101, qs1);
                        s_af[ar * 4 + ap] = make_float3(da, da * static_cast<float>(qs0), da * static_cast<float>(qs1));
                    } else if constexpr (ANY_Q4K) {
                        s_af[ar * 4 + ap] = make_float2(da, sa_v);
                    } else {
                        s_af[ar * 4 + ap] = da;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) dst[k] = make_uint2(0u, 0u);
                    if constexpr (ANY_Q2K)      s_af[ar * 4 + ap] = make_float3(0.0f, 0.0f, 0.0f);
                    else if constexpr (ANY_Q4K) s_af[ar * 4 + ap] = make_float2(0.0f, 0.0f);
                    else                        s_af[ar * 4 + ap] = 0.0f;
                }
            }
            __syncthreads();

            // Prefetch next super-block into V100 L2 while m8n8k4 computes!
            if (wr_valid && wp == 0 && (st & 1) == 0) {
                const int next_sb = ((st + 1) * 4) >> 3;
                if (next_sb * 8 < kb_total) prefetch_l2(wr_ptr + static_cast<std::size_t>(next_sb) * my_sb_b);
            }

            if (warp_active) {
                const int nb = min(4, kb_total - 4 * st);
                const int blk_lo = (K_SPLIT == 2) ? ((warp >> 2) * 2) : 0;
                const int blk_hi = (K_SPLIT == 2) ? min(nb, blk_lo + 2) : nb;
#pragma unroll 1
                for (int blk = blk_lo; blk < blk_hi; ++blk) {
                    AfT afv[J_ITERS][4];
#pragma unroll
                    for (int j = 0; j < J_ITERS; ++j) {
                        if constexpr (J_ITERS == 2) {
                            if (j == 1 && !j1_active) break;
                        }
#pragma unroll
                        for (int cc = 0; cc < 4; ++cc) {
                            const int col_idx = c0 + 16 * j + ((cc & 2) << 1) + (gg & 2) + (cc & 1);
                            afv[j][cc] = s_af[col_idx * 4 + blk];
                        }
                    }
                    if constexpr (MIXED) {
                        if ((warp & 2) != 0) {
                            v70_accum_subblock<WT_U, J_ITERS>(acc, a_row, b_col0, b_col1, s_wf, afv, blk, r0, gg, hh, j1_active);
                        } else {
                            v70_accum_subblock<WT_G, J_ITERS>(acc, a_row, b_col0, b_col1, s_wf, afv, blk, r0, gg, hh, j1_active);
                        }
                    } else {
                        v70_accum_subblock<WT_G, J_ITERS>(acc, a_row, b_col0, b_col1, s_wf, afv, blk, r0, gg, hh, j1_active);
                    }
                }
            }
            __syncthreads();
        }

        // ---- Epilogue ----
        if constexpr (GU) {
            constexpr int kFLd = BN + 1;
            float* const F0 = reinterpret_cast<float*>(smem_raw);
            float* const F_my = (K_SPLIT == 2 && (warp >> 2) == 1) ? (F0 + kV70Bm * kFLd) : F0;
            if (warp_active) {
#pragma unroll
                for (int j = 0; j < J_ITERS; ++j) {
                    if constexpr (J_ITERS == 2) {
                        if (j == 1 && !j1_active) break;
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int w_loc = r0 + (gg & 1) + (i & 2) + 4 * hh;
                        const int tk    = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                        if (tk < nrows) F_my[w_loc * kFLd + tk] = acc[j][i];
                    }
                }
            }
            __syncthreads();

            if (fb < n_hblks) {
                const float* const F1 = F0 + kV70Bm * kFLd;
                for (int tk = warp; tk < nrows; tk += NW) {
                    float gv = F0[lane * kFLd + tk];
                    float uv = F0[(32 + lane) * kFLd + tk];
                    if constexpr (K_SPLIT == 2) {
                        gv += F1[lane * kFLd + tk];
                        uv += F1[(32 + lane) * kFLd + tk];
                    }
                    const float hv = silu_clamped(gv, uv, swiglu_clamp);
                    float am = fabsf(hv);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const bool live = (am >= kActFlush && isfinite(am));
                    const float inv = live ? (127.0f / am) : 0.0f;
                    const int q = live ? rule_e_round_clamp(hv * inv) : 0;
                    int sq = q;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                    own::ActBlock* dst = ha_out + static_cast<std::size_t>(row0 + tk) * n_hblks + fb;
                    dst->q[lane] = static_cast<std::int8_t>(q);
                    if (lane == 0) {
                        const float d = live ? (am / 127.0f) : 0.0f;
                        dst->d = d;
                        dst->s = d * static_cast<float>(sq);
                    }
                }
            }
            __syncthreads();
        } else {
            constexpr int kEpLd = 68;
            float* const ep0 = reinterpret_cast<float*>(smem_raw);
            float* const ep_my = (K_SPLIT == 2 && (warp >> 2) == 1) ? (ep0 + BN * kEpLd) : ep0;
            if (warp_active) {
#pragma unroll
                for (int j = 0; j < J_ITERS; ++j) {
                    if constexpr (J_ITERS == 2) {
                        if (j == 1 && !j1_active) break;
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int w_loc = r0 + (gg & 1) + (i & 2) + 4 * hh;
                        const int tk    = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                        if (tk < nrows) ep_my[tk * kEpLd + w_loc] = acc[j][i];
                    }
                }
            }
            std::int32_t* const s_tok = reinterpret_cast<std::int32_t*>(ep0 + K_SPLIT * BN * kEpLd);
            float* const s_rw = reinterpret_cast<float*>(s_tok + BN);
            if (fused_scatter && tid < nrows) {
                s_tok[tid] = tb.src[row0 + tid];
                s_rw[tid]  = tb.row_rw[row0 + tid];
            }
            __syncthreads();

            const float* const ep1 = ep0 + BN * kEpLd;
            if (fused_scatter) {
                for (int idx = tid; idx < nrows * kV70Bm; idx += NT) {
                    const int tk    = idx >> 6;
                    const int j_loc = idx & 63;
                    if (j0 + j_loc < dim) {
                        float v = ep0[tk * kEpLd + j_loc];
                        if constexpr (K_SPLIT == 2) v += ep1[tk * kEpLd + j_loc];
                        atomicAdd(latent_out + static_cast<std::size_t>(s_tok[tk]) * dim + j0 + j_loc, v * s_rw[tk]);
                    }
                }
            } else if (((dim & 3) == 0) && (j0 + kV70Bm <= dim)) {
                for (int idx = tid; idx < nrows * 16; idx += NT) {
                    const int tk = idx >> 4;
                    const int c4 = (idx & 15) * 4;
                    float4 v4 = *reinterpret_cast<const float4*>(ep0 + tk * kEpLd + c4);
                    if constexpr (K_SPLIT == 2) {
                        const float4 v4b = *reinterpret_cast<const float4*>(ep1 + tk * kEpLd + c4);
                        v4.x += v4b.x; v4.y += v4b.y; v4.z += v4b.z; v4.w += v4b.w;
                    }
                    const int r = row0 + tk;
                    if (dm16) {
                        const __half2 lo = __floats2half2_rn(fminf(fmaxf(v4.x, -65504.0f), 65504.0f),
                                                             fminf(fmaxf(v4.y, -65504.0f), 65504.0f));
                        const __half2 hi = __floats2half2_rn(fminf(fmaxf(v4.z, -65504.0f), 65504.0f),
                                                             fminf(fmaxf(v4.w, -65504.0f), 65504.0f));
                        const uint2 pk = make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                                                    *reinterpret_cast<const std::uint32_t*>(&hi));
                        *reinterpret_cast<uint2*>(reinterpret_cast<std::uint16_t*>(dm_out) +
                                                  static_cast<std::size_t>(r) * dim + j0 + c4) = pk;
                    } else {
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(dm_out) +
                                                   static_cast<std::size_t>(r) * dim + j0 + c4) = v4;
                    }
                }
            } else {
                for (int idx = tid; idx < nrows * kV70Bm; idx += NT) {
                    const int tk    = idx >> 6;
                    const int j_loc = idx & 63;
                    if (j0 + j_loc < dim) {
                        const int r = row0 + tk;
                        float v = ep0[tk * kEpLd + j_loc];
                        if constexpr (K_SPLIT == 2) v += ep1[tk * kEpLd + j_loc];
                        if (dm16) {
                            const __half h = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                            reinterpret_cast<std::uint16_t*>(dm_out)[static_cast<std::size_t>(r) * dim + j0 + j_loc] =
                                __half_as_ushort(h);
                        } else {
                            reinterpret_cast<float*>(dm_out)[static_cast<std::size_t>(r) * dim + j0 + j_loc] = v;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void) ws_src; (void) tb; (void) ts_arr; (void) tiles_arr;
    (void) e0; (void) e1; (void) dim; (void) hidden;
    (void) g_row_bytes; (void) u_row_bytes; (void) d_row_bytes;
    (void) act_in; (void) ha_out; (void) dm_out; (void) latent_out;
    (void) swiglu_clamp; (void) fused_scatter; (void) dm16;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 3: Batched BF16 -> FP16 & F32 -> FP16 Kernels for 32-Head wk_b / wv_b

__global__ void __launch_bounds__(256)
bf16_to_f16_clamped_k(const std::uint16_t* __restrict__ src, __half* __restrict__ dst, std::int64_t n) {
    const std::int64_t n2 = n >> 1;
    const auto* src2 = reinterpret_cast<const std::uint32_t*>(src);
    auto* dst2 = reinterpret_cast<__half2*>(dst);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n2;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t b2 = src2[i];
        const float f0 = __uint_as_float((b2 & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(b2 & 0xFFFF0000u);
        dst2[i] = __floats2half2_rn(fminf(fmaxf(f0, -65504.0f), 65504.0f),
                                    fminf(fmaxf(f1, -65504.0f), 65504.0f));
    }
    if ((n & 1) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float f = __uint_as_float(static_cast<std::uint32_t>(src[n - 1]) << 16);
        dst[n - 1] = __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
    }
}

__global__ void __launch_bounds__(256)
f32_to_f16_clamped_k(const float* __restrict__ src, __half* __restrict__ dst, std::int64_t n) {
    const std::int64_t n2 = n >> 1;
    const auto* src2 = reinterpret_cast<const float2*>(src);
    auto* dst2 = reinterpret_cast<__half2*>(dst);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n2;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float2 v = src2[i];
        dst2[i] = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f),
                                    fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    }
    if ((n & 1) && blockIdx.x == 0 && threadIdx.x == 0) {
        dst[n - 1] = __float2half_rn(fminf(fmaxf(src[n - 1], -65504.0f), 65504.0f));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Device Capabilities, SMEM Attributes & Launch Dispatch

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

bool sm75_has_tc_name(const char* name) {
    return icontains_ci(name, "RTX 20") || icontains_ci(name, "TITAN RTX") ||
           icontains_ci(name, "Quadro RTX") || icontains_ci(name, "Tesla T");
}

struct DevCaps {
    bool init = false;
    int cc = 0;
    int sms = 0;
    bool volta = false;
    bool turing_tc = false;
};

DevCaps query_caps(int dev) {
    static DevCaps cache[kMaxDevices];
    static std::mutex mu;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (dev < 0 || dev >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    DevCaps& c = cache[dev];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            c.sms = prop.multiProcessorCount;
            c.volta = (c.cc == 70);
            c.turing_tc = (c.cc == 75) && sm75_has_tc_name(prop.name);
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

template <typename K>
bool ensure_smem_carveout(K kernel, std::size_t bytes) {
    static std::mutex mu;
    struct Entry { const void* fn; int dev; };
    static Entry entries[1024];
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
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(mu);
    if (n_entries < 1024) entries[n_entries++] = Entry{key, dev};
    return true;
}

bool is_gsq_rco_core(int t) {
    return t == kTypeIQ2_XXS || t == kTypeIQ2_S || t == kTypeQ2_K || t == kTypeQ3_K;
}

// Turing sm_75 launchers (exact resident wave: sms * MIN_CTA -> 0 wave tail!)
template <int WT_G, int WT_U, bool GU, int BM, int BN, int WM, int WN, int NBUF, int MIN_CTA>
bool launch_sm75_bucket(const LaunchParams& p, const GroupTables& tb,
                        const std::int32_t* ts_arr, const LegacyTileDesc* tiles_arr,
                        std::int64_t max_tiles, int e0, int e1, int sms,
                        std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                        const void* xa, void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = T75FusedSmem<WT_G, WT_U, GU, BM, BN, NBUF>::bytes;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    if (!ensure_smem_carveout(fused_moe_sm75_k<WT_G, WT_U, GU, BM, BN, WM, WN, NBUF, MIN_CTA>, sm)) return false;
    const int nfb = ((GU ? (2 * p.hidden) : p.dim) + BM - 1) / BM;
    const std::int64_t max_work = std::max<std::int64_t>(1, max_tiles * nfb);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_work, static_cast<std::int64_t>(sms) * MIN_CTA));
    fused_moe_sm75_k<WT_G, WT_U, GU, BM, BN, WM, WN, NBUF, MIN_CTA><<<grid, NT, sm, st>>>(
        p.weights, tb, ts_arr, tiles_arr, e0, e1, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(GU ? xa : ha),
        GU ? static_cast<own::ActBlock*>(ha) : nullptr, dm, p.latent_out,
        p.swiglu_clamp, p.fused_scatter_add ? 1 : 0, p.dm16 ? 1 : 0);
    return cudaGetLastError() == cudaSuccess;
}

template <int WT_G, int WT_U>
bool launch_sm75_gu(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                    std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                    const void* xa, void* ha, cudaStream_t st) {
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_t64 = n_ent / 33 + 1;
    const std::int64_t max_t32 = static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_t16 = std::min<std::int64_t>(static_cast<std::int64_t>(e1 - e0), n_ent);
    bool ok = true;
    if (n_ent > 32) {
        ok = ok && launch_sm75_bucket<WT_G, WT_U, true, 128, 64, 64, 16, 1, 2>(
            p, tb, tb.ts64, tb.tiles64, max_t64, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if (n_ent > 16) {
        ok = ok && launch_sm75_bucket<WT_G, WT_U, true, 64, 32, 32, 16, 2, 2>(
            p, tb, tb.ts32, tb.tiles32, max_t32, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if constexpr (WT_G == WT_U) {
        constexpr int kMinCta16 = (WT_G == kTypeIQ2_S) ? 2 : 3;
        ok = ok && launch_sm75_bucket<WT_G, WT_U, true, 64, 16, 32, 8, 2, kMinCta16>(
            p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    } else {
        ok = ok && launch_sm75_bucket<WT_G, WT_U, true, 64, 32, 32, 16, 2, 2>(
            p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if (ok) {
        g_sm75_gu_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ3_K || WT_U == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ2_K || WT_U == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

template <int WT_D>
bool launch_sm75_down(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                      std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                      void* ha, void* dm, cudaStream_t st) {
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_t64 = n_ent / 33 + 1;
    const std::int64_t max_t32 = static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_t16 = std::min<std::int64_t>(static_cast<std::int64_t>(e1 - e0), n_ent);
    bool ok = true;
    if (n_ent > 32) {
        ok = ok && launch_sm75_bucket<WT_D, WT_D, false, 128, 64, 64, 16, 1, 2>(
            p, tb, tb.ts64, tb.tiles64, max_t64, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    if (n_ent > 16) {
        ok = ok && launch_sm75_bucket<WT_D, WT_D, false, 64, 32, 32, 16, 2, 2>(
            p, tb, tb.ts32, tb.tiles32, max_t32, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    constexpr int kMinCta16 = (WT_D == kTypeIQ2_S) ? 2 : 3;
    ok = ok && launch_sm75_bucket<WT_D, WT_D, false, 64, 16, 32, 8, 2, kMinCta16>(
        p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    if (ok) {
        g_sm75_down_launches.fetch_add(1, std::memory_order_relaxed);
        if (p.fused_scatter_add) g_fused_scatter_down.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

// Volta sm_70 launchers (NT=256 across all 3 buckets, exact 2 CTAs/SM resident wave -> 512 threads/SM, 0 wave tail!)
template <int WT_G, int WT_U, bool GU, int BN, int J_ITERS, int K_SPLIT>
bool launch_sm70_bucket(const LaunchParams& p, const GroupTables& tb,
                        const std::int32_t* ts_arr, const LegacyTileDesc* tiles_arr,
                        std::int64_t max_tiles, int e0, int e1, int sms,
                        std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                        const void* xa, void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = V70FusedSmem<WT_G, WT_U, GU, BN>::bytes;
    if (!ensure_smem_carveout(fused_moe_sm70_k<WT_G, WT_U, GU, BN, J_ITERS, K_SPLIT>, sm)) return false;
    const int nfb = ((GU ? (2 * p.hidden) : p.dim) + kV70Bm - 1) / kV70Bm;
    const std::int64_t max_work = std::max<std::int64_t>(1, max_tiles * nfb);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_work, static_cast<std::int64_t>(sms) * 2));
    fused_moe_sm70_k<WT_G, WT_U, GU, BN, J_ITERS, K_SPLIT><<<grid, 256, sm, st>>>(
        p.weights, tb, ts_arr, tiles_arr, e0, e1, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(GU ? xa : ha),
        GU ? static_cast<own::ActBlock*>(ha) : nullptr, dm, p.latent_out,
        p.swiglu_clamp, p.fused_scatter_add ? 1 : 0, p.dm16 ? 1 : 0);
    return cudaGetLastError() == cudaSuccess;
}

template <int WT_G, int WT_U>
bool launch_sm70_gu(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                    std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                    const void* xa, void* ha, cudaStream_t st) {
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_t64 = n_ent / 33 + 1;
    const std::int64_t max_t32 = static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_t16 = std::min<std::int64_t>(static_cast<std::int64_t>(e1 - e0), n_ent);
    bool ok = true;
    if (n_ent > 32) {
        ok = ok && launch_sm70_bucket<WT_G, WT_U, true, 64, 2, 1>(
            p, tb, tb.ts64, tb.tiles64, max_t64, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if (n_ent > 16) {
        ok = ok && launch_sm70_bucket<WT_G, WT_U, true, 32, 1, 1>(
            p, tb, tb.ts32, tb.tiles32, max_t32, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if constexpr (WT_G == WT_U) {
        ok = ok && launch_sm70_bucket<WT_G, WT_U, true, 16, 1, 2>(
            p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    } else {
        ok = ok && launch_sm70_bucket<WT_G, WT_U, true, 32, 1, 1>(
            p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    }
    if (ok) {
        g_sm70_gu_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ3_K || WT_U == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ2_K || WT_U == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

template <int WT_D>
bool launch_sm70_down(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                      std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                      void* ha, void* dm, cudaStream_t st) {
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_t64 = n_ent / 33 + 1;
    const std::int64_t max_t32 = static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_t16 = std::min<std::int64_t>(static_cast<std::int64_t>(e1 - e0), n_ent);
    bool ok = true;
    if (n_ent > 32) {
        ok = ok && launch_sm70_bucket<WT_D, WT_D, false, 64, 2, 1>(
            p, tb, tb.ts64, tb.tiles64, max_t64, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    if (n_ent > 16) {
        ok = ok && launch_sm70_bucket<WT_D, WT_D, false, 32, 1, 1>(
            p, tb, tb.ts32, tb.tiles32, max_t32, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    ok = ok && launch_sm70_bucket<WT_D, WT_D, false, 16, 1, 2>(
        p, tb, tb.ts16, tb.tiles16, max_t16, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    if (ok) {
        g_sm70_down_launches.fetch_add(1, std::memory_order_relaxed);
        if (p.fused_scatter_add) g_fused_scatter_down.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

struct LegacyCublasSlot {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    ~LegacyCublasSlot() {
        if (handle != nullptr) {
            cublasDestroy(handle);
            handle = nullptr;
        }
    }
};

LegacyCublasSlot& tls_cublas() {
    static thread_local LegacyCublasSlot slot;
    return slot;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public API

bool device_is_volta(int dev) { return query_caps(dev).volta; }
bool device_is_turing_tc(int dev) { return query_caps(dev).turing_tc; }
bool available(int dev) {
    const DevCaps c = query_caps(dev);
    return c.volta || c.turing_tc;
}

const char* active_arch_name(int dev) {
    const DevCaps c = query_caps(dev);
    if (c.volta) return "volta_sm70_hmma_m8n8k4";
    if (c.turing_tc) return "turing_sm75_imma_m8n8k16";
    return "unavailable";
}

bool supported_type(int quant_type) { return fm_block_bytes(quant_type) > 0; }

bool supported_gu_pair(int gate_type, int up_type) {
    if (!supported_type(gate_type) || !supported_type(up_type)) return false;
    if (gate_type == up_type) return true;
    return is_gsq_rco_core(gate_type) && is_gsq_rco_core(up_type);
}

bool supported_triplet(int gate_type, int up_type, int down_type) {
    return supported_gu_pair(gate_type, up_type) && supported_type(down_type);
}

std::size_t block_bytes(int quant_type) { return static_cast<std::size_t>(fm_block_bytes(quant_type)); }
std::size_t block_elems(int quant_type) { return static_cast<std::size_t>(fm_block_elems(quant_type)); }

std::size_t row_bytes(int quant_type, int cols) {
    const int be = fm_block_elems(quant_type);
    if (!supported_type(quant_type) || cols <= 0 || (cols % be) != 0) return 0u;
    return static_cast<std::size_t>(cols / be) * block_bytes(quant_type);
}

std::size_t matrix_bytes(int quant_type, int rows, int cols) {
    if (rows <= 0) return 0u;
    return static_cast<std::size_t>(rows) * row_bytes(quant_type, cols);
}

std::size_t rule_e_act_bytes(std::int64_t rows, int cols) {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0u;
    return own::act_bytes(rows, cols);
}

std::size_t group_scratch_bytes(std::int64_t n_ent, int n_slot) {
    if (n_ent <= 0 || n_slot <= 0) return 0u;
    const std::size_t max_t64 = static_cast<std::size_t>(n_ent / 33 + 2);
    const std::size_t max_t32 = static_cast<std::size_t>(n_slot + 1);
    const std::size_t max_t16 = static_cast<std::size_t>(n_slot + 1);
    std::size_t b = 0;
    b += align16(static_cast<std::size_t>(n_slot) * 4u);
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);
    b += align16(static_cast<std::size_t>(n_slot) * 4u);
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);
    b += align16(max_t64 * sizeof(LegacyTileDesc));
    b += align16(max_t32 * sizeof(LegacyTileDesc));
    b += align16(max_t16 * sizeof(LegacyTileDesc));
    b += align16(static_cast<std::size_t>(n_ent) * 4u);
    b += align16(static_cast<std::size_t>(n_ent) * 4u);
    b += align16(static_cast<std::size_t>(n_ent) * 4u);
    return b;
}

GroupTables group_tables_view(void* scratch, std::int64_t n_ent, int n_slot) {
    GroupTables tb{};
    if (scratch == nullptr || n_ent <= 0 || n_slot <= 0) return tb;
    auto* p = static_cast<std::uint8_t*>(scratch);
    const auto take = [&p](std::size_t bytes) -> void* {
        void* out = p;
        p += align16(bytes);
        return out;
    };
    const std::size_t max_t64 = static_cast<std::size_t>(n_ent / 33 + 2);
    const std::size_t max_t32 = static_cast<std::size_t>(n_slot + 1);
    const std::size_t max_t16 = static_cast<std::size_t>(n_slot + 1);
    tb.cnt     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot) * 4u));
    tb.off     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot + 1) * 4u));
    tb.fill    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot) * 4u));
    tb.ts64    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot + 1) * 4u));
    tb.ts32    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot + 1) * 4u));
    tb.ts16    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_slot + 1) * 4u));
    tb.tiles64 = static_cast<LegacyTileDesc*>(take(max_t64 * sizeof(LegacyTileDesc)));
    tb.tiles32 = static_cast<LegacyTileDesc*>(take(max_t32 * sizeof(LegacyTileDesc)));
    tb.tiles16 = static_cast<LegacyTileDesc*>(take(max_t16 * sizeof(LegacyTileDesc)));
    tb.slot    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_ent) * 4u));
    tb.src     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_ent) * 4u));
    tb.row_rw  = static_cast<float*>(take(static_cast<std::size_t>(n_ent) * 4u));
    return tb;
}

std::size_t scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok,
                          bool fused_scatter_add, bool dm16) {
    if (dim <= 0 || hidden <= 0 || n_slot <= 0 || top_k <= 0 || n_tok <= 0) return 0u;
    const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;
    std::size_t b = 0;
    b += align16(group_scratch_bytes(n_ent, n_slot));
    b += align16(rule_e_act_bytes(n_tok, dim));
    b += align16(rule_e_act_bytes(n_ent, hidden));
    if (!fused_scatter_add) {
        b += align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(dim) * (dm16 ? 2u : 4u));
    }
    return b + 256u;
}

bool can_run(const LaunchParams& p, int dev) {
    if (!available(dev)) return false;
    if (!supported_triplet(p.gate_type, p.up_type, p.down_type)) return false;
    if (p.dim <= 0 || p.hidden <= 0) return false;
    if ((p.dim % fm_block_elems(p.gate_type)) != 0 || (p.dim % fm_block_elems(p.up_type)) != 0) return false;
    if ((p.hidden % fm_block_elems(p.down_type)) != 0 || (p.hidden % 64) != 0) return false;
    if (p.n_expert <= 0 || p.top_k <= 0 || p.n_tok <= 0) return false;
    if ((p.routed_in == nullptr && p.routed_in_q8 == nullptr) || p.ids == nullptr || p.rw == nullptr ||
        p.latent_out == nullptr || p.scratch == nullptr)
        return false;
    const int n_slot = (p.n_slot > 0) ? p.n_slot : p.n_expert;
    if (p.scratch_bytes < scratch_bytes(p.dim, p.hidden, n_slot, p.top_k, p.n_tok, p.fused_scatter_add, p.dm16))
        return false;
    const bool has_w =
        (p.weights.gate_ptrs != nullptr && p.weights.up_ptrs != nullptr && p.weights.down_ptrs != nullptr) ||
        (p.weights.blob_ptrs != nullptr) ||
        (p.weights.gate_base != nullptr && p.weights.up_base != nullptr && p.weights.down_base != nullptr);
    return has_w;
}

bool group_legacy_gpu(const std::int32_t* ids, const float* rw, std::int64_t n_ent, int top_k,
                      int n_expert, const std::int32_t* slot_of, int n_slot,
                      void* scratch, void* stream) {
    if (ids == nullptr || scratch == nullptr || n_ent <= 0 || top_k <= 0 || n_expert <= 0 ||
        n_slot <= 0 || n_slot > 4096)
        return false;
    const auto st = static_cast<cudaStream_t>(stream);
    GroupTables tb = group_tables_view(scratch, n_ent, n_slot);
    if (cudaMemsetAsync(tb.cnt, 0, static_cast<std::size_t>(n_slot) * sizeof(std::int32_t), st) != cudaSuccess)
        return false;

    const unsigned blk = 256u;
    const unsigned g_cnt = static_cast<unsigned>(std::min<std::int64_t>((n_ent + blk - 1) / blk, 2048));
    const std::size_t sm_cnt = static_cast<std::size_t>(n_slot) * sizeof(std::int32_t);
    group_count_legacy_k<<<g_cnt, blk, sm_cnt, st>>>(ids, n_ent, n_expert, slot_of, n_slot, tb.cnt);

    if (n_slot <= 512) {
        int sblk = 32;
        while (sblk < n_slot) sblk <<= 1;
        group_scan_legacy_k<<<1, static_cast<unsigned>(sblk), 0, st>>>(tb, n_slot);
    } else {
        group_scan_legacy_large_k<<<1, 32, 0, st>>>(tb, n_slot);
    }

    const unsigned g_plc = static_cast<unsigned>((n_ent + blk - 1) / blk);
    const std::size_t sm_plc = static_cast<std::size_t>(n_slot) * 2u * sizeof(std::int32_t);
    group_place_legacy_k<<<g_plc, blk, sm_plc, st>>>(ids, rw, n_ent, top_k, n_expert, slot_of, n_slot, tb);

    g_group_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

void quantize_tokens_rule_e(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream) {
    if (x == nullptr || xa == nullptr || n_tok <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const std::int64_t nblk = n_tok * (cols / 32);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((nblk + 7) / 8, 65535));
    quant_tokens_rule_e_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, static_cast<own::ActBlock*>(xa));
}

void combine_rows_legacy(const void* dm, bool dm16, const std::int32_t* slot, const float* rw,
                         int top_k, int dim, int n_tok, float* latent, bool accumulate, void* stream) {
    if (dm == nullptr || slot == nullptr || rw == nullptr || latent == nullptr || n_tok <= 0 || dim <= 0 ||
        (dim & 3) != 0)
        return;
    const int dim4 = dim >> 2;
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    const auto st = static_cast<cudaStream_t>(stream);
    if (dm16) {
        if (accumulate) combine_rows_legacy_k<true, true><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        else            combine_rows_legacy_k<true, false><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
    } else {
        if (accumulate) combine_rows_legacy_k<false, true><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        else            combine_rows_legacy_k<false, false><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
    }
    g_combine_launches.fetch_add(1, std::memory_order_relaxed);
}

bool run_experts_legacy(const LaunchParams& p, const GroupTables& tb,
                        const void* xa, void* ha, void* dm, void* stream) {
    const DevCaps c = query_caps(-1);
    if (!c.volta && !c.turing_tc) return false;
    if (!supported_triplet(p.gate_type, p.up_type, p.down_type)) return false;

    const int n_slot = (p.n_slot > 0) ? p.n_slot : p.n_expert;
    const int e0 = p.e0;
    const int e1 = (p.e1 > 0) ? p.e1 : n_slot;
    if (e0 < 0 || e1 <= e0 || e1 > n_slot) return false;

    const std::size_t g_rb = row_bytes(p.gate_type, p.dim);
    const std::size_t u_rb = row_bytes(p.up_type, p.dim);
    const std::size_t d_rb = row_bytes(p.down_type, p.hidden);
    const auto st = static_cast<cudaStream_t>(stream);

    if (p.fused_scatter_add && !p.accumulate) {
        if (cudaMemsetAsync(p.latent_out, 0, static_cast<std::size_t>(p.n_tok) * p.dim * sizeof(float), st) != cudaSuccess)
            return false;
    }

    bool ok_gu = false;
    if (c.turing_tc) {
        if (p.gate_type == p.up_type) {
            switch (p.gate_type) {
                case kTypeIQ2_XXS: ok_gu = launch_sm75_gu<kTypeIQ2_XXS, kTypeIQ2_XXS>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeIQ2_S:   ok_gu = launch_sm75_gu<kTypeIQ2_S,   kTypeIQ2_S  >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ2_K:    ok_gu = launch_sm75_gu<kTypeQ2_K,    kTypeQ2_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ3_K:    ok_gu = launch_sm75_gu<kTypeQ3_K,    kTypeQ3_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ4_K:    ok_gu = launch_sm75_gu<kTypeQ4_K,    kTypeQ4_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ8_0:    ok_gu = launch_sm75_gu<kTypeQ8_0,    kTypeQ8_0   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                default: return false;
            }
        } else {
            const int key = (p.gate_type << 8) | p.up_type;
#define CASE_MIX75(G, U) case ((G) << 8) | (U): ok_gu = launch_sm75_gu<G, U>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break
            switch (key) {
                CASE_MIX75(kTypeIQ2_XXS, kTypeIQ2_S);
                CASE_MIX75(kTypeIQ2_XXS, kTypeQ2_K);
                CASE_MIX75(kTypeIQ2_XXS, kTypeQ3_K);
                CASE_MIX75(kTypeIQ2_S,   kTypeIQ2_XXS);
                CASE_MIX75(kTypeIQ2_S,   kTypeQ2_K);
                CASE_MIX75(kTypeIQ2_S,   kTypeQ3_K);
                CASE_MIX75(kTypeQ2_K,    kTypeIQ2_XXS);
                CASE_MIX75(kTypeQ2_K,    kTypeIQ2_S);
                CASE_MIX75(kTypeQ2_K,    kTypeQ3_K);
                CASE_MIX75(kTypeQ3_K,    kTypeIQ2_XXS);
                CASE_MIX75(kTypeQ3_K,    kTypeIQ2_S);
                CASE_MIX75(kTypeQ3_K,    kTypeQ2_K);
                default: return false;
            }
#undef CASE_MIX75
        }
        if (!ok_gu) return false;
        switch (p.down_type) {
            case kTypeIQ2_XXS: return launch_sm75_down<kTypeIQ2_XXS>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeIQ2_S:   return launch_sm75_down<kTypeIQ2_S  >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ2_K:    return launch_sm75_down<kTypeQ2_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ3_K:    return launch_sm75_down<kTypeQ3_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ4_K:    return launch_sm75_down<kTypeQ4_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ8_0:    return launch_sm75_down<kTypeQ8_0   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            default: return false;
        }
    } else {
        if (p.gate_type == p.up_type) {
            switch (p.gate_type) {
                case kTypeIQ2_XXS: ok_gu = launch_sm70_gu<kTypeIQ2_XXS, kTypeIQ2_XXS>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeIQ2_S:   ok_gu = launch_sm70_gu<kTypeIQ2_S,   kTypeIQ2_S  >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ2_K:    ok_gu = launch_sm70_gu<kTypeQ2_K,    kTypeQ2_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ3_K:    ok_gu = launch_sm70_gu<kTypeQ3_K,    kTypeQ3_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ4_K:    ok_gu = launch_sm70_gu<kTypeQ4_K,    kTypeQ4_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                case kTypeQ8_0:    ok_gu = launch_sm70_gu<kTypeQ8_0,    kTypeQ8_0   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
                default: return false;
            }
        } else {
            const int key = (p.gate_type << 8) | p.up_type;
#define CASE_MIX70(G, U) case ((G) << 8) | (U): ok_gu = launch_sm70_gu<G, U>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, xa, ha, st); break
            switch (key) {
                CASE_MIX70(kTypeIQ2_XXS, kTypeIQ2_S);
                CASE_MIX70(kTypeIQ2_XXS, kTypeQ2_K);
                CASE_MIX70(kTypeIQ2_XXS, kTypeQ3_K);
                CASE_MIX70(kTypeIQ2_S,   kTypeIQ2_XXS);
                CASE_MIX70(kTypeIQ2_S,   kTypeQ2_K);
                CASE_MIX70(kTypeIQ2_S,   kTypeQ3_K);
                CASE_MIX70(kTypeQ2_K,    kTypeIQ2_XXS);
                CASE_MIX70(kTypeQ2_K,    kTypeIQ2_S);
                CASE_MIX70(kTypeQ2_K,    kTypeQ3_K);
                CASE_MIX70(kTypeQ3_K,    kTypeIQ2_XXS);
                CASE_MIX70(kTypeQ3_K,    kTypeIQ2_S);
                CASE_MIX70(kTypeQ3_K,    kTypeQ2_K);
                default: return false;
            }
#undef CASE_MIX70
        }
        if (!ok_gu) return false;
        switch (p.down_type) {
            case kTypeIQ2_XXS: return launch_sm70_down<kTypeIQ2_XXS>(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeIQ2_S:   return launch_sm70_down<kTypeIQ2_S  >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ2_K:    return launch_sm70_down<kTypeQ2_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ3_K:    return launch_sm70_down<kTypeQ3_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ4_K:    return launch_sm70_down<kTypeQ4_K   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            case kTypeQ8_0:    return launch_sm70_down<kTypeQ8_0   >(p, tb, e0, e1, c.sms, g_rb, u_rb, d_rb, ha, dm, st);
            default: return false;
        }
    }
}

bool run_fused_moe_legacy(const LaunchParams& p, void* stream) {
    if (!can_run(p, -1)) return false;

    const int n_slot = (p.n_slot > 0) ? p.n_slot : p.n_expert;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;

    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t grp_b = align16(group_scratch_bytes(n_ent, n_slot));
    const std::size_t xa_b  = align16(rule_e_act_bytes(p.n_tok, p.dim));
    const std::size_t ha_b  = align16(rule_e_act_bytes(n_ent, p.hidden));

    void* grp_ptr = base;
    void* xa_ptr  = base + grp_b;
    void* ha_ptr  = base + grp_b + xa_b;
    void* dm_ptr  = p.fused_scatter_add ? nullptr : (base + grp_b + xa_b + ha_b);

    if (!group_legacy_gpu(p.ids, p.rw, n_ent, p.top_k, p.n_expert, p.slot_of, n_slot, grp_ptr, stream))
        return false;
    const GroupTables tb = group_tables_view(grp_ptr, n_ent, n_slot);

    const void* xa_use = p.routed_in_q8;
    if (xa_use == nullptr) {
        quantize_tokens_rule_e(p.routed_in, p.n_tok, p.dim, xa_ptr, stream);
        xa_use = xa_ptr;
    }

    if (!run_experts_legacy(p, tb, xa_use, ha_ptr, dm_ptr, stream)) return false;

    if (!p.fused_scatter_add) {
        combine_rows_legacy(dm_ptr, p.dm16, tb.slot, p.rw, p.top_k, p.dim, p.n_tok, p.latent_out, p.accumulate, stream);
    }
    return cudaGetLastError() == cudaSuccess;
}

void bf16_to_f16_clamped(const void* src_bf16, void* dst_f16, std::int64_t count, void* stream) {
    if (src_bf16 == nullptr || dst_f16 == nullptr || count <= 0) return;
    const std::int64_t n2 = (count + 1) >> 1;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((n2 + 255) / 256, 65535));
    bf16_to_f16_clamped_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const std::uint16_t*>(src_bf16), static_cast<__half*>(dst_f16), count);
}

void f32_to_f16_clamped(const float* src_f32, void* dst_f16, std::int64_t count, void* stream) {
    if (src_f32 == nullptr || dst_f16 == nullptr || count <= 0) return;
    const std::int64_t n2 = (count + 1) >> 1;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((n2 + 255) / 256, 65535));
    f32_to_f16_clamped_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, static_cast<__half*>(dst_f16), count);
}

std::size_t grouped_bf16_legacy_scratch_bytes(int n_in, int n_out, int n_group, int n_tok, bool w_is_f16) {
    if (n_in <= 0 || n_out <= 0 || n_group <= 0 || n_tok <= 0) return 0u;
    std::size_t b = align16(static_cast<std::size_t>(n_group) * n_tok * n_in * sizeof(__half));
    if (!w_is_f16) {
        b += align16(static_cast<std::size_t>(n_group) * n_out * n_in * sizeof(__half));
    }
    return b + 128u;
}

bool grouped_bf16_legacy_fp16_run(const void* w, bool w_is_f16, const float* x,
                                  int n_in, int n_out, int n_group, int n_tok,
                                  float* y, void* scratch, std::size_t sc_bytes,
                                  void* cublas_handle, void* stream) {
    if (!available(-1)) return false;
    if (w == nullptr || x == nullptr || y == nullptr || scratch == nullptr) return false;
    const std::size_t need = grouped_bf16_legacy_scratch_bytes(n_in, n_out, n_group, n_tok, w_is_f16);
    if (need == 0u || sc_bytes < need) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = static_cast<cublasHandle_t>(cublas_handle);
    if (h == nullptr) {
        LegacyCublasSlot& slot = tls_cublas();
        if (slot.handle == nullptr) {
            if (cublasCreate(&slot.handle) != CUBLAS_STATUS_SUCCESS) return false;
            (void) cublasSetMathMode(slot.handle, CUBLAS_TENSOR_OP_MATH);
        }
        if (slot.stream != st) {
            if (cublasSetStream(slot.handle, st) != CUBLAS_STATUS_SUCCESS) return false;
            slot.stream = st;
        }
        h = slot.handle;
    } else {
        (void) cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
    }

    auto* p = static_cast<std::uint8_t*>(scratch);
    const std::size_t x_elems = static_cast<std::size_t>(n_group) * n_tok * n_in;
    const std::size_t x_bytes = align16(x_elems * sizeof(__half));
    void* x_f16 = p;
    f32_to_f16_clamped(x, x_f16, static_cast<std::int64_t>(x_elems), stream);

    const void* w_f16 = w;
    if (!w_is_f16) {
        void* w_dst = p + x_bytes;
        const std::int64_t w_elems = static_cast<std::int64_t>(n_group) * n_out * n_in;
        bf16_to_f16_clamped(w, w_dst, w_elems, stream);
        w_f16 = w_dst;
    }

    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t cst = cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n_out, n_tok, n_in,
        &alpha,
        w_f16, CUDA_R_16F, n_in, static_cast<long long>(n_in) * n_out,
        x_f16, CUDA_R_16F, n_in, static_cast<long long>(n_in) * n_tok,
        &beta,
        y, CUDA_R_32F, n_out, static_cast<long long>(n_out) * n_tok,
        n_group, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cst != CUBLAS_STATUS_SUCCESS || cudaGetLastError() != cudaSuccess) return false;
    g_bf16_batched_gemms.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void release_legacy_cublas() {
    LegacyCublasSlot& slot = tls_cublas();
    if (slot.handle != nullptr) {
        cublasDestroy(slot.handle);
        slot.handle = nullptr;
        slot.stream = nullptr;
    }
}

Stats stats() {
    return Stats{
        g_group_launches.load(std::memory_order_relaxed),
        g_sm70_gu_launches.load(std::memory_order_relaxed),
        g_sm70_down_launches.load(std::memory_order_relaxed),
        g_sm75_gu_launches.load(std::memory_order_relaxed),
        g_sm75_down_launches.load(std::memory_order_relaxed),
        g_fused_scatter_down.load(std::memory_order_relaxed),
        g_combine_launches.load(std::memory_order_relaxed),
        g_q3k_folded_launches.load(std::memory_order_relaxed),
        g_q2k_folded_launches.load(std::memory_order_relaxed),
        g_bf16_batched_gemms.load(std::memory_order_relaxed),
    };
}

void reset_stats() {
    g_group_launches.store(0, std::memory_order_relaxed);
    g_sm70_gu_launches.store(0, std::memory_order_relaxed);
    g_sm70_down_launches.store(0, std::memory_order_relaxed);
    g_sm75_gu_launches.store(0, std::memory_order_relaxed);
    g_sm75_down_launches.store(0, std::memory_order_relaxed);
    g_fused_scatter_down.store(0, std::memory_order_relaxed);
    g_combine_launches.store(0, std::memory_order_relaxed);
    g_q3k_folded_launches.store(0, std::memory_order_relaxed);
    g_q2k_folded_launches.store(0, std::memory_order_relaxed);
    g_bf16_batched_gemms.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::fused_moe_legacy_v2
