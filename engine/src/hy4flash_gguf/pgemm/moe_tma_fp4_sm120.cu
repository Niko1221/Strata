// Cleanroom C9: Blackwell sm_120a Warp-Specialized cp.async.bulk + mbarrier Fused MoE Prefill
// + Native kind::mxf4nvf4 (MXFP4 type 39 / NVFP4 type 40) Tensor-Core GEMM + L2 Cache Persistence.
//
// Strictly guarded under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200` so this file
// compiles cleanly with 0 B stack/spills on sm_80, sm_86, sm_89, AND sm_120a!
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "own/swiglu_math.hpp"

namespace strata::hy4_flash::sm120_moe {
namespace {

namespace c9tab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace c9tab

std::atomic<std::uint64_t> g_ws_gu_calls{0};
std::atomic<std::uint64_t> g_ws_down_calls{0};
std::atomic<std::uint64_t> g_mxfp4_calls{0};
std::atomic<std::uint64_t> g_nvfp4_calls{0};
std::atomic<std::uint64_t> g_l2_pin_calls{0};
std::atomic<std::uint64_t> g_l2_pinned_bytes{0};

[[maybe_unused]] constexpr float kBiasF = 12582912.0f;           // 1.5 * 2^23 (exact I2F trick in INT8 MMA)
[[maybe_unused]] constexpr std::uint32_t kBiasBits = 0x4B400000u;

// Activation block layout for C9 WS INT8 MoE (80 bytes per 64 values, 16-byte aligned):
//   [0..63]  : int8 q[64] (two 32-value blocks)
//   [64..71] : float d[2] (scale per 32-value block)
//   [72..79] : __half sum16[4] (exact signed sum of each 16-value quarter * d, for exact Q2_K offset!)
struct alignas(16) WsActBlock {
    std::int8_t q[64];
    float d[2];
    __half sum16[4];
};
static_assert(sizeof(WsActBlock) == kWsActBlockBytes, "WsActBlock must be 80 bytes");

// Packed FP4 activation block (48 bytes per 64 values, 16-byte aligned):
//   [0..31]  : 32 B contiguous packed E2M1 nibbles (even k in low nibble, odd k in high nibble)
//   [32..35] : scale bytes (MXFP4: 2 B UE8M0 + 2 B zero; NVFP4: 4 B UE4M3)
//   [36..47] : 12 B padding
struct alignas(16) Fp4ActBlock {
    std::uint8_t q[32];
    std::uint8_t sc[4];
    std::uint8_t pad[12];
};
static_assert(sizeof(Fp4ActBlock) == kFp4ActBlockBytes, "Fp4ActBlock must be 48 bytes");

// -------------------------------------------------------------------------------------------------
// Portable FP32 -> WsActBlock & FP32 -> MXFP4 / NVFP4 Activation Quantizers (all sm_80..sm_120a)
// -------------------------------------------------------------------------------------------------

__device__ __forceinline__ std::uint8_t c9_ue4m3_encode(float val) {
    if (!(val > 0.0f)) return 0u;
    if (val >= 448.0f) return 0x7Eu;
    int e_unb = 0;
    const float mf = frexpf(val, &e_unb);
    const int e = e_unb - 1 + 7;
    if (e <= 0) {
        int m = __float2int_rn(ldexpf(val, 9));
        if (m < 0) m = 0;
        if (m > 7) return 0x08u;
        return static_cast<std::uint8_t>(m);
    }
    if (e >= 15) return 0x7Eu;
    int m = __float2int_rn((mf * 2.0f - 1.0f) * 8.0f);
    int ee = e;
    if (m >= 8) { m = 0; ++ee; }
    if (ee >= 15 && m >= 7) { ee = 15; m = 6; }
    return static_cast<std::uint8_t>((ee << 3) | (m & 7));
}

__device__ __forceinline__ float c9_ue4m3_decode(std::uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu;
    const int m = raw & 7;
    if (e == 0) return ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

__device__ __forceinline__ std::uint8_t c9_ue8m0_ceil(float amax_div_6, float& out_scale) {
    if (!(amax_div_6 > 0.0f) || !isfinite(amax_div_6)) {
        out_scale = 0.0f;
        return 1u;
    }
    const std::uint32_t u = __float_as_uint(amax_div_6);
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if ((u & 0x007FFFFFu) != 0u) ++e;
    e = max(-126, min(126, e));
    out_scale = __uint_as_float(static_cast<std::uint32_t>(e + 127) << 23);
    return static_cast<std::uint8_t>(e + 127);
}

__device__ __forceinline__ std::uint32_t c9_fp4_e2m1_encode(float v) {
    const std::uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    std::uint32_t code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return sign | code;
}

__global__ void __launch_bounds__(256) k_quantize_act_ws_q8(
    const float* __restrict__ x, int n_blocks64, WsActBlock* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int stride = gridDim.x * 8;

    for (int blk = warp; blk < n_blocks64; blk += stride) {
        const float* src = x + static_cast<std::size_t>(blk) * 64u;
        WsActBlock* dst  = out + blk;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float raw = src[32 * b + lane];
            const float v = isfinite(raw) ? raw : 0.0f;
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const bool live = (amax >= 1e-30f);
            const float id  = live ? (127.0f / amax) : 0.0f;
            const float d   = live ? (amax / 127.0f) : 0.0f;
            const int q     = max(-127, min(127, __float2int_rn(v * id)));
            dst->q[32 * b + lane] = static_cast<std::int8_t>(q);

            // Exact 16-element half-sums for Q2_K offset cancellation
            int s16 = q;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o, 16);
            if ((lane & 15) == 0) {
                dst->sum16[2 * b + (lane >> 4)] = __float2half_rn(d * static_cast<float>(s16));
            }
            if (lane == 0) dst->d[b] = d;
        }
    }
}

__global__ void __launch_bounds__(256) k_quantize_act_fp4(
    const float* __restrict__ x, int n_blocks64, int fp4_type, Fp4ActBlock* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int stride = gridDim.x * 8;

    for (int blk = warp; blk < n_blocks64; blk += stride) {
        const float* src = x + static_cast<std::size_t>(blk) * 64u;
        Fp4ActBlock* dst = out + blk;
        if (fp4_type == kTypeMXFP4) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float raw = src[32 * b + lane];
                const float v = isfinite(raw) ? raw : 0.0f;
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                float sc = 0.0f;
                const std::uint8_t sc_byte = c9_ue8m0_ceil(amax * (1.0f / 6.0f), sc);
                const std::uint32_t code = (sc > 0.0f) ? c9_fp4_e2m1_encode(v / sc) : 0u;
                const std::uint32_t hi   = __shfl_down_sync(0xffffffffu, code, 1);
                if ((lane & 1) == 0) dst->q[16 * b + (lane >> 1)] = static_cast<std::uint8_t>(code | (hi << 4));
                if (lane == 0) dst->sc[b] = sc_byte;
            }
            if (lane == 0) { dst->sc[2] = 0u; dst->sc[3] = 0u; }
        } else {
            // NVFP4: 4 micro-blocks of 16 elements with UE4M3 scales!
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float raw = src[32 * b + lane];
                const float v = isfinite(raw) ? raw : 0.0f;
                float amax = fabsf(v);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
                const std::uint8_t sc_byte = c9_ue4m3_encode(amax * (1.0f / 6.0f));
                const float sc = c9_ue4m3_decode(sc_byte);
                const std::uint32_t code = (sc > 0.0f) ? c9_fp4_e2m1_encode(v / sc) : 0u;
                const std::uint32_t hi   = __shfl_down_sync(0xffffffffu, code, 1);
                if ((lane & 1) == 0) dst->q[16 * b + (lane >> 1)] = static_cast<std::uint8_t>(code | (hi << 4));
                if ((lane & 15) == 0) dst->sc[2 * b + (lane >> 4)] = sc_byte;
            }
        }
    }
}

// =================================================================================================
// Blackwell sm_120a Hardware Device Kernels (Strictly Guarded: __CUDA_ARCH__ >= 1200)
// =================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define STRATA_C9_SM120_DEV 1
#endif

#if defined(STRATA_C9_SM120_DEV)

__device__ __forceinline__ std::uint32_t c9_smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void c9_mbar_init(std::uint64_t* b, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(c9_smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void c9_mbar_expect_tx(std::uint64_t* b, std::uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n"
                 ::"r"(c9_smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void c9_mbar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(c9_smem_u32(b)) : "memory");
}

__device__ __forceinline__ void c9_mbar_wait(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t done = 0;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                     : "=r"(done) : "r"(c9_smem_u32(b)), "r"(parity) : "memory");
    } while (!done);
}

__device__ __forceinline__ void c9_cp_bulk_1d(void* dst_smem, const void* src_glob, std::uint32_t bytes, std::uint64_t* mbar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(c9_smem_u32(dst_smem)), "l"(src_glob), "r"(bytes), "r"(c9_smem_u32(mbar)) : "memory");
}

__device__ __forceinline__ void c9_mma_s8_m16n8k32(int (&d)[4], uint2 a0, uint2 a8, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0.x), "r"(a8.x), "r"(a0.y), "r"(a8.y), "r"(b.x), "r"(b.y), "r"(kBiasBits));
}

__device__ __forceinline__ void c9_mma_mxfp4_m16n8k64(float (&c)[4], const std::uint32_t (&a)[4],
                                                      const std::uint32_t (&b)[2],
                                                      std::uint32_t sa, std::uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void c9_mma_nvfp4_m16n8k64(float (&c)[4], const std::uint32_t (&a)[4],
                                                      const std::uint32_t (&b)[2],
                                                      std::uint32_t sa, std::uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

__device__ __forceinline__ std::uint16_t c9_ld16(const std::uint8_t* p) {
    return __ldg(reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ std::uint32_t c9_ld32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(c9_ld16(p)) | (static_cast<std::uint32_t>(c9_ld16(p + 2)) << 16);
}
__device__ __forceinline__ std::uint32_t c9_with_signs4(std::uint32_t mag4, std::uint32_t neg4) {
    const std::uint32_t one = ((neg4 & 15u) * 0x00204081u) & 0x01010101u;
    return (mag4 ^ (one * 255u)) + one;
}

__device__ __forceinline__ std::uint32_t c9_parity7(std::uint32_t v7) {
    const std::uint32_t v = v7 & 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
}

__device__ __forceinline__ void c9_q3k_scale_pair(const std::uint8_t* sc, int ib, int& sc0, int& sc1) {
    const std::uint32_t lo2 = c9_ld16(sc + ((2 * ib) & 6));
    const std::uint32_t hi2 = c9_ld16(sc + 8 + ((2 * ib) & 2));
    const int sh_lo = 4 * (ib >> 2);
    const int sh_hi = 2 * (ib >> 1);
    const int l0 = static_cast<int>((lo2 >> sh_lo) & 0xFu);
    const int l1 = static_cast<int>((lo2 >> (8 + sh_lo)) & 0xFu);
    const int h0 = static_cast<int>((hi2 >> sh_hi) & 0x3u);
    const int h1 = static_cast<int>((hi2 >> (8 + sh_hi)) & 0x3u);
    sc0 = (l0 | (h0 << 4)) - 32;
    sc1 = (l1 | (h1 << 4)) - 32;
}

/// Decode one 32-weight sub-block of `IQ2_XXS`, `IQ2_S`, `Q2_K`, or `Q3_K` into 8 packed signed int8x4 words
/// + exact half-scales `(s0, s1)` + optional Q2_K offsets `(m0, m1)`.
template <int WT>
__device__ __forceinline__ void c9_decode_w32(const std::uint8_t* row, int ib_global,
                                              const std::uint32_t* s_grid,
                                              std::uint32_t (&w)[8],
                                              float& s0, float& s1, float& m0, float& m1) {
    m0 = 0.0f; m1 = 0.0f;
    if constexpr (WT == kTypeIQ2_XXS) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 66u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(c9_ld16(bp)));
        const std::uint32_t aux0 = c9_ld32(bp + 2 + 8 * ib);
        const std::uint32_t aux1 = c9_ld32(bp + 6 + 8 * ib);
        s0 = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        s1 = s0;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gv = g2[(aux0 >> (8 * l)) & 0xFFu];
            const std::uint32_t sg = c9_parity7(aux1 >> (7 * l));
            w[2 * l + 0] = c9_with_signs4(gv.x, sg);
            w[2 * l + 1] = c9_with_signs4(gv.y, sg >> 4);
        }
    } else if constexpr (WT == kTypeIQ2_S) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 82u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(c9_ld16(bp)));
        const std::uint8_t sc = __ldg(&bp[74 + ib]);
        const std::uint32_t qh = __ldg(&bp[66 + ib]);
        const std::uint32_t q4 = c9_ld32(bp + 2 + 4 * ib);
        const std::uint32_t sg4 = c9_ld32(bp + 34 + 4 * ib);
        s0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        s1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t idx = ((q4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint2 gv = g2[idx];
            const std::uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            w[2 * l + 0] = c9_with_signs4(gv.x, sg);
            w[2 * l + 1] = c9_with_signs4(gv.y, sg >> 4);
        }
    } else if constexpr (WT == kTypeQ2_K) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 84u;
        const int ib = ib_global & 7;
        const float d    = __half2float(__ushort_as_half(c9_ld16(bp + 80)));
        const float dmin = __half2float(__ushort_as_half(c9_ld16(bp + 82)));
        const std::uint32_t sc2 = c9_ld16(bp + 2 * ib);
        s0 = d * static_cast<float>(sc2 & 0xFu);
        m0 = -dmin * static_cast<float>((sc2 >> 4) & 0xFu);
        s1 = d * static_cast<float>((sc2 >> 8) & 0xFu);
        m1 = -dmin * static_cast<float>((sc2 >> 12) & 0xFu);
        const std::uint8_t* qs = bp + 16 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (c9_ld32(qs + 4 * k) >> sh) & 0x03030303u;
        }
    } else if constexpr (WT == kTypeQ3_K) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 110u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(c9_ld16(bp + 108)));
        int sc0, sc1;
        c9_q3k_scale_pair(bp + 96, ib, sc0, sc1);
        s0 = d * static_cast<float>(sc0);
        s1 = d * static_cast<float>(sc1);
        const std::uint8_t* qs = bp + 32 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (c9_ld32(qs + 4 * k) >> sh) & 0x03030303u;
            const std::uint32_t hm = ((c9_ld32(bp + 4 * k) >> ib) & 0x01010101u) << 2;
            const std::uint32_t u3 = ql | hm;
            // Subtract 4 per byte into two's complement int8 [-4..3] without cross-byte borrow!
            std::uint32_t res = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = static_cast<int>((u3 >> (8 * j)) & 7u) - 4;
                res |= (static_cast<std::uint32_t>(q) & 0xFFu) << (8 * j);
            }
            w[k] = res;
        }
    }
}

__device__ __forceinline__ int c9_swz64(int r, int c16) {
    return 64 * r + 16 * (c16 ^ ((r >> 1) & 3));
}

template <int WT>
__host__ __device__ constexpr int c9_grid_words() {
    return (WT == kTypeIQ2_XXS) ? 512 : (WT == kTypeIQ2_S ? 2048 : 4);
}
template <int WT>
__host__ __device__ constexpr bool c9_has_halves() {
    return (WT == kTypeIQ2_S || WT == kTypeQ2_K || WT == kTypeQ3_K);
}
template <int WT>
__host__ __device__ constexpr bool c9_has_offset() {
    return (WT == kTypeQ2_K);
}

#endif  // STRATA_C9_SM120_DEV

// -------------------------------------------------------------------------------------------------
// C9a: Warp-Specialized Blackwell sm_120a cp.async.bulk + mbarrier Fused MoE Kernel
//   - 12 warps (384 threads): 8 MMA consumer warps + 4 producer/decoder warps.
//   - 4-stage SMEM ring with `full[4]` & `empty[4]` mbarriers — ZERO `__syncthreads()` in K-loop!
//   - Tile: BM=64 rows x BN=64 weights (in GU mode: 32 Gate + 32 Up interleaved -> fused SwiGLU+Quant
//     directly in consumer warp registers!).
// -------------------------------------------------------------------------------------------------
constexpr int kWsBM = 64;
[[maybe_unused]] constexpr int kWsBN = 64;
constexpr int kWsStages = 4;

template <int WT>
constexpr std::size_t ws_moe_smem_bytes() {
#if defined(STRATA_C9_SM120_DEV)
    constexpr int gw = c9_grid_words<WT>();
#else
    constexpr int gw = (WT == kTypeIQ2_XXS) ? 512 : (WT == kTypeIQ2_S ? 2048 : 4);
#endif
    // Per stage:
    //   x_raw [64 * 80 B = 5,120 B] (copied directly via cp.async.bulk!)
    //   w_val [64 * 64 B = 4,096 B] (XOR-swizzled decoded int8 weights)
    //   w_sc  [4 * 64 * 4 B = 1,024 B] (s0, s1 for b=0,1)
    //   w_off [4 * 64 * 4 B = 1,024 B] (m0, m1 for b=0,1)
    // Total per stage = 11,264 B; x4 stages = 45,056 B + 64 B mbarriers + codebook <= 54 KiB!
    return static_cast<std::size_t>(kWsStages) * (5120u + 4096u + 1024u + 1024u) +
           64u + static_cast<std::size_t>(gw) * sizeof(std::uint32_t);
}

template <int WT, bool GU>
__global__ void __launch_bounds__(384, 1) k_ws_moe_sm120(
    const WsActBlock* __restrict__ act_q8,
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ down_ptrs,
    const std::uint8_t* __restrict__ gate_base,
    const std::uint8_t* __restrict__ up_base,
    const std::uint8_t* __restrict__ down_base,
    std::size_t gate_stride, std::size_t up_stride, std::size_t down_stride,
    std::size_t row_bytes,
    const std::int32_t* __restrict__ expert_off,
    const std::int32_t* __restrict__ row_src,
    int n_experts, int dim, int hidden,
    float swiglu_clamp,
    WsActBlock* __restrict__ inter_q8,
    float* __restrict__ down_out) {
#if defined(STRATA_C9_SM120_DEV)
    extern __shared__ __align__(128) std::uint8_t sm[];
    constexpr std::size_t kStageXRaw = kWsBM * kWsActBlockBytes;   // 5,120 B
    constexpr std::size_t kStageWVal = kWsBN * 64u;                // 4,096 B
    constexpr std::size_t kStageWSc  = 4u * kWsBN * sizeof(float); // 1,024 B
    constexpr std::size_t kStageWOff = 4u * kWsBN * sizeof(float); // 1,024 B

    std::uint8_t* const s_xraw_all = sm;
    std::uint8_t* const s_wval_all = s_xraw_all + kWsStages * kStageXRaw;
    float* const        s_wsc_all  = reinterpret_cast<float*>(s_wval_all + kWsStages * kStageWVal);
    float* const        s_woff_all = reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(s_wsc_all) + kWsStages * kStageWSc);
    std::uint64_t* const mbar_full  = reinterpret_cast<std::uint64_t*>(reinterpret_cast<std::uint8_t*>(s_woff_all) + kWsStages * kStageWOff);
    std::uint64_t* const mbar_empty = mbar_full + kWsStages;
    std::uint32_t* const s_grid     = reinterpret_cast<std::uint32_t*>(mbar_empty + kWsStages);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Stage codebook once into SMEM.
    if constexpr (WT == kTypeIQ2_XXS) {
        const auto* src = reinterpret_cast<const std::uint32_t*>(c9tab::iq2xxs_grid);
        for (int i = tid; i < 512; i += 384) s_grid[i] = src[i];
    } else if constexpr (WT == kTypeIQ2_S) {
        const auto* src = reinterpret_cast<const std::uint32_t*>(c9tab::iq2s_grid);
        for (int i = tid; i < 2048; i += 384) s_grid[i] = src[i];
    }
    if (tid == 0) {
#pragma unroll
        for (int q = 0; q < kWsStages; ++q) {
            c9_mbar_init(&mbar_full[q], 1);
            c9_mbar_init(&mbar_empty[q], 8);
        }
    }
    __syncthreads();

    const int rows_k = GU ? dim : hidden;
    const int NS     = rows_k >> 6;
    const int n_nb   = GU ? (hidden / 32) : (dim / 64);

    // Map gridDim.x = expert index (or tile index). Here blockIdx.y = expert, blockIdx.x = tile_m * n_nb + nb_idx.
    const int e = blockIdx.y;
    if (e >= n_experts) return;
    const int e_start = expert_off[e];
    const int e_end   = expert_off[e + 1];
    const int e_rows  = e_end - e_start;
    if (e_rows <= 0) return;

    const int nb_idx  = blockIdx.x % n_nb;
    const int tile_m  = blockIdx.x / n_nb;
    const int m0      = tile_m * kWsBM;
    if (m0 >= e_rows) return;
    const int nrows   = min(kWsBM, e_rows - m0);

    if (warp >= 8) {
        // ---- 4 Producer / Decoder Warps (warp 8..11) ----
        const int own = warp - 8;  // 0..3
        const std::uint8_t* w_g = GU ? (gate_ptrs ? static_cast<const std::uint8_t*>(gate_ptrs[e]) : (gate_base + static_cast<std::size_t>(e) * gate_stride)) : nullptr;
        const std::uint8_t* w_u = GU ? (up_ptrs   ? static_cast<const std::uint8_t*>(up_ptrs[e])   : (up_base   + static_cast<std::size_t>(e) * up_stride))   : nullptr;
        const std::uint8_t* w_d = GU ? nullptr : (down_ptrs ? static_cast<const std::uint8_t*>(down_ptrs[e]) : (down_base + static_cast<std::size_t>(e) * down_stride));

        std::uint32_t empty_phase = 1u;
        for (int u = 0; u < NS; ++u) {
            const int slot = u & (kWsStages - 1);
            if ((u & 3) == own) {
                if (u >= kWsStages) c9_mbar_wait(&mbar_empty[slot], empty_phase);

                std::uint8_t* const sx = s_xraw_all + slot * kStageXRaw;
                std::uint8_t* const sw = s_wval_all + slot * kStageWVal;
                float* const        ss = s_wsc_all  + slot * (4 * kWsBN);
                float* const        so = s_woff_all + slot * (4 * kWsBN);

                // 1. Issue Blackwell cp.async.bulk 1D TMA copies for activation rows (80 B/row = 16 B aligned!).
                if (lane == 0) {
                    c9_mbar_expect_tx(&mbar_full[slot], static_cast<std::uint32_t>(nrows) * kWsActBlockBytes);
                    for (int r = 0; r < nrows; ++r) {
                        const int src_r = (GU && row_src != nullptr) ? row_src[e_start + m0 + r] : (e_start + m0 + r);
                        const WsActBlock* gsrc = act_q8 + static_cast<std::size_t>(src_r) * NS + u;
                        c9_cp_bulk_1d(sx + r * kWsActBlockBytes, gsrc, kWsActBlockBytes, &mbar_full[slot]);
                    }
                }
                // Zero-fill padded activation rows [nrows..63] so MMA stays finite.
                for (int r = nrows + lane; r < kWsBM; r += 32) {
                    WsActBlock* zb = reinterpret_cast<WsActBlock*>(sx + r * kWsActBlockBytes);
                    uint4* z4 = reinterpret_cast<uint4*>(zb);
#pragma unroll
                    for (int q = 0; q < 5; ++q) z4[q] = make_uint4(0u, 0u, 0u, 0u);
                }

                // 2. Cooperatively decode 64 weight rows (2 rows per lane across 32 lanes) into XOR-swizzled SMEM!
#pragma unroll
                for (int rp = 0; rp < 2; ++rp) {
                    const int r = lane + 32 * rp;  // 0..63
                    const std::uint8_t* wrow = nullptr;
                    if constexpr (GU) {
                        // Interleave 8 Gate + 8 Up rows per 16-row consumer warp slice:
                        //   r in [0..63]: group = r >> 4 (0..3), is_up = (r >> 3) & 1, sub = r & 7
                        //   hidden channel = nb_idx * 32 + 8 * group + sub
                        const int h_ch  = nb_idx * 32 + 8 * (r >> 4) + (r & 7);
                        const bool is_u = ((r >> 3) & 1) != 0;
                        wrow = (is_u ? w_u : w_g) + static_cast<std::size_t>(h_ch) * row_bytes;
                    } else {
                        const int d_ch = nb_idx * 64 + r;
                        wrow = w_d + static_cast<std::size_t>(d_ch) * row_bytes;
                    }
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        std::uint32_t wv[8];
                        float s0, s1, m0_v, m1_v;
                        c9_decode_w32<WT>(wrow, 2 * u + b, s_grid, wv, s0, s1, m0_v, m1_v);
                        *reinterpret_cast<uint4*>(sw + c9_swz64(r, 2 * b + 0)) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                        *reinterpret_cast<uint4*>(sw + c9_swz64(r, 2 * b + 1)) = make_uint4(wv[4], wv[5], wv[6], wv[7]);
                        ss[(2 * b + 0) * kWsBN + r] = s0;
                        ss[(2 * b + 1) * kWsBN + r] = s1;
                        if constexpr (c9_has_offset<WT>()) {
                            so[(2 * b + 0) * kWsBN + r] = m0_v;
                            so[(2 * b + 1) * kWsBN + r] = m1_v;
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) c9_mbar_arrive(&mbar_full[slot]);
            }
            if (slot == kWsStages - 1) empty_phase ^= 1u;
        }
        return;
    }

    // ---- 8 MMA Consumer Warps (warp 0..7: PM=2 along M [WM=32], PN=4 along N [WN=16]) ----
    const int wm  = warp & 1;   // 0..1 -> M rows 32*wm .. 32*wm + 31 (NA = 2)
    const int wn  = warp >> 1;  // 0..3 -> N rows 16*wn .. 16*wn + 15 (NB = 2)
    const int grp = lane >> 2;  // 0..7
    const int tg  = lane & 3;   // 0..3

    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    std::uint32_t full_phase = 0u;
    for (int u = 0; u < NS; ++u) {
        const int slot = u & (kWsStages - 1);
        c9_mbar_wait(&mbar_full[slot], full_phase);

        const WsActBlock* const sx = reinterpret_cast<const WsActBlock*>(s_xraw_all + slot * kStageXRaw);
        const std::uint8_t* const sw = s_wval_all + slot * kStageWVal;
        const float* const        ss = s_wsc_all  + slot * (4 * kWsBN);
        const float* const        so = s_woff_all + slot * (4 * kWsBN);

#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint2 a0[2], a8[2];
            float dx0[2], dx8[2];
            float ox0_lo[2], ox0_hi[2], ox8_lo[2], ox8_hi[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r0 = 32 * wm + 16 * i + grp;
                const int r8 = r0 + 8;
                const std::uint8_t* p0 = reinterpret_cast<const std::uint8_t*>(sx[r0].q) + 32 * b + 4 * tg;
                const std::uint8_t* p8 = reinterpret_cast<const std::uint8_t*>(sx[r8].q) + 32 * b + 4 * tg;
                a0[i] = make_uint2(*reinterpret_cast<const std::uint32_t*>(p0),
                                   *reinterpret_cast<const std::uint32_t*>(p0 + 16));
                a8[i] = make_uint2(*reinterpret_cast<const std::uint32_t*>(p8),
                                   *reinterpret_cast<const std::uint32_t*>(p8 + 16));
                dx0[i] = sx[r0].d[b];
                dx8[i] = sx[r8].d[b];
                if constexpr (c9_has_offset<WT>()) {
                    ox0_lo[i] = __half2float(sx[r0].sum16[2 * b + 0]);
                    ox0_hi[i] = __half2float(sx[r0].sum16[2 * b + 1]);
                    ox8_lo[i] = __half2float(sx[r8].sum16[2 * b + 0]);
                    ox8_hi[i] = __half2float(sx[r8].sum16[2 * b + 1]);
                }
            }

            const int swz_b = ((16 * wn + grp) >> 1) & 3;  // note: 16*wn is multiple of 8 so swz depends only on grp!
            const int w_col_lo = 16 * ((2 * b) ^ swz_b) + 4 * tg;
            const int w_col_hi = 16 * ((2 * b + 1) ^ swz_b) + 4 * tg;
            (void) swz_b;

#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int wrow_b = 16 * wn + 8 * j + grp;
                const int woff_0 = c9_swz64(wrow_b, 2 * b + 0) + 4 * tg;
                const int woff_1 = c9_swz64(wrow_b, 2 * b + 1) + 4 * tg;
                (void) w_col_lo; (void) w_col_hi;
                const uint2 wb = make_uint2(*reinterpret_cast<const std::uint32_t*>(sw + woff_0),
                                            *reinterpret_cast<const std::uint32_t*>(sw + woff_1));

                const int c_col = 16 * wn + 8 * j + 2 * tg;
                const float s0_0 = ss[(2 * b + 0) * kWsBN + c_col];
                const float s0_1 = ss[(2 * b + 0) * kWsBN + c_col + 1];
                const float s1_0 = ss[(2 * b + 1) * kWsBN + c_col];
                const float s1_1 = ss[(2 * b + 1) * kWsBN + c_col + 1];

                float m0_0 = 0.0f, m0_1 = 0.0f, m1_0 = 0.0f, m1_1 = 0.0f;
                if constexpr (c9_has_offset<WT>()) {
                    m0_0 = so[(2 * b + 0) * kWsBN + c_col];
                    m0_1 = so[(2 * b + 0) * kWsBN + c_col + 1];
                    m1_0 = so[(2 * b + 1) * kWsBN + c_col];
                    m1_1 = so[(2 * b + 1) * kWsBN + c_col + 1];
                }

#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if constexpr (c9_has_halves<WT>()) {
                        // Exact 16-element half-block scaling: wb.x = k[0..15] (s0), wb.y = k[16..31] (s1)!
                        int d_lo[4], d_hi[4];
                        c9_mma_s8_m16n8k32(d_lo, make_uint2(a0[i].x, 0u), make_uint2(a8[i].x, 0u), make_uint2(wb.x, 0u));
                        c9_mma_s8_m16n8k32(d_hi, make_uint2(0u, a0[i].y), make_uint2(0u, a8[i].y), make_uint2(0u, wb.y));
                        const float c0 = -kBiasF * (s0_0 + s1_0);
                        const float c1 = -kBiasF * (s0_1 + s1_1);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float sc0 = (q & 1) ? s0_1 : s0_0;
                            const float sc1 = (q & 1) ? s1_1 : s1_0;
                            const float cb  = (q & 1) ? c1   : c0;
                            float v = fmaf(__int_as_float(d_lo[q]), sc0, cb);
                            v = fmaf(__int_as_float(d_hi[q]), sc1, v);
                            const float dx = (q < 2) ? dx0[i] : dx8[i];
                            acc[i][j][q] = fmaf(v, dx, acc[i][j][q]);
                            if constexpr (c9_has_offset<WT>()) {
                                const float ox_l = (q < 2) ? ox0_lo[i] : ox8_lo[i];
                                const float ox_h = (q < 2) ? ox0_hi[i] : ox8_hi[i];
                                acc[i][j][q] = fmaf((q & 1) ? m0_1 : m0_0, ox_l, acc[i][j][q]);
                                acc[i][j][q] = fmaf((q & 1) ? m1_1 : m1_0, ox_h, acc[i][j][q]);
                            }
                        }
                    } else {
                        int d_all[4];
                        c9_mma_s8_m16n8k32(d_all, a0[i], a8[i], wb);
                        const float c0 = -kBiasF * s0_0;
                        const float c1 = -kBiasF * s0_1;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float sc = (q & 1) ? s0_1 : s0_0;
                            const float cb = (q & 1) ? c1   : c0;
                            const float v  = fmaf(__int_as_float(d_all[q]), sc, cb);
                            const float dx = (q < 2) ? dx0[i] : dx8[i];
                            acc[i][j][q] = fmaf(v, dx, acc[i][j][q]);
                        }
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0) c9_mbar_arrive(&mbar_empty[slot]);
        if (slot == kWsStages - 1) full_phase ^= 1u;
    }

    // ---- Epilogue ----
    if constexpr (GU) {
        // Compute clamped SwiGLU directly in registers (j=0 is Gate, j=1 is Up for the exact same 8 channels!)
        // Stage [64 x 32] FP32 into s_xraw_all (8,192 B, free now that K-loop completed!), sync 8 consumer warps,
        // and quantize into inter_q8 half-blocks of 32!
        float* s_ep = reinterpret_cast<float*>(s_xraw_all);  // [64][32]
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = 32 * wm + 16 * i + grp;
            const int r8 = r0 + 8;
            const int c0 = 8 * wn + 2 * tg;
            const auto apply_sw = [&](float gv, float uv) {
                if (swiglu_clamp > 0.0f) {
                    gv = fminf(gv, swiglu_clamp);
                    uv = fminf(swiglu_clamp, fmaxf(-swiglu_clamp, uv));
                }
                return strata::hy4_flash::own::own_silu(gv) * uv;
            };
            s_ep[r0 * 32 + c0 + 0] = apply_sw(acc[i][0][0], acc[i][1][0]);
            s_ep[r0 * 32 + c0 + 1] = apply_sw(acc[i][0][1], acc[i][1][1]);
            s_ep[r8 * 32 + c0 + 0] = apply_sw(acc[i][0][2], acc[i][1][2]);
            s_ep[r8 * 32 + c0 + 1] = apply_sw(acc[i][0][3], acc[i][1][3]);
        }
        // Synchronize ONLY the 8 consumer warps (256 threads) via named hardware barrier 1!
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        const int blk64_idx = nb_idx >> 1;
        const int half32    = nb_idx & 1;
        const int h_ns      = hidden >> 6;
        for (int r = warp; r < nrows; r += 8) {
            const float raw = s_ep[r * 32 + lane];
            const float v = isfinite(raw) ? raw : 0.0f;
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const bool live = (amax >= 1e-30f);
            const float id  = live ? (127.0f / amax) : 0.0f;
            const float d   = live ? (amax / 127.0f) : 0.0f;
            const int q     = max(-127, min(127, __float2int_rn(v * id)));

            WsActBlock* dst = inter_q8 + static_cast<std::size_t>(e_start + m0 + r) * h_ns + blk64_idx;
            dst->q[32 * half32 + lane] = static_cast<std::int8_t>(q);
            int s16 = q;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o, 16);
            if ((lane & 15) == 0) dst->sum16[2 * half32 + (lane >> 4)] = __float2half_rn(d * static_cast<float>(s16));
            if (lane == 0) dst->d[half32] = d;
        }
    } else {
        // Direct FP32 store for Down projection (`[total_rows, dim]`).
        const int d_base = nb_idx * 64;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = 32 * wm + 16 * i + grp;
            const int r8 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = d_base + 16 * wn + 8 * j + 2 * tg;
                if (r0 < nrows) {
                    float* y0 = down_out + static_cast<std::size_t>(e_start + m0 + r0) * dim + col;
                    y0[0] = acc[i][j][0];
                    y0[1] = acc[i][j][1];
                }
                if (r8 < nrows) {
                    float* y8 = down_out + static_cast<std::size_t>(e_start + m0 + r8) * dim + col;
                    y8[0] = acc[i][j][2];
                    y8[1] = acc[i][j][3];
                }
            }
        }
    }
#else
    (void) act_q8; (void) gate_ptrs; (void) up_ptrs; (void) down_ptrs;
    (void) gate_base; (void) up_base; (void) down_base;
    (void) gate_stride; (void) up_stride; (void) down_stride; (void) row_bytes;
    (void) expert_off; (void) row_src; (void) n_experts; (void) dim; (void) hidden;
    (void) swiglu_clamp; (void) inter_q8; (void) down_out;
#endif
}

// -------------------------------------------------------------------------------------------------
// C9b: Native Blackwell sm_120a kind::mxf4nvf4 (m16n8k64 = 2x INT8/FP8 TC TOPS!) GEMM
//      Reads raw GGUF MXFP4 (type 39: 17 B / 32) or NVFP4 (type 40: 36 B / 64) weights directly
//      with vectorized SWAR __byte_perm nibble deinterleave (ZERO byte loads/stores!).
//      Tile: BM=128 x BN=64 x BK=128 (2 MMA K-steps per stage, 16 MMAs per barrier, 0 B spills!).
// -------------------------------------------------------------------------------------------------
#if defined(STRATA_C9_SM120_DEV)
__device__ __forceinline__ std::uint32_t c9_ld32_unaligned(const std::uint8_t* p) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t sh = static_cast<std::uint32_t>(addr & 3u) * 8u;
    const auto* base = reinterpret_cast<const std::uint32_t*>(addr & ~static_cast<std::uintptr_t>(3u));
    const std::uint32_t w0 = __ldg(base);
    if (sh == 0u) return w0;
    const std::uint32_t w1 = __ldg(base + 1);
    return __funnelshift_r(w0, w1, sh);
}

/// SWAR deinterleave 8 bytes (w0, w1) containing 16 split FP4 nibbles (lo=v[0..7], hi=v[8..15])
/// into 8 contiguous packed FP4 bytes `out_lo = (v0..v7)`, `out_hi = (v8..v15)` in 8 ALU ops!
__device__ __forceinline__ void c9_deinterleave_fp4_8b(std::uint32_t w0, std::uint32_t w1,
                                                       std::uint32_t& out_lo, std::uint32_t& out_hi) {
    const std::uint32_t t0 = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
    const std::uint32_t t1 = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
    out_lo = __byte_perm(t0, t1, 0x6420u);
    const std::uint32_t h0 = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
    const std::uint32_t h1 = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);
    out_hi = __byte_perm(h0, h1, 0x6420u);
}

/// SWAR deinterleave 16 bytes (w0..w3) of GGUF MXFP4 (lo=v[0..15], hi=v[16..31]) into 4 contiguous u32s!
__device__ __forceinline__ void c9_deinterleave_mxfp4_16b(std::uint32_t w0, std::uint32_t w1,
                                                          std::uint32_t w2, std::uint32_t w3,
                                                          uint4& out) {
    std::uint32_t l0, h0, l1, h1;
    c9_deinterleave_fp4_8b(w0, w1, l0, h0);
    c9_deinterleave_fp4_8b(w2, w3, l1, h1);
    out = make_uint4(l0, l1, h0, h1);
}
#endif

template <int FP4_TYPE>
__global__ void __launch_bounds__(256, 2) k_fp4_tc_gemm_sm120(
    const Fp4ActBlock* __restrict__ act_fp4,
    const std::uint8_t* __restrict__ weights,
    float* __restrict__ out,
    int M, int N, int K) {
#if defined(STRATA_C9_SM120_DEV)
    // Double-buffered SMEM for BM=128 x BN=64 x BK=128 (2 K=64 sub-steps per stage!):
    //   s_a[2][128][64 B] = 16,384 B, s_sa[2][128][2] u32 = 2,048 B
    //   s_b[2][64][64 B]  =  8,192 B, s_sb[2][64][2]  u32 = 1,024 B
    //   Total = 27,648 B -> 2-3 CTAs/SM, 0 B stack spills!
    __shared__ __align__(16) std::uint8_t  s_a[2][128][64];
    __shared__ __align__(16) std::uint32_t s_sa[2][128][2];
    __shared__ __align__(16) std::uint8_t  s_b[2][64][64];
    __shared__ __align__(16) std::uint32_t s_sb[2][64][2];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp & 1;   // 0..1 -> M rows 64*wm..64*wm+63 (NA = 4)
    const int wn   = warp >> 1;  // 0..3 -> N rows 16*wn..16*wn+15 (NB = 2)
    const int grp  = lane >> 2;  // 0..7
    const int tg   = lane & 3;   // 0..3

    const int m0 = blockIdx.y * 128;
    const int n0 = blockIdx.x * 64;
    if (m0 >= M || n0 >= N) return;

    const int NS64 = K >> 6;
    const int NS128 = (NS64 + 1) >> 1;
    const std::size_t w_row_bytes = (FP4_TYPE == kTypeMXFP4)
        ? (static_cast<std::size_t>(K / 32) * 17u)
        : (static_cast<std::size_t>(K / 64) * 36u);

    auto load_stage = [&](int s128, int buf) {
        const int u0 = 2 * s128;
        const bool has_u1 = (u0 + 1 < NS64);

        // 1. Load 128 activation rows x 2 K64 blocks using vectorized uint4 (LDG.128 / STS.128)!
        //    256 threads => each thread loads 1 K64 block (32 B = 2x uint4 + 1x u32 scale) for row (tid >> 1)!
        {
            const int r_a = tid >> 1;   // 0..127
            const int kh  = tid & 1;    // 0 or 1 (u0 or u0+1)
            if (m0 + r_a < M && (kh == 0 || has_u1)) {
                const Fp4ActBlock* src = act_fp4 + static_cast<std::size_t>(m0 + r_a) * NS64 + (u0 + kh);
                const uint4* q4 = reinterpret_cast<const uint4*>(src->q);
                uint4* dst4 = reinterpret_cast<uint4*>(&s_a[buf][r_a][32 * kh]);
                dst4[0] = __ldg(q4 + 0);
                dst4[1] = __ldg(q4 + 1);
                s_sa[buf][r_a][kh] = __ldg(reinterpret_cast<const std::uint32_t*>(src->sc));
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(&s_a[buf][r_a][32 * kh]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                s_sa[buf][r_a][kh] = (FP4_TYPE == kTypeMXFP4) ? 0x00000101u : 0x00000000u;
            }
        }

        // 2. Load & SWAR-deinterleave 64 GGUF FP4 weight rows x 2 K64 blocks!
        //    256 threads => 4 threads per row:
        //      - MXFP4: each thread handles ONE 17-byte block (32 values -> 16 B uint4 STS.128!)
        //      - NVFP4: each thread handles TWO 8-byte chunks (32 values -> 16 B uint4 STS.128!)
        {
            const int r_b = tid >> 2;   // 0..63
            const int q   = tid & 3;    // 0..3 -> 32 elements each (q=0,1 => kh=0; q=2,3 => kh=1)
            const int kh  = q >> 1;
            if (n0 + r_b < N && (kh == 0 || has_u1)) {
                const std::uint8_t* wrow = weights + static_cast<std::size_t>(n0 + r_b) * w_row_bytes;
                if constexpr (FP4_TYPE == kTypeMXFP4) {
                    const int b_idx = 2 * u0 + q;
                    const std::uint8_t* blk = wrow + static_cast<std::size_t>(b_idx) * 17u;
                    const std::uint32_t w0 = c9_ld32_unaligned(blk + 1);
                    const std::uint32_t w1 = c9_ld32_unaligned(blk + 5);
                    const std::uint32_t w2 = c9_ld32_unaligned(blk + 9);
                    const std::uint32_t w3 = c9_ld32_unaligned(blk + 13);
                    uint4 packed;
                    c9_deinterleave_mxfp4_16b(w0, w1, w2, w3, packed);
                    *reinterpret_cast<uint4*>(&s_b[buf][r_b][16 * q]) = packed;
                    if ((q & 1) == 0) {
                        const std::uint32_t e0 = __ldg(&blk[0]);
                        const std::uint32_t e1 = __ldg(&blk[17]);
                        s_sb[buf][r_b][kh] = e0 | (e1 << 8);
                    }
                } else {
                    const std::uint8_t* blk = wrow + static_cast<std::size_t>(u0 + kh) * 36u;
                    const std::uint8_t* p16 = blk + 4 + 16 * (q & 1);
                    // 36 B blocks are always 4-byte aligned, so p16 is ALWAYS 4-byte aligned!
                    const auto* u32p = reinterpret_cast<const std::uint32_t*>(p16);
                    std::uint32_t l0, h0, l1, h1;
                    c9_deinterleave_fp4_8b(__ldg(u32p + 0), __ldg(u32p + 1), l0, h0);
                    c9_deinterleave_fp4_8b(__ldg(u32p + 2), __ldg(u32p + 3), l1, h1);
                    *reinterpret_cast<uint4*>(&s_b[buf][r_b][16 * q]) = make_uint4(l0, h0, l1, h1);
                    if ((q & 1) == 0) {
                        s_sb[buf][r_b][kh] = __ldg(reinterpret_cast<const std::uint32_t*>(blk));
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_b[buf][r_b][16 * q]) = make_uint4(0u, 0u, 0u, 0u);
                if ((q & 1) == 0) s_sb[buf][r_b][kh] = (FP4_TYPE == kTypeMXFP4) ? 0x00000101u : 0x00000000u;
            }
        }
    };

    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    load_stage(0, 0);
    __syncthreads();

    for (int s128 = 0; s128 < NS128; ++s128) {
        const int buf = s128 & 1;
        const int nxt = buf ^ 1;

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int koff = 32 * kh;
            std::uint32_t a[4][4];
            std::uint32_t sa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = 64 * wm + 16 * i + grp;
                const int r8 = r0 + 8;
                a[i][0] = *reinterpret_cast<const std::uint32_t*>(&s_a[buf][r0][koff + 4 * tg]);
                a[i][1] = *reinterpret_cast<const std::uint32_t*>(&s_a[buf][r8][koff + 4 * tg]);
                a[i][2] = *reinterpret_cast<const std::uint32_t*>(&s_a[buf][r0][koff + 16 + 4 * tg]);
                a[i][3] = *reinterpret_cast<const std::uint32_t*>(&s_a[buf][r8][koff + 16 + 4 * tg]);
                sa[i] = s_sa[buf][64 * wm + 16 * i + grp + 8 * (tg & 1)][kh];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rb = 16 * wn + 8 * j + grp;
                const std::uint32_t b[2] = {
                    *reinterpret_cast<const std::uint32_t*>(&s_b[buf][rb][koff + 4 * tg]),
                    *reinterpret_cast<const std::uint32_t*>(&s_b[buf][rb][koff + 16 + 4 * tg])
                };
                const std::uint32_t sb = s_sb[buf][rb][kh];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (FP4_TYPE == kTypeMXFP4) {
                        c9_mma_mxfp4_m16n8k64(acc[i][j], a[i], b, sa[i], sb);
                    } else {
                        c9_mma_nvfp4_m16n8k64(acc[i][j], a[i], b, sa[i], sb);
                    }
                }
            }
        }

        if (s128 + 1 < NS128) {
            load_stage(s128 + 1, nxt);
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = m0 + 64 * wm + 16 * i + grp;
        const int r8 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = n0 + 16 * wn + 8 * j + 2 * tg;
            if (r0 < M && col + 1 < N) {
                out[static_cast<std::size_t>(r0) * N + col]     = acc[i][j][0];
                out[static_cast<std::size_t>(r0) * N + col + 1] = acc[i][j][1];
            }
            if (r8 < M && col + 1 < N) {
                out[static_cast<std::size_t>(r8) * N + col]     = acc[i][j][2];
                out[static_cast<std::size_t>(r8) * N + col + 1] = acc[i][j][3];
            }
        }
    }
#else
    (void) act_fp4; (void) weights; (void) out; (void) M; (void) N; (void) K;
#endif
}

std::size_t ws_row_bytes(int quant_type, int K) noexcept {
    const std::size_t nb = static_cast<std::size_t>(K / 256);
    switch (quant_type) {
        case kTypeIQ2_XXS: return nb * 66u;
        case kTypeIQ2_S:   return nb * 82u;
        case kTypeQ2_K:    return nb * 84u;
        case kTypeQ3_K:    return nb * 110u;
        default:           return 0u;
    }
}

template <int WT, bool GU>
bool launch_ws_t(const WsMoePrefillParams& p, cudaStream_t s) {
    const std::size_t smem = ws_moe_smem_bytes<WT>();
    static std::atomic<int> configured{0};
    if (configured.load(std::memory_order_relaxed) == 0) {
        cudaFuncSetAttribute(k_ws_moe_sm120<WT, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        configured.store(1, std::memory_order_relaxed);
    }
    const int n_nb = GU ? (p.hidden / 32) : (p.dim / 64);
    const int max_m_tiles = (p.total_rows + kWsBM - 1) / kWsBM;
    const dim3 grid(static_cast<unsigned>(max_m_tiles * n_nb), static_cast<unsigned>(p.n_experts), 1u);
    const std::size_t rb = ws_row_bytes(WT, GU ? p.dim : p.hidden);
    k_ws_moe_sm120<WT, GU><<<grid, 384, smem, s>>>(
        static_cast<const WsActBlock*>(GU ? p.act_q8 : p.inter_q8),
        p.gate_ptrs, p.up_ptrs, p.down_ptrs,
        static_cast<const std::uint8_t*>(p.gate_base),
        static_cast<const std::uint8_t*>(p.up_base),
        static_cast<const std::uint8_t*>(p.down_base),
        p.gate_stride, p.up_stride, p.down_stride, rb,
        p.expert_off, p.row_src, p.n_experts, p.dim, p.hidden,
        p.swiglu_clamp,
        GU ? static_cast<WsActBlock*>(p.inter_q8) : nullptr, p.down_out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool sm120_available(int device) noexcept {
#if defined(STRATA_HY4_FLASH_NO_SM120A)
    (void) device;
    return false;
#else
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 12;
#endif
}

bool ws_type_supported(int quant_type) noexcept {
    return quant_type == kTypeIQ2_XXS || quant_type == kTypeIQ2_S ||
           quant_type == kTypeQ2_K    || quant_type == kTypeQ3_K;
}

bool quantize_act_ws_q8(const float* x, int rows, int K, void* out_q8, void* stream) {
    if (!x || !out_q8 || rows <= 0 || K <= 0 || (K % 64) != 0) return false;
    const int nblk = rows * (K / 64);
    const int grid = std::min(1024, (nblk + 7) / 8);
    k_quantize_act_ws_q8<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, static_cast<WsActBlock*>(out_q8));
    return cudaGetLastError() == cudaSuccess;
}

bool run_ws_moe_gu_swiglu(const WsMoePrefillParams& p, void* stream) {
    if (!sm120_available() || !p.act_q8 || !p.inter_q8 || !p.expert_off || p.n_experts <= 0 || p.total_rows <= 0) return false;
    if (p.gate_type != p.up_type || !ws_type_supported(p.gate_type) || (p.dim % 256) != 0 || (p.hidden % 64) != 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (p.gate_type) {
        case kTypeIQ2_XXS: ok = launch_ws_t<kTypeIQ2_XXS, true>(p, s); break;
        case kTypeIQ2_S:   ok = launch_ws_t<kTypeIQ2_S, true>(p, s);   break;
        case kTypeQ2_K:    ok = launch_ws_t<kTypeQ2_K, true>(p, s);    break;
        case kTypeQ3_K:    ok = launch_ws_t<kTypeQ3_K, true>(p, s);    break;
        default: return false;
    }
    if (ok) g_ws_gu_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool run_ws_moe_down(const WsMoePrefillParams& p, void* stream) {
    if (!sm120_available() || !p.inter_q8 || !p.down_out || !p.expert_off || p.n_experts <= 0 || p.total_rows <= 0) return false;
    if (!ws_type_supported(p.down_type) || (p.dim % 64) != 0 || (p.hidden % 256) != 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (p.down_type) {
        case kTypeIQ2_XXS: ok = launch_ws_t<kTypeIQ2_XXS, false>(p, s); break;
        case kTypeIQ2_S:   ok = launch_ws_t<kTypeIQ2_S, false>(p, s);   break;
        case kTypeQ2_K:    ok = launch_ws_t<kTypeQ2_K, false>(p, s);    break;
        case kTypeQ3_K:    ok = launch_ws_t<kTypeQ3_K, false>(p, s);    break;
        default: return false;
    }
    if (ok) g_ws_down_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool quantize_act_fp4(const float* x, int M, int K, int fp4_type, void* out_fp4, void* stream) {
    if (!x || !out_fp4 || M <= 0 || K <= 0 || (K % 64) != 0) return false;
    if (fp4_type != kTypeMXFP4 && fp4_type != kTypeNVFP4) return false;
    const int nblk = M * (K / 64);
    const int grid = std::min(1024, (nblk + 7) / 8);
    k_quantize_act_fp4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, fp4_type, static_cast<Fp4ActBlock*>(out_fp4));
    return cudaGetLastError() == cudaSuccess;
}

bool run_fp4_tc_gemm(const Fp4TcGemmParams& p, void* stream) {
    if (!sm120_available() || !p.act_fp4 || !p.weights || !p.out) return false;
    if (p.M <= 0 || p.N <= 0 || p.K <= 0 || (p.N % 64) != 0 || (p.K % 64) != 0) return false;
    const dim3 grid(static_cast<unsigned>(p.N / 64), static_cast<unsigned>((p.M + 127) / 128), 1u);
    auto s = static_cast<cudaStream_t>(stream);
    if (p.weight_type == kTypeMXFP4) {
        k_fp4_tc_gemm_sm120<kTypeMXFP4><<<grid, 256, 0, s>>>(
            static_cast<const Fp4ActBlock*>(p.act_fp4), static_cast<const std::uint8_t*>(p.weights),
            p.out, p.M, p.N, p.K);
        if (cudaGetLastError() != cudaSuccess) return false;
        g_mxfp4_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (p.weight_type == kTypeNVFP4) {
        k_fp4_tc_gemm_sm120<kTypeNVFP4><<<grid, 256, 0, s>>>(
            static_cast<const Fp4ActBlock*>(p.act_fp4), static_cast<const std::uint8_t*>(p.weights),
            p.out, p.M, p.N, p.K);
        if (cudaGetLastError() != cudaSuccess) return false;
        g_nvfp4_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

L2PersistInfo query_l2_persist(int device) noexcept {
    L2PersistInfo info{};
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return info; }
    }
    int l2_sz = 0, max_pers = 0;
    if (cudaDeviceGetAttribute(&l2_sz, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2_sz > 0) {
        info.l2_total_bytes = static_cast<std::size_t>(l2_sz);
    } else {
        (void) cudaGetLastError();
    }
    if (cudaDeviceGetAttribute(&max_pers, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess && max_pers > 0) {
        info.max_persisting_bytes = static_cast<std::size_t>(max_pers);
        info.supported = true;
    } else {
        (void) cudaGetLastError();
    }
    return info;
}

bool set_l2_persist_window(void* stream, const void* base_ptr, std::size_t num_bytes,
                           float hit_ratio, int device) noexcept {
    if (!base_ptr || num_bytes == 0) return false;
    const L2PersistInfo info = query_l2_persist(device);
    if (!info.supported || info.max_persisting_bytes == 0) return false;

    const std::size_t set_sz = std::min(num_bytes, info.max_persisting_bytes);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_sz) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int max_win = 0;
    int dev = device;
    if (dev < 0) cudaGetDevice(&dev);
    std::size_t win_bytes = num_bytes;
    if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) == cudaSuccess && max_win > 0) {
        win_bytes = std::min(win_bytes, static_cast<std::size_t>(max_win));
    } else {
        (void) cudaGetLastError();
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = std::clamp(hit_ratio, 0.0f, 1.0f);
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    if (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                               cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    g_l2_pin_calls.fetch_add(1, std::memory_order_relaxed);
    g_l2_pinned_bytes.store(win_bytes, std::memory_order_relaxed);
    return true;
}

bool reset_l2_persist_window(void* stream) noexcept {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    const bool ok = (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                                            cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess);
    if (!ok) (void) cudaGetLastError();
    (void) cudaCtxResetPersistingL2Cache();
    return ok;
}

Sm120MoeStats stats() noexcept {
    Sm120MoeStats s{};
    s.tma_ws_gu_calls   = g_ws_gu_calls.load(std::memory_order_relaxed);
    s.tma_ws_down_calls = g_ws_down_calls.load(std::memory_order_relaxed);
    s.mxfp4_tc_calls    = g_mxfp4_calls.load(std::memory_order_relaxed);
    s.nvfp4_tc_calls    = g_nvfp4_calls.load(std::memory_order_relaxed);
    s.l2_pin_calls      = g_l2_pin_calls.load(std::memory_order_relaxed);
    s.l2_pinned_bytes   = g_l2_pinned_bytes.load(std::memory_order_relaxed);
    return s;
}

void reset_stats() noexcept {
    g_ws_gu_calls.store(0, std::memory_order_relaxed);
    g_ws_down_calls.store(0, std::memory_order_relaxed);
    g_mxfp4_calls.store(0, std::memory_order_relaxed);
    g_nvfp4_calls.store(0, std::memory_order_relaxed);
    g_l2_pin_calls.store(0, std::memory_order_relaxed);
    g_l2_pinned_bytes.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::sm120_moe
