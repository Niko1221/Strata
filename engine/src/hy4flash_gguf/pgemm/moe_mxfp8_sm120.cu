// Clean-room Blackwell (sm_120a / sm_121a) MXFP8 mxf8f6f4 Tensor Core MoE Prefill for Hy4.1-Flash GGUF.
//
// Decodes IQ2_XXS, IQ2_S, Q2_K, Q3_K, IQ3_XXS, IQ3_S, Q4_K, Q6_K directly into E4M3 + UE8M0 micro-scales
// and executes:
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//
// Super-tile architecture:
//   - Big bucket (tiles128): WR=256 x TR=128 (4 warps W x 4 warps N, NB=4, XOR-swizzled 64B SMEM, 0 bank conflicts)
//   - Small bucket (tiles64): WR=256 x TR=64 (4 warps W x 4 warps N, NB=2, XOR-swizzled 64B SMEM)
//   - Fallback tile (dim/hidden % 256 != 0 but % 128 == 0): WR=128 x TR=128 (2 warps W x 8 warps N, NB=2)
//   - Fused Gate + Up + Clamped SwiGLU + in-register MXFP8 (E4M3 + UE8M0) quantization
//   - Coalesced SMEM-staged DM16 (FP16) and DM32 (FP32) down-projection epilogue
//   - Strictly guarded by #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
//     and runtime BW_BIG sm_120 (>= 160 SMs) recommendation check!
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "fused_moe_v2.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::hy4_flash::fused_moe_v2 {
namespace {

namespace qtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace qtab

[[maybe_unused]] constexpr int kAB         = kActBlockBytes;  // 80 bytes: 64 E4M3 + 2 UE8M0 + 14 pad
constexpr int kStepK      = 64;
constexpr int kNT         = 512;             // 16 warps
constexpr int kWR256      = 256;
constexpr int kWStride64  = 64;              // XOR-swizzled 64 B rows (0 padding, 0 bank conflicts)
constexpr int kAStride80  = 80;
[[maybe_unused]] constexpr int kDownEpB    = 1152;            // 8x36 FP32 per warp (aliases s_wqs)

__host__ __device__ constexpr int mxf_grid_words(int wt) {
    return wt == kTypeIQ2_XXS ? 512 :
           wt == kTypeIQ2_S   ? 2048 :
           wt == kTypeIQ3_XXS ? 256 :
           wt == kTypeIQ3_S   ? 512 : 4;
}

template <int WT_G, int WT_U, bool GU, int TR>
__host__ __device__ constexpr std::size_t mxf_v3_smem_bytes() {
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr int gw = MIXED ? (mxf_grid_words(WT_G) + mxf_grid_words(WT_U)) : mxf_grid_words(WT_G);
    return static_cast<std::size_t>(2 * kWR256 * kWStride64) +
           static_cast<std::size_t>(2 * TR * kAStride80) +
           static_cast<std::size_t>(2 * 2 * kWR256) +
           static_cast<std::size_t>(TR * sizeof(std::int32_t)) +
           static_cast<std::size_t>(gw * sizeof(std::uint32_t));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
#define STRATA_HY4_MXFP8_DEV 1
#endif

#if defined(STRATA_HY4_MXFP8_DEV)

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst_smem)), "l"(src_glob));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0()  { asm volatile("cp.async.wait_group 0;\n"); }

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], const void* src_smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(src_smem)));
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(float (&d)[4], const std::uint32_t (&a)[4],
                                                   std::uint32_t b0, std::uint32_t b1,
                                                   std::uint32_t sfa, std::uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ std::uint16_t ld16_g(const std::uint8_t* p) {
    return __ldg(reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ std::uint32_t ld32_g(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(ld16_g(p)) | (static_cast<std::uint32_t>(ld16_g(p + 2)) << 16);
}
__device__ __forceinline__ uint4 ld_u4_unaligned(const std::uint8_t* p) {
    return make_uint4(ld32_g(p), ld32_g(p + 4), ld32_g(p + 8), ld32_g(p + 12));
}
// Fast strictly-in-bounds 16-byte load for 2-byte aligned pointers (Q3_K 110B, Q2_K 84B).
// Uses 4x LDG.32 when 4B-aligned (100% of Q2_K, 50% of Q3_K) and 2x LDG.16 + 3x LDG.32 when 4k+2.
__device__ __forceinline__ uint4 ld_u4_al2(const std::uint8_t* p) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u) {
        const auto* u = reinterpret_cast<const std::uint32_t*>(p);
        return make_uint4(__ldg(u), __ldg(u + 1), __ldg(u + 2), __ldg(u + 3));
    }
    const std::uint32_t lo = static_cast<std::uint32_t>(ld16_g(p));
    const auto* u = reinterpret_cast<const std::uint32_t*>(p + 2);
    const std::uint32_t w0 = __ldg(u);
    const std::uint32_t w1 = __ldg(u + 1);
    const std::uint32_t w2 = __ldg(u + 2);
    const std::uint32_t hi = static_cast<std::uint32_t>(ld16_g(p + 14));
    return make_uint4(lo | (w0 << 16), __funnelshift_r(w0, w1, 16),
                      __funnelshift_r(w1, w2, 16), (w2 >> 16) | (hi << 16));
}

__device__ __forceinline__ std::uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    std::uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

__device__ __forceinline__ int swz64(int r, int col16) {
    return r * kWStride64 + ((col16 ^ (r & 3)) << 4);
}

__device__ __forceinline__ std::uint32_t sign4_to_e4m3_mask(std::uint32_t s4) {
    return ((s4 & 1u) << 7) | ((s4 & 2u) << 14) | ((s4 & 4u) << 21) | ((s4 & 8u) << 28);
}

__device__ __forceinline__ void amax_to_ue8m0(float amax, std::uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f && isfinite(amax)) {
        const float req = amax * (1.0f / 448.0f);
        const std::uint32_t u = __float_as_uint(req);
        int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = static_cast<std::uint8_t>(e + 127);
        inv = __uint_as_float(static_cast<std::uint32_t>(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}

__device__ __forceinline__ void split_scale_ue8m0(float scale, std::uint8_t& ue8m0, float& m_d) {
    const float a = fabsf(scale);
    const std::uint32_t u = __float_as_uint(a);
    const std::uint32_t exp_b = (u >> 23) & 0xFFu;
    if (exp_b == 0u || exp_b == 255u) {
        ue8m0 = 1u;
        m_d = 0.0f;
        return;
    }
    ue8m0 = static_cast<std::uint8_t>(exp_b);
    const std::uint32_t sign_bit = __float_as_uint(scale) & 0x80000000u;
    m_d = __uint_as_float(sign_bit | (u & 0x007FFFFFu) | 0x3F800000u);
}

__device__ __forceinline__ void q3k_scale_pair(const std::uint8_t* sc, int ib, int& sc0, int& sc1) {
    const std::uint32_t lo2 = ld16_g(sc + ((2 * ib) & 6));
    const std::uint32_t hi2 = ld16_g(sc + 8 + ((2 * ib) & 2));
    const int sh_lo = 4 * (ib >> 2);
    const int sh_hi = 2 * (ib >> 1);
    const int l0 = static_cast<int>((lo2 >> sh_lo) & 0xFu);
    const int l1 = static_cast<int>((lo2 >> (8 + sh_lo)) & 0xFu);
    const int h0 = static_cast<int>((hi2 >> sh_hi) & 0x3u);
    const int h1 = static_cast<int>((hi2 >> (8 + sh_hi)) & 0x3u);
    sc0 = (l0 | (h0 << 4)) - 32;
    sc1 = (l1 | (h1 << 4)) - 32;
}

__device__ __forceinline__ void k4_unpack_hdr16(uint4 hdr, int ib, float& d_out, float& m_out) {
    const float d_sup = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hdr.x & 0xFFFFu)));
    const float m_sup = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hdr.x >> 16)));
    const int sh = (ib & 3) << 3;
    const std::uint32_t b0 = (hdr.y >> sh) & 0xFFu;
    const std::uint32_t b1 = (hdr.z >> sh) & 0xFFu;
    std::uint32_t sc, mn;
    if (ib < 4) {
        sc = b0 & 63u;
        mn = b1 & 63u;
    } else {
        const std::uint32_t b2 = (hdr.w >> sh) & 0xFFu;
        sc = (b2 & 0xFu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
    d_out = d_sup * static_cast<float>(sc);
    m_out = m_sup * static_cast<float>(mn);
}

__device__ __forceinline__ void decode_q4k_regs(uint4 hdr, uint4 qs0, uint4 qs1, int ib,
                                                uint4& q0, uint4& q1, std::uint8_t& sc_out) {
    float d, m;
    k4_unpack_hdr16(hdr, ib, d, m);
    const float amax = fmaxf(fabsf(15.0f * d - m), fabsf(m));
    float inv = 0.0f;
    amax_to_ue8m0(amax, sc_out, inv);
    const float ds = d * inv;
    const float ms = -m * inv;
    const int sh = (ib & 1) ? 4 : 0;
    const std::uint32_t raw[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
    std::uint32_t out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const std::uint32_t r = raw[k];
        out[k] = pack_e4m3x4(fmaf(ds, static_cast<float>((r >> sh) & 15u), ms),
                             fmaf(ds, static_cast<float>((r >> (8 + sh)) & 15u), ms),
                             fmaf(ds, static_cast<float>((r >> (16 + sh)) & 15u), ms),
                             fmaf(ds, static_cast<float>((r >> (24 + sh)) & 15u), ms));
    }
    q0 = make_uint4(out[0], out[1], out[2], out[3]);
    q1 = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void decode_q3k_regs(const std::uint8_t* bp, int ib, uint4 qs0, uint4 qs1,
                                                uint4 hm0, uint4 hm1, uint4& q0, uint4& q1,
                                                std::uint8_t& out_ue8m0) {
    const float d = __half2float(__ushort_as_half(ld16_g(bp + 108)));
    int sc0, sc1;
    q3k_scale_pair(bp + 96, ib, sc0, sc1);
    const float d0 = d * static_cast<float>(sc0);
    const float d1 = d * static_cast<float>(sc1);
    const float amax = 4.0f * fmaxf(fabsf(d0), fabsf(d1));
    float inv = 0.0f;
    amax_to_ue8m0(amax, out_ue8m0, inv);
    const float m0 = d0 * inv;
    const float m1 = d1 * inv;
    const int sh = 2 * (ib & 3);
    const std::uint32_t qv[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
    const std::uint32_t hv[8] = {hm0.x, hm0.y, hm0.z, hm0.w, hm1.x, hm1.y, hm1.z, hm1.w};
    std::uint32_t out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const std::uint32_t ql = (qv[k] >> sh) & 0x03030303u;
        const std::uint32_t hm = ((hv[k] >> ib) & 0x01010101u) << 2;
        const std::uint32_t r4 = ql | hm;
        const float m = (k < 4) ? m0 : m1;
        out[k] = pack_e4m3x4(m * static_cast<float>(static_cast<int>(r4 & 7u) - 4),
                             m * static_cast<float>(static_cast<int>((r4 >> 8) & 7u) - 4),
                             m * static_cast<float>(static_cast<int>((r4 >> 16) & 7u) - 4),
                             m * static_cast<float>(static_cast<int>((r4 >> 24) & 7u) - 4));
    }
    q0 = make_uint4(out[0], out[1], out[2], out[3]);
    q1 = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void decode_q2k_regs(const std::uint8_t* bp, int ib, uint4 qs0, uint4 qs1,
                                                uint4& q0, uint4& q1, std::uint8_t& out_ue8m0) {
    const std::uint32_t dd = ((reinterpret_cast<std::uintptr_t>(bp) & 3u) == 0u)
                                 ? __ldg(reinterpret_cast<const std::uint32_t*>(bp + 80))
                                 : ld32_g(bp + 80);
    const float d    = __half2float(__ushort_as_half(static_cast<std::uint16_t>(dd & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(dd >> 16)));
    const std::uint32_t sc2 = ld16_g(bp + 2 * ib);
    const float d0 = d * static_cast<float>(sc2 & 0xFu);
    const float m0 = dmin * static_cast<float>((sc2 >> 4) & 0xFu);
    const float d1 = d * static_cast<float>((sc2 >> 8) & 0xFu);
    const float m1 = dmin * static_cast<float>((sc2 >> 12) & 0xFu);
    const float amax = fmaxf(fmaxf(fabsf(3.0f * d0 - m0), fabsf(m0)),
                             fmaxf(fabsf(3.0f * d1 - m1), fabsf(m1)));
    float inv = 0.0f;
    amax_to_ue8m0(amax, out_ue8m0, inv);
    const float ds0 = d0 * inv, ms0 = -m0 * inv;
    const float ds1 = d1 * inv, ms1 = -m1 * inv;
    const int sh = 2 * (ib & 3);
    const std::uint32_t qv[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
    std::uint32_t out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const std::uint32_t r = qv[k] >> sh;
        const float ds = (k < 4) ? ds0 : ds1;
        const float ms = (k < 4) ? ms0 : ms1;
        out[k] = pack_e4m3x4(fmaf(ds, static_cast<float>(r & 3u), ms),
                             fmaf(ds, static_cast<float>((r >> 8) & 3u), ms),
                             fmaf(ds, static_cast<float>((r >> 16) & 3u), ms),
                             fmaf(ds, static_cast<float>((r >> 24) & 3u), ms));
    }
    q0 = make_uint4(out[0], out[1], out[2], out[3]);
    q1 = make_uint4(out[4], out[5], out[6], out[7]);
}

template <int WT>
__device__ __forceinline__ void load_mxf_grid(std::uint32_t* s_grid, int tid) {
    if constexpr (WT == kTypeIQ2_XXS) {
        const auto* src = reinterpret_cast<const std::uint32_t*>(qtab::iq2xxs_grid);
        if (tid < 512) s_grid[tid] = src[tid];
    } else if constexpr (WT == kTypeIQ2_S) {
        const auto* src = reinterpret_cast<const std::uint32_t*>(qtab::iq2s_grid);
        for (int i = tid; i < 2048; i += kNT) s_grid[i] = src[i];
    } else if constexpr (WT == kTypeIQ3_XXS) {
        if (tid < 256) s_grid[tid] = qtab::iq3xxs_grid[tid];
    } else if constexpr (WT == kTypeIQ3_S) {
        if (tid < 512) s_grid[tid] = qtab::iq3s_grid[tid];
    }
}

// Decode one 32-weight sub-block `ib_global` directly into 32 E4M3 bytes (q0, q1) + 1 UE8M0 micro-scale!
template <int WT>
__device__ __forceinline__ void decode_block32_mxfp8(const std::uint8_t* row, int ib_global,
                                                     const std::uint32_t* s_grid,
                                                     uint4& q0, uint4& q1, std::uint8_t& out_ue8m0) {
    if constexpr (WT == kTypeIQ2_XXS) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 66u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp)));
        const std::uint32_t aux0 = ld32_g(bp + 2 + 8 * ib);
        const std::uint32_t aux1 = ld32_g(bp + 6 + 8 * ib);
        float m_d = 0.0f;
        split_scale_ue8m0(d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f, out_ue8m0, m_d);
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        std::uint32_t out[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gv = g2[(aux0 >> (8 * l)) & 0xFFu];
            const std::uint32_t v = (aux1 >> (7 * l)) & 127u;
            const std::uint32_t sg = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            const std::uint32_t e0 = pack_e4m3x4(
                m_d * static_cast<float>(gv.x & 0xFFu), m_d * static_cast<float>((gv.x >> 8) & 0xFFu),
                m_d * static_cast<float>((gv.x >> 16) & 0xFFu), m_d * static_cast<float>((gv.x >> 24) & 0xFFu));
            const std::uint32_t e1 = pack_e4m3x4(
                m_d * static_cast<float>(gv.y & 0xFFu), m_d * static_cast<float>((gv.y >> 8) & 0xFFu),
                m_d * static_cast<float>((gv.y >> 16) & 0xFFu), m_d * static_cast<float>((gv.y >> 24) & 0xFFu));
            out[2 * l + 0] = e0 ^ sign4_to_e4m3_mask(sg);
            out[2 * l + 1] = e1 ^ sign4_to_e4m3_mask(sg >> 4);
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeIQ2_S) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 82u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp)));
        const std::uint8_t sc = __ldg(&bp[74 + ib]);
        const std::uint32_t qh = __ldg(&bp[66 + ib]);
        const std::uint32_t q4 = ld32_g(bp + 2 + 4 * ib);
        const std::uint32_t sg4 = ld32_g(bp + 34 + 4 * ib);
        const float d0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        const float d1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const float amax = fmaxf(fabsf(d0), fabsf(d1)) * 43.0f;
        float inv = 0.0f;
        amax_to_ue8m0(amax, out_ue8m0, inv);
        const float m0 = d0 * inv;
        const float m1 = d1 * inv;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        std::uint32_t out[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float m = (l < 2) ? m0 : m1;
            const std::uint32_t idx = ((q4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint2 gv = g2[idx];
            const std::uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const std::uint32_t e0 = pack_e4m3x4(
                m * static_cast<float>(gv.x & 0xFFu), m * static_cast<float>((gv.x >> 8) & 0xFFu),
                m * static_cast<float>((gv.x >> 16) & 0xFFu), m * static_cast<float>((gv.x >> 24) & 0xFFu));
            const std::uint32_t e1 = pack_e4m3x4(
                m * static_cast<float>(gv.y & 0xFFu), m * static_cast<float>((gv.y >> 8) & 0xFFu),
                m * static_cast<float>((gv.y >> 16) & 0xFFu), m * static_cast<float>((gv.y >> 24) & 0xFFu));
            out[2 * l + 0] = e0 ^ sign4_to_e4m3_mask(sg);
            out[2 * l + 1] = e1 ^ sign4_to_e4m3_mask(sg >> 4);
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeQ2_K) {
        // block_q2_K (84 B): scales[16] at 0, qs[64] at 16, d at 80, dmin at 82.
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 84u;
        const int ib = ib_global & 7;
        const float d    = __half2float(__ushort_as_half(ld16_g(bp + 80)));
        const float dmin = __half2float(__ushort_as_half(ld16_g(bp + 82)));
        const std::uint32_t sc2 = ld16_g(bp + 2 * ib);
        const float d0 = d * static_cast<float>(sc2 & 0xFu);
        const float m0 = dmin * static_cast<float>((sc2 >> 4) & 0xFu);
        const float d1 = d * static_cast<float>((sc2 >> 8) & 0xFu);
        const float m1 = dmin * static_cast<float>((sc2 >> 12) & 0xFu);
        const float amax = fmaxf(fmaxf(fabsf(3.0f * d0 - m0), fabsf(m0)),
                                 fmaxf(fabsf(3.0f * d1 - m1), fabsf(m1)));
        float inv = 0.0f;
        amax_to_ue8m0(amax, out_ue8m0, inv);
        const float ds0 = d0 * inv, ms0 = -m0 * inv;
        const float ds1 = d1 * inv, ms1 = -m1 * inv;
        const std::uint8_t* qs = bp + 16 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
        std::uint32_t out[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t r = ld32_g(qs + 4 * k) >> sh;
            const float ds = (k < 4) ? ds0 : ds1;
            const float ms = (k < 4) ? ms0 : ms1;
            out[k] = pack_e4m3x4(fmaf(ds, static_cast<float>(r & 3u), ms),
                                 fmaf(ds, static_cast<float>((r >> 8) & 3u), ms),
                                 fmaf(ds, static_cast<float>((r >> 16) & 3u), ms),
                                 fmaf(ds, static_cast<float>((r >> 24) & 3u), ms));
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeQ3_K) {
        // block_q3_K (110 B): hmask[32] at 0, qs[64] at 32, scales[12] at 96, d at 108.
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 110u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp + 108)));
        int sc0, sc1;
        q3k_scale_pair(bp + 96, ib, sc0, sc1);
        const float d0 = d * static_cast<float>(sc0);
        const float d1 = d * static_cast<float>(sc1);
        const float amax = 4.0f * fmaxf(fabsf(d0), fabsf(d1));
        float inv = 0.0f;
        amax_to_ue8m0(amax, out_ue8m0, inv);
        const float m0 = d0 * inv;
        const float m1 = d1 * inv;
        const std::uint8_t* qs = bp + 32 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
        std::uint32_t out[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (ld32_g(qs + 4 * k) >> sh) & 0x03030303u;
            const std::uint32_t hm = ((ld32_g(bp + 4 * k) >> ib) & 0x01010101u) << 2;
            const std::uint32_t r4 = ql | hm;
            const float m = (k < 4) ? m0 : m1;
            out[k] = pack_e4m3x4(m * static_cast<float>(static_cast<int>(r4 & 7u) - 4),
                                 m * static_cast<float>(static_cast<int>((r4 >> 8) & 7u) - 4),
                                 m * static_cast<float>(static_cast<int>((r4 >> 16) & 7u) - 4),
                                 m * static_cast<float>(static_cast<int>((r4 >> 24) & 7u) - 4));
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeIQ3_XXS) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 98u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp)));
        const std::uint32_t aux32 = ld32_g(bp + 66 + 4 * ib);
        const std::uint32_t q_lo  = ld32_g(bp + 2 + 8 * ib);
        const std::uint32_t q_hi  = ld32_g(bp + 6 + 8 * ib);
        float m_d = 0.0f;
        split_scale_ue8m0(d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f, out_ue8m0, m_d);
        std::uint32_t out[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t q4 = (l < 2) ? q_lo : q_hi;
            const int sh = 16 * (l & 1);
            const std::uint32_t g0 = s_grid[(q4 >> sh) & 0xFFu];
            const std::uint32_t g1 = s_grid[(q4 >> (sh + 8)) & 0xFFu];
            const std::uint32_t v  = (aux32 >> (7 * l)) & 127u;
            const std::uint32_t sg = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            const std::uint32_t e0 = pack_e4m3x4(
                m_d * static_cast<float>(g0 & 0xFFu), m_d * static_cast<float>((g0 >> 8) & 0xFFu),
                m_d * static_cast<float>((g0 >> 16) & 0xFFu), m_d * static_cast<float>((g0 >> 24) & 0xFFu));
            const std::uint32_t e1 = pack_e4m3x4(
                m_d * static_cast<float>(g1 & 0xFFu), m_d * static_cast<float>((g1 >> 8) & 0xFFu),
                m_d * static_cast<float>((g1 >> 16) & 0xFFu), m_d * static_cast<float>((g1 >> 24) & 0xFFu));
            out[2 * l + 0] = e0 ^ sign4_to_e4m3_mask(sg);
            out[2 * l + 1] = e1 ^ sign4_to_e4m3_mask(sg >> 4);
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeIQ3_S) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 110u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp)));
        const int sc = (__ldg(&bp[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xF;
        float m_d = 0.0f;
        split_scale_ue8m0(d * static_cast<float>(1 + 2 * sc), out_ue8m0, m_d);
        const std::uint32_t qh   = __ldg(&bp[66 + ib]);
        const std::uint32_t q_lo = ld32_g(bp + 2 + 8 * ib);
        const std::uint32_t q_hi = ld32_g(bp + 6 + 8 * ib);
        const std::uint32_t sg4  = ld32_g(bp + 74 + 4 * ib);
        std::uint32_t out[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t q4 = (l < 2) ? q_lo : q_hi;
            const int sh = 16 * (l & 1);
            const std::uint32_t g0 = s_grid[((q4 >> sh) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)];
            const std::uint32_t g1 = s_grid[((q4 >> (sh + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u)];
            const std::uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const std::uint32_t e0 = pack_e4m3x4(
                m_d * static_cast<float>(g0 & 0xFFu), m_d * static_cast<float>((g0 >> 8) & 0xFFu),
                m_d * static_cast<float>((g0 >> 16) & 0xFFu), m_d * static_cast<float>((g0 >> 24) & 0xFFu));
            const std::uint32_t e1 = pack_e4m3x4(
                m_d * static_cast<float>(g1 & 0xFFu), m_d * static_cast<float>((g1 >> 8) & 0xFFu),
                m_d * static_cast<float>((g1 >> 16) & 0xFFu), m_d * static_cast<float>((g1 >> 24) & 0xFFu));
            out[2 * l + 0] = e0 ^ sign4_to_e4m3_mask(sg);
            out[2 * l + 1] = e1 ^ sign4_to_e4m3_mask(sg >> 4);
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    } else if constexpr (WT == kTypeQ4_K) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 144u;
        const int ib = ib_global & 7;
        const uint4 hdr = ld_u4_unaligned(bp);
        const std::uint8_t* qs = bp + 16 + 32 * (ib >> 1);
        decode_q4k_regs(hdr, ld_u4_unaligned(qs), ld_u4_unaligned(qs + 16), ib, q0, q1, out_ue8m0);
    } else if constexpr (WT == kTypeQ6_K) {
        const std::uint8_t* bp = row + static_cast<std::size_t>(ib_global >> 3) * 210u;
        const int ib = ib_global & 7;
        const float d = __half2float(__ushort_as_half(ld16_g(bp + 208)));
        const float d0 = d * static_cast<float>(static_cast<std::int8_t>(__ldg(&bp[192 + 2 * ib])));
        const float d1 = d * static_cast<float>(static_cast<std::int8_t>(__ldg(&bp[192 + 2 * ib + 1])));
        float inv = 0.0f;
        amax_to_ue8m0(32.0f * fmaxf(fabsf(d0), fabsf(d1)), out_ue8m0, inv);
        const std::uint8_t* ql_base = bp + 64 * (ib >> 2) + 32 * (ib & 1);
        const std::uint8_t* qh_base = bp + 128 + 32 * (ib >> 2);
        const int lo_shift = 4 * ((ib >> 1) & 1);
        const int hi_shift = 2 * (ib & 3);
        std::uint32_t out[8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float ds = (half ? d1 : d0) * inv;
            const std::uint8_t* ql = ql_base + 16 * half;
            const std::uint8_t* qh = qh_base + 16 * half;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t l = ld32_g(ql + 4 * k);
                const std::uint32_t h = ld32_g(qh + 4 * k);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q = static_cast<int>((l >> (8 * j + lo_shift)) & 15u) |
                                  static_cast<int>(((h >> (8 * j + hi_shift)) & 3u) << 4);
                    v[j] = ds * static_cast<float>(q - 32);
                }
                out[4 * half + k] = pack_e4m3x4(v[0], v[1], v[2], v[3]);
            }
        }
        q0 = make_uint4(out[0], out[1], out[2], out[3]);
        q1 = make_uint4(out[4], out[5], out[6], out[7]);
    }
}

__device__ __forceinline__ const std::uint8_t* mxf_resolve_gate(const WeightSource& ws, int e) {
    if (ws.gate_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.gate_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]);
    return static_cast<const std::uint8_t*>(ws.gate_base) + static_cast<std::size_t>(e) * ws.gate_stride;
}
__device__ __forceinline__ const std::uint8_t* mxf_resolve_up(const WeightSource& ws, int e) {
    if (ws.up_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.up_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_up_off;
    return static_cast<const std::uint8_t*>(ws.up_base) + static_cast<std::size_t>(e) * ws.up_stride;
}
__device__ __forceinline__ const std::uint8_t* mxf_resolve_down(const WeightSource& ws, int e) {
    if (ws.down_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.down_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_down_off;
    return static_cast<const std::uint8_t*>(ws.down_base) + static_cast<std::size_t>(e) * ws.down_stride;
}

#endif  // STRATA_HY4_MXFP8_DEV

// ---------------------------------------------------------------------------------------------------------------
// 1x Token Quantization into MXFP8 (E4M3 + UE8M0, AB=80 bytes per 64 values)

__global__ void __launch_bounds__(256)
quant_tokens_mxfp8_k(const float* __restrict__ x, std::int64_t nblk, std::uint8_t* __restrict__ xa) {
#if defined(STRATA_HY4_MXFP8_DEV)
    const int lane = threadIdx.x & 31;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * 8;
    for (std::int64_t w = static_cast<std::int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float* xb = x + w * kStepK;
        const float r0 = xb[lane];
        const float r1 = xb[32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        std::uint8_t sc0 = 1u, sc1 = 1u;
        float inv0 = 0.0f, inv1 = 0.0f;
        amax_to_ue8m0(a0, sc0, inv0);
        amax_to_ue8m0(a1, sc1, inv1);
        std::uint8_t* out = xa + w * kAB;
        const float q0f = v0 * inv0;
        const float q1f = v1 * inv1;
        const __nv_fp8_e4m3 q0(isfinite(q0f) ? q0f : 0.0f);
        const __nv_fp8_e4m3 q1(isfinite(q1f) ? q1f : 0.0f);
        out[lane]      = q0.__x;
        out[32 + lane] = q1.__x;
        if (lane == 0) {
            out[64] = sc0;
            out[65] = sc1;
        }
    }
#else
    (void) x; (void) nblk; (void) xa;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Blackwell MXFP8 Super-Tile Kernel (WR=256 x TR=128 [NB=4] OR WR=256 x TR=64 [NB=2])

template <int WT_G, int WT_U, bool GU, int TR, bool DM16 = false>
__global__ void __launch_bounds__(kNT, 1)
moe_mxfp8_sm120_kernel(WeightSource ws_src, GroupTables tb, int e0, int e1, int dim, int hidden,
                       std::size_t g_row_bytes, std::size_t u_row_bytes, std::size_t d_row_bytes,
                       const std::uint8_t* __restrict__ act, std::uint8_t* __restrict__ ha_out,
                       void* __restrict__ dm_out, float swiglu_clamp) {
#if defined(STRATA_HY4_MXFP8_DEV)
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr int NB = TR / 32;  // 4 warps along N: TR=128 => NB=4 (32 rows/warp), TR=64 => NB=2 (16 rows/warp)
    static_assert(NB == 2 || NB == 4, "TR must be 64 or 128");
    static_assert(static_cast<std::size_t>(kNT / 32) * kDownEpB <= static_cast<std::size_t>(2 * kWR256 * kWStride64),
                  "down epilogue staging must fit inside s_wqs");

    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* const s_wqs    = smem;                                       // [2][256 * 64] = 32,768 B
    std::uint8_t* const s_aqs    = s_wqs + 2 * kWR256 * kWStride64;            // [2][TR  * 80]
    std::uint8_t* const s_wsc    = s_aqs + 2 * TR * kAStride80;                // [2][2][256]   =  1,024 B
    std::int32_t* const s_row    = reinterpret_cast<std::int32_t*>(s_wsc + 2 * 2 * kWR256); // [TR]
    std::uint32_t* const s_grid_g = reinterpret_cast<std::uint32_t*>(s_row + TR);
    std::uint32_t* const s_grid_u = s_grid_g + mxf_grid_words(WT_G);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wf     = warp & 3;               // 0..3: 64 weight rows each -> WR=256
    const int wn     = warp >> 2;              // 0..3: 8*NB routed rows each -> TR
    const int nb0    = (8 * NB) * wn;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int dec_r  = tid >> 1;               // 0..255 weight rows
    const int dec_sb = tid & 1;                // 0..1 sub-blocks of 32 per stage
    const bool is_up = GU && ((dec_r & 8) != 0);
    const int w_dst0 = swz64(dec_r, 2 * dec_sb);
    const int w_dst1 = swz64(dec_r, 2 * dec_sb + 1);

    const int a_row  = 64 * wf + 8 * (lm & 1) + l8;
    const int a_off0 = swz64(a_row, lm >> 1);
    const int a_off1 = swz64(a_row, 2 + (lm >> 1));
    const int b_off  = (nb0 + 8 * (lm >> 1) + l8) * kAStride80 + 16 * (lm & 1);

    load_mxf_grid<WT_G>(s_grid_g, tid);
    if constexpr (MIXED) load_mxf_grid<WT_U>(s_grid_u, tid);
    __syncthreads();

    const int rows_k      = GU ? dim : hidden;
    const int rows_n      = GU ? (2 * hidden) : dim;
    const int NS          = rows_k >> 6;
    const int NFB         = rows_n / kWR256;
    const std::size_t ACT_ROW_B = static_cast<std::size_t>(NS) * kAB;
    const std::size_t H_ROW_B   = static_cast<std::size_t>(hidden >> 6) * kAB;

    const std::int32_t* ts_arr = (TR == 128) ? tb.ts128 : tb.ts64;
    const int2* tiles_arr      = reinterpret_cast<const int2*>((TR == 128) ? tb.tiles128 : tb.tiles64);
    const int t0    = ts_arr[e0];
    const int nwork = (ts_arr[e1] - t0) * NFB;
    if (nwork <= 0) return;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl    = tiles_arr[t0 + w / NFB];
        const int  fb    = w % NFB;
        const int  e     = tl.x;
        const int  row0  = tl.y;
        const int  nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* g_base = GU ? mxf_resolve_gate(ws_src, e) : nullptr;
        const std::uint8_t* u_base = GU ? mxf_resolve_up(ws_src, e)   : nullptr;
        const std::uint8_t* d_base = GU ? nullptr : mxf_resolve_down(ws_src, e);
        const int rbase = fb * kWR256;
        const std::uint8_t* const my_wrow = GU
            ? (is_up ? (u_base + static_cast<std::size_t>(fb * (kWR256 / 2) + 8 * (dec_r >> 4) + (dec_r & 7)) * u_row_bytes)
                     : (g_base + static_cast<std::size_t>(fb * (kWR256 / 2) + 8 * (dec_r >> 4) + (dec_r & 7)) * g_row_bytes))
            : (d_base + static_cast<std::size_t>(rbase + dec_r) * d_row_bytes);
        const bool wrow_al16 = ((reinterpret_cast<std::uintptr_t>(my_wrow) & 15u) == 0u);

        __syncthreads();
        if (tid < TR) {
            s_row[tid] = (tid < nrows) ? (GU ? tb.src[row0 + tid] : (row0 + tid)) : -1;
            if (tid >= nrows) {
                std::uint8_t* z0 = s_aqs + tid * kAStride80;
                std::uint8_t* z1 = s_aqs + TR * kAStride80 + tid * kAStride80;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    reinterpret_cast<uint4*>(z0)[q] = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(z1)[q] = make_uint4(0u, 0u, 0u, 0u);
                }
                z0[64] = 1u; z0[65] = 1u;
                z1[64] = 1u; z1[65] = 1u;
            }
        }
        __syncthreads();

        auto issue_act = [&](int st, int buf) {
            std::uint8_t* dst = s_aqs + buf * (TR * kAStride80);
            for (int c = tid; c < TR * 5; c += kNT) {
                const int r = c / 5;
                const int q = c - 5 * r;
                if (r < nrows) {
                    cp16_async(dst + r * kAStride80 + 16 * q,
                               act + static_cast<std::size_t>(s_row[r]) * ACT_ROW_B +
                               static_cast<std::size_t>(st) * kAB + 16 * q);
                }
            }
            cp_commit();
        };

        auto decode_into = [&](int st, int buf) {
            uint4 q0, q1;
            std::uint8_t scv = 1u;
            if constexpr (!MIXED && WT_G == kTypeQ4_K) {
                const std::uint8_t* bp = my_wrow + static_cast<std::size_t>(st >> 2) * 144u;
                const int ib_n = (st & 3) * 2 + dec_sb;
                const std::size_t qs_off = 16u + static_cast<std::size_t>(32 * (ib_n >> 1) + 16 * dec_sb);
                const uint4 hdr  = wrow_al16 ? *reinterpret_cast<const uint4*>(bp) : ld_u4_unaligned(bp);
                const uint4 r_my = wrow_al16 ? *reinterpret_cast<const uint4*>(bp + qs_off) : ld_u4_unaligned(bp + qs_off);
                const uint4 r_ot = make_uint4(__shfl_xor_sync(0xffffffffu, r_my.x, 1),
                                              __shfl_xor_sync(0xffffffffu, r_my.y, 1),
                                              __shfl_xor_sync(0xffffffffu, r_my.z, 1),
                                              __shfl_xor_sync(0xffffffffu, r_my.w, 1));
                decode_q4k_regs(hdr, dec_sb ? r_ot : r_my, dec_sb ? r_my : r_ot, ib_n, q0, q1, scv);
            } else if constexpr (!MIXED && WT_G == kTypeQ3_K) {
                // Cooperative warp-shuffle load with 4B-aligned fast path: cuts global LDG count ~3.5x!
                const std::uint8_t* bp = my_wrow + static_cast<std::size_t>(st >> 2) * 110u;
                const int ib_n = (st & 3) * 2 + dec_sb;
                const uint4 q_my = ld_u4_al2(bp + 32 + 32 * (ib_n >> 2) + 16 * dec_sb);
                const uint4 h_my = ld_u4_al2(bp + 16 * dec_sb);
                const uint4 q_ot = make_uint4(__shfl_xor_sync(0xffffffffu, q_my.x, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.y, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.z, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.w, 1));
                const uint4 h_ot = make_uint4(__shfl_xor_sync(0xffffffffu, h_my.x, 1),
                                              __shfl_xor_sync(0xffffffffu, h_my.y, 1),
                                              __shfl_xor_sync(0xffffffffu, h_my.z, 1),
                                              __shfl_xor_sync(0xffffffffu, h_my.w, 1));
                decode_q3k_regs(bp, ib_n, dec_sb ? q_ot : q_my, dec_sb ? q_my : q_ot,
                                dec_sb ? h_ot : h_my, dec_sb ? h_my : h_ot, q0, q1, scv);
            } else if constexpr (!MIXED && WT_G == kTypeQ2_K) {
                // Cooperative warp-shuffle load with 4B-aligned fast path (84B blocks are always 4B-aligned!).
                const std::uint8_t* bp = my_wrow + static_cast<std::size_t>(st >> 2) * 84u;
                const int ib_n = (st & 3) * 2 + dec_sb;
                const uint4 q_my = ld_u4_al2(bp + 16 + 32 * (ib_n >> 2) + 16 * dec_sb);
                const uint4 q_ot = make_uint4(__shfl_xor_sync(0xffffffffu, q_my.x, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.y, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.z, 1),
                                              __shfl_xor_sync(0xffffffffu, q_my.w, 1));
                decode_q2k_regs(bp, ib_n, dec_sb ? q_ot : q_my, dec_sb ? q_my : q_ot, q0, q1, scv);
            } else if constexpr (MIXED) {
                if (is_up) decode_block32_mxfp8<WT_U>(my_wrow, st * 2 + dec_sb, s_grid_u, q0, q1, scv);
                else       decode_block32_mxfp8<WT_G>(my_wrow, st * 2 + dec_sb, s_grid_g, q0, q1, scv);
            } else {
                decode_block32_mxfp8<WT_G>(my_wrow, st * 2 + dec_sb, s_grid_g, q0, q1, scv);
            }
            *reinterpret_cast<uint4*>(s_wqs + buf * (kWR256 * kWStride64) + w_dst0) = q0;
            *reinterpret_cast<uint4*>(s_wqs + buf * (kWR256 * kWStride64) + w_dst1) = q1;
            s_wsc[(buf * 2 + dec_sb) * kWR256 + dec_r] = scv;
        };

        // Stage 0 prologue
        issue_act(0, 0);
        decode_into(0, 0);

        float acc[4][NB][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        const bool on0 = nb0 < nrows;

        for (int st = 0; st < NS; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            if (st + 1 < NS) issue_act(st + 1, nxt);

            const std::uint8_t* const W  = s_wqs + buf * (kWR256 * kWStride64);
            const std::uint8_t* const sa = s_aqs + buf * (TR * kAStride80);

            // Half 0 (k = 0..31)
            if (on0) {
                std::uint32_t bq[2 * NB];
                ldsm4(*reinterpret_cast<std::uint32_t(*)[4]>(bq + 0), sa + b_off);
                if constexpr (NB == 4) {
                    ldsm4(*reinterpret_cast<std::uint32_t(*)[4]>(bq + 4), sa + b_off + 16 * kAStride80);
                }
                const std::uint32_t sfb0 = static_cast<std::uint32_t>(sa[(nb0 + g) * kAStride80 + 64]);
                const std::uint32_t sfb1 = static_cast<std::uint32_t>(sa[(nb0 + 8 + g) * kAStride80 + 64]);
                const std::uint32_t sfb2 = (NB == 4) ? static_cast<std::uint32_t>(sa[(nb0 + 16 + g) * kAStride80 + 64]) : 1u;
                const std::uint32_t sfb3 = (NB == 4) ? static_cast<std::uint32_t>(sa[(nb0 + 24 + g) * kAStride80 + 64]) : 1u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    std::uint32_t a[4];
                    ldsm4(a, W + a_off0 + 16 * i * kWStride64);
                    const std::uint32_t sfa = static_cast<std::uint32_t>(s_wsc[(buf * 2) * kWR256 + 64 * wf + 16 * i + tidx_a]);
                    mma_mxfp8_m16n8k32(acc[i][0], a, bq[0], bq[1], sfa, sfb0);
                    mma_mxfp8_m16n8k32(acc[i][1], a, bq[2], bq[3], sfa, sfb1);
                    if constexpr (NB == 4) {
                        mma_mxfp8_m16n8k32(acc[i][2], a, bq[4], bq[5], sfa, sfb2);
                        mma_mxfp8_m16n8k32(acc[i][3], a, bq[6], bq[7], sfa, sfb3);
                    }
                }
            }

            // Interleaved mid-MMA decode of next stage's weights into s_wqs[nxt]
            if (st + 1 < NS) decode_into(st + 1, nxt);

            // Half 1 (k = 32..63)
            if (on0) {
                std::uint32_t bq[2 * NB];
                ldsm4(*reinterpret_cast<std::uint32_t(*)[4]>(bq + 0), sa + b_off + 32);
                if constexpr (NB == 4) {
                    ldsm4(*reinterpret_cast<std::uint32_t(*)[4]>(bq + 4), sa + b_off + 16 * kAStride80 + 32);
                }
                const std::uint32_t sfb0 = static_cast<std::uint32_t>(sa[(nb0 + g) * kAStride80 + 65]);
                const std::uint32_t sfb1 = static_cast<std::uint32_t>(sa[(nb0 + 8 + g) * kAStride80 + 65]);
                const std::uint32_t sfb2 = (NB == 4) ? static_cast<std::uint32_t>(sa[(nb0 + 16 + g) * kAStride80 + 65]) : 1u;
                const std::uint32_t sfb3 = (NB == 4) ? static_cast<std::uint32_t>(sa[(nb0 + 24 + g) * kAStride80 + 65]) : 1u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    std::uint32_t a[4];
                    ldsm4(a, W + a_off1 + 16 * i * kWStride64);
                    const std::uint32_t sfa = static_cast<std::uint32_t>(s_wsc[(buf * 2 + 1) * kWR256 + 64 * wf + 16 * i + tidx_a]);
                    mma_mxfp8_m16n8k32(acc[i][0], a, bq[0], bq[1], sfa, sfb0);
                    mma_mxfp8_m16n8k32(acc[i][1], a, bq[2], bq[3], sfa, sfb1);
                    if constexpr (NB == 4) {
                        mma_mxfp8_m16n8k32(acc[i][2], a, bq[4], bq[5], sfa, sfb2);
                        mma_mxfp8_m16n8k32(acc[i][3], a, bq[6], bq[7], sfa, sfb3);
                    }
                }
            }
        }

        if constexpr (GU) {
            if (on0) {
                const int blk = 4 * fb + wf;
                const int hh  = blk & 1;
                const bool use_clamp = (swiglu_clamp > 0.0f);
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        float hv[4];
                        float am = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float gt = acc[i][n][c];
                            float up = acc[i][n][2 + c];
                            if (use_clamp) {
                                gt = gt < swiglu_clamp ? gt : swiglu_clamp;
                                up = up < -swiglu_clamp ? -swiglu_clamp : (up > swiglu_clamp ? swiglu_clamp : up);
                            }
                            const float hv_raw = __fdividef(gt, 1.0f + __expf(-gt)) * up;
                            hv[i] = isfinite(hv_raw) ? hv_raw : 0.0f;
                            am = fmaxf(am, fabsf(hv[i]));
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                        if (r < nrows) {
                            std::uint8_t sc = 1u;
                            float inv = 0.0f;
                            amax_to_ue8m0(am, sc, inv);
                            std::uint8_t* dst_slot = ha_out + static_cast<std::size_t>(row0 + r) * H_ROW_B +
                                                     static_cast<std::size_t>(blk >> 1) * kAB;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float qf = hv[i] * inv;
                                const __nv_fp8_e4m3 q(isfinite(qf) ? qf : 0.0f);
                                dst_slot[32 * hh + 8 * i + g] = q.__x;
                            }
                            if (g == 0) dst_slot[64 + hh] = sc;
                        }
                    }
                }
            }
        } else {
            __syncthreads();
            if (on0) {
                float* ep32 = reinterpret_cast<float*>(smem + warp * kDownEpB);
                const int col_base = rbase + 64 * wf;
                const int c_lane   = lane & 7;
                const int r_off    = lane >> 3;
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
#pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                ep32[(2 * tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + g] = acc[2 * p + ii][n][q];
                            }
                        }
                        __syncwarp();
                        const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int lr = r_off + 4 * rh;
                            const int r  = nb0 + 8 * n + lr;
                            if (r < nrows) {
                                const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                                if constexpr (DM16) {
                                    const float x0 = fminf(fmaxf(v4.x, -65504.0f), 65504.0f);
                                    const float x1 = fminf(fmaxf(v4.y, -65504.0f), 65504.0f);
                                    const float x2 = fminf(fmaxf(v4.z, -65504.0f), 65504.0f);
                                    const float x3 = fminf(fmaxf(v4.w, -65504.0f), 65504.0f);
                                    const __half2 lo = __floats2half2_rn(x0, x1);
                                    const __half2 hi = __floats2half2_rn(x2, x3);
                                    uint2 pk;
                                    pk.x = *reinterpret_cast<const std::uint32_t*>(&lo);
                                    pk.y = *reinterpret_cast<const std::uint32_t*>(&hi);
                                    *reinterpret_cast<uint2*>(reinterpret_cast<std::uint16_t*>(dm_out) +
                                                              static_cast<std::size_t>(row0 + r) * dim + col) = pk;
                                } else {
                                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(dm_out) +
                                                               static_cast<std::size_t>(row0 + r) * dim + col) = v4;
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
    (void) ws_src; (void) tb; (void) e0; (void) e1; (void) dim; (void) hidden;
    (void) g_row_bytes; (void) u_row_bytes; (void) d_row_bytes;
    (void) act; (void) ha_out; (void) dm_out; (void) swiglu_clamp;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Runtime sm_120a / BW_BIG verification & dynamic SMEM attribute cache

struct MxfDevState {
    bool avail = false;
    bool recommended = false;  // Strictly BW_BIG: sm_120 with >= 160 SMs (RTX PRO 6000 / RTX 5090)
    int sms = 0;
    int occ = 1;
};

constexpr int kMaxDev = 32;

const MxfDevState& mxf_dev_state(int dev) {
    static std::mutex mu;
    static MxfDevState st[kMaxDev];
    static bool done[kMaxDev] = {};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            static const MxfDevState none{};
            return none;
        }
    }
    if (dev < 0 || dev >= kMaxDev) {
        static const MxfDevState none{};
        return none;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!done[dev]) {
        MxfDevState s{};
        int maj = 0, min = 0, sms = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            if (maj == 12 && (min == 0 || min == 1) && sms > 0) {
                cudaFuncAttributes fa{};
                constexpr std::size_t probe_sm = mxf_v3_smem_bytes<kTypeIQ2_S, kTypeIQ2_S, true, 128>();
                if (cudaFuncGetAttributes(&fa, moe_mxfp8_sm120_kernel<kTypeIQ2_S, kTypeIQ2_S, true, 128, false>) == cudaSuccess &&
                    fa.binaryVersion >= 120 && fa.binaryVersion < 130 &&
                    cudaFuncSetAttribute(moe_mxfp8_sm120_kernel<kTypeIQ2_S, kTypeIQ2_S, true, 128, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(probe_sm)) == cudaSuccess) {
                    int occ = 0;
                    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &occ, moe_mxfp8_sm120_kernel<kTypeIQ2_S, kTypeIQ2_S, true, 128, false>, kNT, probe_sm) == cudaSuccess &&
                        occ > 0) {
                        s.avail = true;
                        s.sms   = sms;
                        s.occ   = occ;
                        // Strict BW_BIG policy: sm_120 with >= 160 SMs (RTX PRO 6000 188 SM, RTX 5090 170 SM).
                        s.recommended = (maj == 12 && min == 0 && sms >= 160);
                    } else {
                        cudaGetLastError();
                    }
                } else {
                    cudaGetLastError();
                }
            }
        } else {
            cudaGetLastError();
        }
        st[dev] = s;
        done[dev] = true;
    }
    return st[dev];
}

template <int WT_G, int WT_U, bool GU, int TR, bool DM16 = false>
bool launch_mxf_inst(const LaunchParams& p, const GroupTables& tb, int e0, int e1, const MxfDevState& ds,
                     std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                     const void* xa, void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = mxf_v3_smem_bytes<WT_G, WT_U, GU, TR>();
    static std::atomic<unsigned> attr_done{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const unsigned bit = 1u << (dev & 31);
    if (!(attr_done.load(std::memory_order_acquire) & bit)) {
        if (sm > 48u * 1024u) {
            if (cudaFuncSetAttribute(moe_mxfp8_sm120_kernel<WT_G, WT_U, GU, TR, DM16>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sm)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        attr_done.fetch_or(bit, std::memory_order_release);
    }
    const int nfb = (GU ? (2 * p.hidden) : p.dim) / kWR256;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_tiles = (TR == 128) ? (n_ent / 65 + 1) : static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_work = std::max<std::int64_t>(1, max_tiles * nfb);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_work, static_cast<std::int64_t>(ds.sms) * ds.occ));
    moe_mxfp8_sm120_kernel<WT_G, WT_U, GU, TR, DM16><<<grid, kNT, sm, st>>>(
        p.weights, tb, e0, e1, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(GU ? xa : ha),
        static_cast<std::uint8_t*>(ha), dm, p.swiglu_clamp);
    return cudaGetLastError() == cudaSuccess;
}

template <int WT_G, int WT_U>
bool launch_mxf_gu(const LaunchParams& p, const GroupTables& tb, int e0, int e1, const MxfDevState& ds,
                   std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                   const void* xa, void* ha, cudaStream_t st) {
    const bool ok =
        launch_mxf_inst<WT_G, WT_U, true, 128, false>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, nullptr, st) &&
        launch_mxf_inst<WT_G, WT_U, true, 64,  false>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    if (ok) detail::record_mxfp8_gu();
    return ok;
}

template <int WT_D>
bool launch_mxf_down(const LaunchParams& p, const GroupTables& tb, int e0, int e1, const MxfDevState& ds,
                     std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                     void* ha, void* dm, cudaStream_t st) {
    bool ok = false;
    if (p.dm16) {
        ok = launch_mxf_inst<WT_D, WT_D, false, 128, true>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, nullptr, ha, dm, st) &&
             launch_mxf_inst<WT_D, WT_D, false, 64,  true>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    } else {
        ok = launch_mxf_inst<WT_D, WT_D, false, 128, false>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, nullptr, ha, dm, st) &&
             launch_mxf_inst<WT_D, WT_D, false, 64,  false>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    if (ok) detail::record_mxfp8_down();
    return ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public Blackwell MXFP8 API

bool mxfp8_available(int dev) { return mxf_dev_state(dev).avail; }

bool mxfp8_recommended(int dev) { return mxf_dev_state(dev).recommended; }

bool mxfp8_supports_triplet(int gate_type, int up_type, int down_type) {
    auto ok_t = [](int t) {
        return t == kTypeIQ2_XXS || t == kTypeIQ2_S || t == kTypeQ2_K || t == kTypeQ3_K ||
               t == kTypeIQ3_XXS || t == kTypeIQ3_S || t == kTypeQ4_K || t == kTypeQ6_K;
    };
    if (!ok_t(gate_type) || !ok_t(up_type) || !ok_t(down_type)) return false;
    if (gate_type == up_type) return true;
    auto core = [](int t) {
        return t == kTypeIQ2_XXS || t == kTypeIQ2_S || t == kTypeQ2_K || t == kTypeQ3_K;
    };
    return core(gate_type) && core(up_type);
}

void quantize_tokens_mxfp8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream) {
    if (x == nullptr || xa == nullptr || n_tok <= 0 || cols <= 0 || (cols % kStepK) != 0) return;
    const std::int64_t nblk = n_tok * (cols / kStepK);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((nblk + 7) / 8, 65535));
    quant_tokens_mxfp8_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, static_cast<std::uint8_t*>(xa));
}

bool run_mxfp8_experts(const LaunchParams& p, const GroupTables& tb, const void* xa, void* ha, void* dm, void* stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const MxfDevState& ds = mxf_dev_state(dev);
    if (!ds.avail) return false;
    if (!supported_triplet(p.gate_type, p.up_type, p.down_type)) return false;
    if ((p.dim % kWR256) != 0 || ((2 * p.hidden) % kWR256) != 0) return false;

    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const int e0 = p.e0;
    const int e1 = p.e1 > 0 ? p.e1 : n_slot;
    if (e0 < 0 || e1 <= e0 || e1 > n_slot) return false;

    const std::size_t g_rb = row_bytes(p.gate_type, p.dim);
    const std::size_t u_rb = row_bytes(p.up_type, p.dim);
    const std::size_t d_rb = row_bytes(p.down_type, p.hidden);
    const auto st = static_cast<cudaStream_t>(stream);

    bool ok_gu = false;
    if (p.gate_type == p.up_type) {
        switch (p.gate_type) {
            case kTypeIQ2_XXS: ok_gu = launch_mxf_gu<kTypeIQ2_XXS, kTypeIQ2_XXS>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ2_S:   ok_gu = launch_mxf_gu<kTypeIQ2_S,   kTypeIQ2_S  >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ2_K:    ok_gu = launch_mxf_gu<kTypeQ2_K,    kTypeQ2_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ3_K:    ok_gu = launch_mxf_gu<kTypeQ3_K,    kTypeQ3_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ3_XXS: ok_gu = launch_mxf_gu<kTypeIQ3_XXS, kTypeIQ3_XXS>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ3_S:   ok_gu = launch_mxf_gu<kTypeIQ3_S,   kTypeIQ3_S  >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ4_K:    ok_gu = launch_mxf_gu<kTypeQ4_K,    kTypeQ4_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ6_K:    ok_gu = launch_mxf_gu<kTypeQ6_K,    kTypeQ6_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break;
            default: return false;
        }
    } else {
        const int key = (p.gate_type << 8) | p.up_type;
#define CASE_MXF_MIX(G, U) case ((G) << 8) | (U): ok_gu = launch_mxf_gu<G, U>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, xa, ha, st); break
        switch (key) {
            CASE_MXF_MIX(kTypeIQ2_XXS, kTypeIQ2_S);
            CASE_MXF_MIX(kTypeIQ2_XXS, kTypeQ2_K);
            CASE_MXF_MIX(kTypeIQ2_XXS, kTypeQ3_K);
            CASE_MXF_MIX(kTypeIQ2_S,   kTypeIQ2_XXS);
            CASE_MXF_MIX(kTypeIQ2_S,   kTypeQ2_K);
            CASE_MXF_MIX(kTypeIQ2_S,   kTypeQ3_K);
            CASE_MXF_MIX(kTypeQ2_K,    kTypeIQ2_XXS);
            CASE_MXF_MIX(kTypeQ2_K,    kTypeIQ2_S);
            CASE_MXF_MIX(kTypeQ2_K,    kTypeQ3_K);
            CASE_MXF_MIX(kTypeQ3_K,    kTypeIQ2_XXS);
            CASE_MXF_MIX(kTypeQ3_K,    kTypeIQ2_S);
            CASE_MXF_MIX(kTypeQ3_K,    kTypeQ2_K);
            default: return false;
        }
#undef CASE_MXF_MIX
    }
    if (!ok_gu) return false;

    switch (p.down_type) {
        case kTypeIQ2_XXS: return launch_mxf_down<kTypeIQ2_XXS>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ2_S:   return launch_mxf_down<kTypeIQ2_S  >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ2_K:    return launch_mxf_down<kTypeQ2_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ3_K:    return launch_mxf_down<kTypeQ3_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ3_XXS: return launch_mxf_down<kTypeIQ3_XXS>(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ3_S:   return launch_mxf_down<kTypeIQ3_S  >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ4_K:    return launch_mxf_down<kTypeQ4_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ6_K:    return launch_mxf_down<kTypeQ6_K   >(p, tb, e0, e1, ds, g_rb, u_rb, d_rb, ha, dm, st);
        default: return false;
    }
}

}  // namespace strata::hy4_flash::fused_moe_v2
