// hy4_gguf_quant.hip.h - Cleanroom GGUF quantization codecs and per-architecture AMD HIP / CUDA kernels for Hy4.1-Flash.
// Supports ALL 16 GGUF weight formats: Q1_0(41), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
// IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), Q8_0(28), BF16(30), F16(31),
// plus F32(101) and multi-format Engram tables (BF16, F8_E4M3, Q8_0, IQ4_NL).
// Strict per-architecture separation on AMD HIP:
//   - RDNA4  (gfx120x: R9700 / RX 9070 XT) : native gfx12 Wave32 WMMA 16x16x16 (BM=64, BN=64, BF16-safe FP16 clamp)
//   - RDNA3  (gfx110x: RX 7900 XT/XTX)     : native gfx11 Wave32 WMMA 16x16x16 (discrete VRAM BM=64, BN=64 + LDS IQ staging)
//   - RDNA3.5(gfx115x: Strix Halo / 890M)  : native gfx11 Wave32 WMMA 16x16x16 (UMA BM=64, BN=64, 2 KiB LDS MoE decode)
//   - RDNA2  (gfx103x: RX 6700/6800/6900XT) & older AMD: zero-WMMA Wave32 fdot2 LDS-tiled GEMM & grouped MoE
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include "hy4_gpu.h"
#include "hy4_kernels.hip.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace hy4 {

// Non-overlapping GGUF format IDs (fit in uint8_t alongside legacy .strata FMT_S1_25..FMT_S8, FMT_Q8ROW=100, FMT_F32=101).
enum GgufFmt : int {
    FMT_G_Q2_K    = 10,  // GGUF type 10: 256 elems,  84 B
    FMT_G_Q3_K    = 11,  // GGUF type 11: 256 elems, 110 B
    FMT_G_Q4_K    = 12,  // GGUF type 12: 256 elems, 144 B
    FMT_G_Q5_K    = 13,  // GGUF type 13: 256 elems, 176 B
    FMT_G_Q6_K    = 14,  // GGUF type 14: 256 elems, 210 B
    FMT_G_IQ2_XXS = 16,  // GGUF type 16: 256 elems,  66 B
    FMT_G_IQ2_XS  = 17,  // GGUF type 17: 256 elems,  74 B
    FMT_G_IQ3_XXS = 18,  // GGUF type 18: 256 elems,  98 B
    FMT_G_IQ4_NL  = 20,  // GGUF type 20:  32 elems,  18 B
    FMT_G_IQ3_S   = 21,  // GGUF type 21: 256 elems, 110 B
    FMT_G_IQ2_S   = 22,  // GGUF type 22: 256 elems,  82 B
    FMT_G_IQ4_XS  = 23,  // GGUF type 23: 256 elems, 136 B
    FMT_G_Q8_0    = 28,  // GGUF type  8:  32 elems,  34 B (mapped from 8 -> 28 to avoid colliding with legacy FMT_S8=8)
    FMT_G_BF16    = 30,  // GGUF type 30:   1 elem,    2 B
    FMT_G_F16     = 31,  // GGUF type  1:   1 elem,    2 B
    FMT_G_Q1_0    = 41,  // GGUF type 41: 128 elems,  18 B
    FMT_G_F8_E4M3 = 43,  // GGUF type 43:   1 elem,    1 B (Engram Shard 2)
};

__host__ __device__ __forceinline__ bool is_gguf_fmt(int f) {
    return f == FMT_G_Q2_K || f == FMT_G_Q3_K || f == FMT_G_Q4_K || f == FMT_G_Q5_K || f == FMT_G_Q6_K ||
           f == FMT_G_IQ2_XXS || f == FMT_G_IQ2_XS || f == FMT_G_IQ3_XXS ||
           f == FMT_G_IQ4_NL || f == FMT_G_IQ3_S || f == FMT_G_IQ2_S || f == FMT_G_IQ4_XS ||
           f == FMT_G_Q8_0 || f == FMT_G_BF16 || f == FMT_G_F16 || f == FMT_G_Q1_0;
}

inline int fmt_from_gguf_type(uint32_t gt) {
    switch (gt) {
        case 0:  return 101;  // FMT_F32
        case 1:  return FMT_G_F16;
        case 8:  return FMT_G_Q8_0;
        case 10: return FMT_G_Q2_K;
        case 11: return FMT_G_Q3_K;
        case 12: return FMT_G_Q4_K;
        case 13: return FMT_G_Q5_K;
        case 14: return FMT_G_Q6_K;
        case 16: return FMT_G_IQ2_XXS;
        case 17: return FMT_G_IQ2_XS;
        case 18: return FMT_G_IQ3_XXS;
        case 20: return FMT_G_IQ4_NL;
        case 21: return FMT_G_IQ3_S;
        case 22: return FMT_G_IQ2_S;
        case 23: return FMT_G_IQ4_XS;
        case 30: return FMT_G_BF16;
        case 41: return FMT_G_Q1_0;
        case 43: return FMT_G_F8_E4M3;
        default: return -1;
    }
}

__host__ __device__ __forceinline__ size_t gguf_row_bytes(int fmt, int K) {
    switch (fmt) {
        case FMT_G_Q2_K:    return (size_t)(K / 256) * 84u;
        case FMT_G_Q3_K:    return (size_t)(K / 256) * 110u;
        case FMT_G_Q4_K:    return (size_t)(K / 256) * 144u;
        case FMT_G_Q5_K:    return (size_t)(K / 256) * 176u;
        case FMT_G_Q6_K:    return (size_t)(K / 256) * 210u;
        case FMT_G_IQ2_XXS: return (size_t)(K / 256) * 66u;
        case FMT_G_IQ2_XS:  return (size_t)(K / 256) * 74u;
        case FMT_G_IQ3_XXS: return (size_t)(K / 256) * 98u;
        case FMT_G_IQ4_NL:  return (size_t)(K / 32)  * 18u;
        case FMT_G_IQ3_S:   return (size_t)(K / 256) * 110u;
        case FMT_G_IQ2_S:   return (size_t)(K / 256) * 82u;
        case FMT_G_IQ4_XS:  return (size_t)(K / 256) * 136u;
        case FMT_G_Q8_0:    return (size_t)(K / 32)  * 34u;
        case FMT_G_BF16:    return (size_t)K * 2u;
        case FMT_G_F16:     return (size_t)K * 2u;
        case FMT_G_Q1_0:    return (size_t)(K / 128) * 18u;
        case 101:           return (size_t)K * 4u;  // FMT_F32
        default:            return 0u;
    }
}

__host__ __device__ __forceinline__ int gguf_block_elems(int fmt) {
    switch (fmt) {
        case FMT_G_Q2_K:
        case FMT_G_Q3_K:
        case FMT_G_Q4_K:
        case FMT_G_Q5_K:
        case FMT_G_Q6_K:
        case FMT_G_IQ2_XXS:
        case FMT_G_IQ2_XS:
        case FMT_G_IQ3_XXS:
        case FMT_G_IQ3_S:
        case FMT_G_IQ2_S:
        case FMT_G_IQ4_XS:  return 256;
        case FMT_G_Q1_0:    return 128;
        case FMT_G_IQ4_NL:
        case FMT_G_Q8_0:    return 32;
        case FMT_G_BF16:
        case FMT_G_F16:
        case 101:           return 1;
        default:            return 0;
    }
}

namespace gqtab {
// Force device codebook emission even if hy4_cpu_gguf.h already included strata-quant-common.h on host (CPP).
#ifdef GGML_COMMON_IMPL
#undef GGML_COMMON_IMPL
#endif
#ifdef GGML_COMMON_IMPL_CPP
#undef GGML_COMMON_IMPL_CPP
#endif
#ifdef GGML_COMMON_IMPL_C
#undef GGML_COMMON_IMPL_C
#endif
#ifdef GGML_TABLE_BEGIN
#undef GGML_TABLE_BEGIN
#endif
#ifdef GGML_TABLE_END
#undef GGML_TABLE_END
#endif
#if HY4_CUDA
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#else
#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#endif
#include "strata/quant/strata-quant-common.h"
}  // namespace gqtab

namespace gq {

// Strict per-architecture classification for AMD HIP (never collapsed across GPU generations).
enum class HipArch : int {
    Unknown = 0,
    Other = 1,
    Vega10 = 2,   // gfx900/902/904 (Wave64, no fdot2/sdot4, no WMMA)
    Vega20 = 3,   // gfx906 (MI50 / MI60 / Radeon VII: Wave64, fdot2 + sdot4, no WMMA)
    Cdna = 4,     // gfx908 / gfx90a / gfx94x (Wave64, fdot2 + sdot4, no RDNA WMMA)
    Rdna1 = 5,    // gfx101x (Wave32, no WMMA, no sdot4)
    Rdna2 = 6,    // gfx103x (Wave32, fdot2 + sdot4, no WMMA)
    Rdna3 = 7,    // gfx110x (Wave32, gfx11 WMMA)
    Rdna35 = 8,   // gfx115x (Wave32, gfx11 WMMA, UMA)
    Rdna4 = 9,    // gfx12xx (Wave32, gfx12 WMMA)
};

inline HipArch hip_device_arch(int dev = -1) {
#if HY4_CUDA
    (void)dev;
    return HipArch::Other;
#else
    static std::atomic<int> cache[64] = {};
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) dev = 0;
    }
    if (dev < 0 || dev >= 64) return HipArch::Other;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        HipArch a = HipArch::Other;
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            const char* n = prop.gcnArchName;
            if (std::strncmp(n, "gfx12", 5) == 0)
                a = HipArch::Rdna4;
            else if (std::strncmp(n, "gfx115", 6) == 0)
                a = HipArch::Rdna35;
            else if (std::strncmp(n, "gfx11", 5) == 0)
                a = HipArch::Rdna3;
            else if (std::strncmp(n, "gfx103", 6) == 0)
                a = HipArch::Rdna2;
            else if (std::strncmp(n, "gfx101", 6) == 0 || std::strncmp(n, "gfx10", 5) == 0)
                a = HipArch::Rdna1;
            else if (std::strncmp(n, "gfx906", 6) == 0)
                a = HipArch::Vega20;
            else if (std::strncmp(n, "gfx908", 6) == 0 || std::strncmp(n, "gfx90a", 6) == 0 || std::strncmp(n, "gfx94", 5) == 0)
                a = HipArch::Cdna;
            else if (std::strncmp(n, "gfx9", 4) == 0)
                a = HipArch::Vega10;
        }
        v = (int)a;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return (HipArch)v;
#endif
}

inline const char* hip_arch_label(HipArch a) {
    switch (a) {
        case HipArch::Rdna4:  return "RDNA4";
        case HipArch::Rdna35: return "RDNA3.5-UMA";
        case HipArch::Rdna3:  return "RDNA3";
        case HipArch::Rdna2:  return "RDNA2";
        case HipArch::Rdna1:  return "RDNA1";
        case HipArch::Vega20: return "Vega20-MI50";
        case HipArch::Cdna:   return "CDNA";
        case HipArch::Vega10: return "Vega10";
        default:              return "HIP-Generic";
    }
}

// Per-architecture kernel path selection (strictly separated: RDNA4 != RDNA3 != RDNA3.5-UMA != RDNA2).
enum class GgufGemmPath : int {
    Rdna4Wmma    = 1,  // gfx120x: native gfx12 Wave32 WMMA 16x16x16 (BM=64, BN=64, BK=32)
    Rdna3Wmma    = 2,  // gfx110x: native gfx11 Wave32 WMMA 16x16x16 discrete VRAM (BM=64, BN=64, BK=32)
    Rdna35Uma    = 3,  // gfx115x (Strix Halo 128 GB UMA): native gfx11 Wave32 WMMA UMA-tuned (BM=64, BN=64, BK=32)
    Rdna2Fdot2   = 4,  // gfx103x: zero-WMMA Wave32 fdot2 LDS-tiled (BM=64, BN=64, BK=32)
    GenericFdot2 = 5,  // gfx9xx / gfx101x / CUDA fallback
};

// Per-architecture tuning table for GGUF kernels (distinct per GPU generation).
struct ArchTuning {
    GgufGemmPath gemm_path;
    int gemv_max_m;           // M <= gemv_max_m uses Wave32/sub-warp LDS-staged GEMV (exact M-independent)
    int moe_dec_max_m;        // M <= moe_dec_max_m uses sub-warp MoE decode kernels
    int pf_gemm_bm;           // Dense prefill GEMM M-tile (64 on RDNA4/RDNA3/RDNA3.5-UMA/RDNA2 to minimize weight reads)
    int pf_moe_bm;            // Grouped MoE prefill M-tile (64 on RDNA4/RDNA3/RDNA3.5 WMMA, 32 on RDNA2 fdot2)
    bool use_wmma_g12;        // RDNA4 gfx120x native WMMA
    bool use_wmma_g11_rdna3;  // RDNA3 gfx110x discrete VRAM WMMA
    bool use_wmma_g11_rdna35; // RDNA3.5 gfx115x Strix Halo UMA WMMA
    bool use_wmma_g11;        // compatibility helper (true for RDNA3 or RDNA3.5)
    bool prefer_bm32_moe;     // True only on non-WMMA / constrained arches where BM=32 beats BM=64
};

// Host-side zero-overhead dispatch telemetry counters for Rule-2 HY4_FLASH_DISPATCH_STATS proof.
struct HipTurboStats {
    std::atomic<uint64_t> compact_wl_launches{0};
    std::atomic<uint64_t> pf_bm64_launches{0};
    std::atomic<uint64_t> pf_bm32_launches{0};
    std::atomic<uint64_t> fast_quant_inline_hits{0};
    std::atomic<uint64_t> iq_lds_compact2k_hits{0};
    std::atomic<uint64_t> moe_dec_m1_4_hits{0};
    std::atomic<uint64_t> moe_dec_m5_8_hits{0};
    std::atomic<uint64_t> split_dec_hits{0};
    std::atomic<uint64_t> mla_fast_inline_hits{0};
    std::atomic<uint64_t> f32_pf_tiled_hits{0};
    std::atomic<uint64_t> unabs_flash_mla_hits{0};
    std::atomic<uint64_t> superchunk_lm_hits{0};
};

inline HipTurboStats& hip_turbo_stats() {
    static HipTurboStats s;
    return s;
}

inline bool gq_wmma_env_enabled() {
#if HY4_CUDA || HY4_RDNA2
    return false;
#else
    static const bool force_no_wmma = [] {
        const char* e = std::getenv("HY4_FORCE_NO_WMMA");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return (HY4_MMA != 0) && !force_no_wmma;
#endif
}

inline ArchTuning arch_tuning(HipArch a) {
    const bool allow_wmma = gq_wmma_env_enabled();
    switch (a) {
        // Distinct per-arch tuning tables: RDNA4 != RDNA3 != RDNA3.5-UMA != RDNA2.
        case HipArch::Rdna4:
            // RDNA4 (gfx120x): BM=64 compact-worklist WMMA MoE prefill + moe_dec_max_m=8 so M=5..8 DFly2.1 verify stays on fast exact decode.
            return {allow_wmma ? GgufGemmPath::Rdna4Wmma : GgufGemmPath::Rdna2Fdot2,
                    allow_wmma ? 8 : 16, allow_wmma ? 8 : 16, 64, allow_wmma ? 64 : 32, allow_wmma, false, false, false, false};
        case HipArch::Rdna3:
            // RDNA3 (gfx110x discrete VRAM): BM=64 compact-worklist WMMA MoE prefill + moe_dec_max_m=16.
            return {allow_wmma ? GgufGemmPath::Rdna3Wmma : GgufGemmPath::Rdna2Fdot2,
                    allow_wmma ? 8 : 16, 16, 64, allow_wmma ? 64 : 32, false, allow_wmma, false, allow_wmma, false};
        case HipArch::Rdna35:
            // Strix Halo 128 GB UMA (256 GB/s LPDDR5X): BM=64 dense + BM=64 compact-worklist MoE WMMA
            // (23.8 KiB LDS < 32 KiB -> 2 WGs/CU) halve LPDDR5X weight reads vs BM=32, while dedicated
            // compact 2 KiB LDS RDNA3.5 MoE decode preserves 40-CU occupancy.
            return {allow_wmma ? GgufGemmPath::Rdna35Uma : GgufGemmPath::Rdna2Fdot2,
                    allow_wmma ? 8 : 16, 16, 64, allow_wmma ? 64 : 32, false, false, allow_wmma, allow_wmma, !allow_wmma};
        case HipArch::Rdna2:
            return {GgufGemmPath::Rdna2Fdot2, 16, 16, 64, 32, false, false, false, false, false};
        case HipArch::Rdna1:
        case HipArch::Vega20:
        case HipArch::Cdna:
        case HipArch::Vega10:
        default:
            return {GgufGemmPath::GenericFdot2, 16, 16, 64, 32, false, false, false, false, false};
    }
}

// ---- Low-level device decode helpers ----
__device__ __forceinline__ uint16_t ld16u(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ float fp16_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float bf16_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

// #11196 BF16-safe conversion to FP16 for WMMA operands (clamps finite values to FP16 max 65504 to prevent Inf/NaN).
__device__ __forceinline__ float clamp_fp16_safe(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t ksigns_even8(uint32_t v7) {
    v7 &= 127u;
    return v7 | ((__popc(v7) & 1u) << 7);
}

__device__ __forceinline__ void q4k_sc_min(int ib, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (ib < 4) {
        sc = (uint8_t)(sc12[ib] & 63u);
        mn = (uint8_t)(sc12[ib + 4] & 63u);
    } else {
        sc = (uint8_t)((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
        mn = (uint8_t)((sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4));
    }
}

__device__ __forceinline__ int q3k_scale_at(const uint8_t* sc12, int is) {
    const int lo = is < 8 ? (sc12[is] & 15) : (sc12[is - 8] >> 4);
    const int hi = (sc12[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// Shared IQ codebook LDS staging (compile-time sized for dense kernels, union-sized 8 KiB max for MoE kernels).
struct IqLdsUnion {
    union {
        uint64_t u64[1024];  // 8 KiB: holds iq2xxs(256), iq2xs(512), or iq2s(1024)
        uint32_t u32[512];   // 2 KiB: holds iq3xxs(256) or iq3s(512)
    };
};

__device__ __forceinline__ bool fmt_uses_iq64_lds(int code) {
    return code == FMT_G_IQ2_XXS || code == FMT_G_IQ2_XS || code == FMT_G_IQ2_S;
}

__device__ __forceinline__ bool fmt_uses_iq32_lds(int code) {
    return code == FMT_G_IQ3_XXS || code == FMT_G_IQ3_S;
}

__device__ __forceinline__ bool fmt_uses_iq_lds(int code) {
    return fmt_uses_iq64_lds(code) || fmt_uses_iq32_lds(code);
}

__device__ __forceinline__ void load_iq_lds_runtime(int code, IqLdsUnion& s) {
    const int tid = threadIdx.x;
    if (code == FMT_G_IQ2_XXS) {
        s.u64[tid] = gqtab::iq2xxs_grid[tid];
    } else if (code == FMT_G_IQ2_XS) {
        s.u64[tid] = gqtab::iq2xs_grid[tid];
        s.u64[tid + 256] = gqtab::iq2xs_grid[tid + 256];
    } else if (code == FMT_G_IQ2_S) {
        s.u64[tid] = gqtab::iq2s_grid[tid];
        s.u64[tid + 256] = gqtab::iq2s_grid[tid + 256];
        s.u64[tid + 512] = gqtab::iq2s_grid[tid + 512];
        s.u64[tid + 768] = gqtab::iq2s_grid[tid + 768];
    } else if (code == FMT_G_IQ3_XXS) {
        s.u32[tid] = gqtab::iq3xxs_grid[tid];
    } else if (code == FMT_G_IQ3_S) {
        s.u32[tid] = gqtab::iq3s_grid[tid];
        s.u32[tid + 256] = gqtab::iq3s_grid[tid + 256];
    }
}

template <int FMT>
struct IqLdsConst {
    static constexpr int N64 = (FMT == FMT_G_IQ2_XXS) ? 256 : (FMT == FMT_G_IQ2_XS) ? 512 : (FMT == FMT_G_IQ2_S) ? 1024 : 1;
    static constexpr int N32 = (FMT == FMT_G_IQ3_XXS) ? 256 : (FMT == FMT_G_IQ3_S) ? 512 : 1;
    static constexpr bool IS64 = (FMT == FMT_G_IQ2_XXS || FMT == FMT_G_IQ2_XS || FMT == FMT_G_IQ2_S);
    static constexpr bool IS32 = (FMT == FMT_G_IQ3_XXS || FMT == FMT_G_IQ3_S);
    union {
        uint64_t u64[N64];
        uint32_t u32[N32];
    };
    __device__ __forceinline__ void load_and_sync() {
        const int tid = threadIdx.x;
        if constexpr (FMT == FMT_G_IQ2_XXS) {
            u64[tid] = gqtab::iq2xxs_grid[tid];
            __syncthreads();
        } else if constexpr (FMT == FMT_G_IQ2_XS) {
            u64[tid] = gqtab::iq2xs_grid[tid];
            u64[tid + 256] = gqtab::iq2xs_grid[tid + 256];
            __syncthreads();
        } else if constexpr (FMT == FMT_G_IQ2_S) {
            u64[tid] = gqtab::iq2s_grid[tid];
            u64[tid + 256] = gqtab::iq2s_grid[tid + 256];
            u64[tid + 512] = gqtab::iq2s_grid[tid + 512];
            u64[tid + 768] = gqtab::iq2s_grid[tid + 768];
            __syncthreads();
        } else if constexpr (FMT == FMT_G_IQ3_XXS) {
            u32[tid] = gqtab::iq3xxs_grid[tid];
            __syncthreads();
        } else if constexpr (FMT == FMT_G_IQ3_S) {
            u32[tid] = gqtab::iq3s_grid[tid];
            u32[tid + 256] = gqtab::iq3s_grid[tid + 256];
            __syncthreads();
        }
    }
    __device__ __forceinline__ const uint64_t* p64() const { return IS64 ? u64 : nullptr; }
    __device__ __forceinline__ const uint32_t* p32() const { return IS32 ? u32 : nullptr; }
};

// Decode a single weight at column `k` of row `rp` for any supported GGUF format.
template <int FMT>
__device__ __forceinline__ float decode_elem(const uint8_t* __restrict__ rp, int k) {
    if constexpr (FMT == FMT_G_BF16) {
        return bf16_f32(ld16u(rp + (size_t)k * 2));
    } else if constexpr (FMT == FMT_G_F16) {
        return fp16_f32(ld16u(rp + (size_t)k * 2));
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(k >> 5) * 34;
        return fp16_f32(ld16u(blk)) * (float)(int8_t)blk[2 + (k & 31)];
    } else if constexpr (FMT == FMT_G_Q1_0) {
        const uint8_t* blk = rp + (size_t)(k >> 7) * 18;
        const int t = k & 127;
        const float d = fp16_f32(ld16u(blk));
        return ((blk[2 + (t >> 3)] >> (t & 7)) & 1u) ? d : -d;
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 84;
        const int t = k & 255;
        const int n = t >> 7;
        const int rem = t & 127;
        const int j = rem >> 5;
        const int l = rem & 31;
        const int is = 8 * n + 2 * j + (l >> 4);
        const uint8_t scb = b[is];
        const int q = (b[16 + 32 * n + l] >> (2 * j)) & 3;
        return fp16_f32(ld16u(b + 80)) * (float)(scb & 0xFu) * (float)q - fp16_f32(ld16u(b + 82)) * (float)(scb >> 4);
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 144;
        const int t = k & 255;
        const int ib = t >> 5;
        const int r = t & 31;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const uint8_t qb = b[16 + ((ib >> 1) << 5) + r];
        const int q = (ib & 1) ? (qb >> 4) : (qb & 0xF);
        return fp16_f32(ld16u(b)) * (float)sc * (float)q - fp16_f32(ld16u(b + 2)) * (float)mn;
    } else if constexpr (FMT == FMT_G_Q5_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 176;
        const int t = k & 255;
        const int ib = t >> 5;
        const int r = t & 31;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const uint8_t qb = b[48 + ((ib >> 1) << 5) + r];
        const int qlo = (ib & 1) ? (qb >> 4) : (qb & 0xF);
        const int qhi = ((b[16 + r] >> ib) & 1) << 4;
        return fp16_f32(ld16u(b)) * (float)sc * (float)(qlo | qhi) - fp16_f32(ld16u(b + 2)) * (float)mn;
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 210;
        const int t = k & 255;
        const int h128 = t >> 7;
        const int rem = t & 127;
        const int qgrp = rem >> 5;  // 0..3
        const int l = rem & 31;
        const int is = l >> 4;
        const uint8_t* ql = b + h128 * 64;
        const uint8_t* qh = b + 128 + h128 * 32;
        const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
        const uint8_t qlv = (qgrp & 1) ? ql[l + 32] : ql[l];
        const int lo4 = (qgrp >= 2) ? (qlv >> 4) : (qlv & 0xF);
        const int hi2 = (qh[l] >> (2 * qgrp)) & 3;
        const int q = (lo4 | (hi2 << 4)) - 32;
        return fp16_f32(ld16u(b + 208)) * (float)sc[is + 2 * qgrp] * (float)q;
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 110;
        const int t = k & 255;
        const int n128 = t >> 7;
        const int rem = t & 127;
        const int j32 = rem >> 5;
        const int l = rem & 31;
        const int q2 = (b[32 + n128 * 32 + l] >> (2 * j32)) & 3;
        const int mb = (b[l] >> (4 * n128 + j32)) & 1;
        const int q = q2 - (mb ? 0 : 4);
        const int sc = q3k_scale_at(b + 96, t >> 4);
        return fp16_f32(ld16u(b + 108)) * (float)sc * (float)q;
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 66;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint8_t* gidx = b + 2 + ib * 8;
        const uint32_t aux = ld32u(gidx + 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
        const uint64_t gval = gqtab::iq2xxs_grid[gidx[l]];
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ2_XS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 74;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint8_t sc_n = (l < 2) ? (b[66 + ib] & 0xFu) : (b[66 + ib] >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
        const uint16_t v = ld16u(b + 2 + (ib * 4 + l) * 2);
        const uint64_t gval = gqtab::iq2xs_grid[v & 511u];
        const uint32_t sgn = ksigns_even8(v >> 9);
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 82;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint8_t sc_n = (l < 2) ? (b[74 + ib] & 0xFu) : (b[74 + ib] >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
        const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = gqtab::iq2s_grid[idx];
        const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 98;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint32_t aux = ld32u(b + 66 + ib * 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const uint8_t qidx = b[2 + ib * 8 + l * 2 + (j >> 2)];
        const uint32_t g32 = gqtab::iq3xxs_grid[qidx];
        const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ3_S) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 110;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const int sc_n = (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
        const float db = fp16_f32(ld16u(b)) * (float)(1 + 2 * sc_n);
        const uint32_t qh = (uint32_t)b[66 + ib];
        const uint32_t idx = (uint32_t)b[2 + ib * 8 + l * 2 + (j >> 2)] | ((qh << (8 - 2 * l - (j >> 2))) & 256u);
        const uint32_t g32 = gqtab::iq3s_grid[idx];
        const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
        const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ4_NL) {
        const uint8_t* blk = rp + (size_t)(k >> 5) * 18;
        const int r = k & 31;
        const uint8_t qb = (r < 16) ? (blk[2 + r] & 0xFu) : (blk[2 + r - 16] >> 4);
        return fp16_f32(ld16u(blk)) * (float)gqtab::kvalues_iq4nl[qb];
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 136;
        const int t = k & 255;
        const int ib = t >> 5, r = t & 31;
        const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((ld16u(b + 2) >> (2 * ib)) & 3u) << 4);
        const float dl = fp16_f32(ld16u(b)) * (float)(ls - 32);
        const uint8_t* qp = b + 8 + ib * 16;
        const uint8_t qb = (r < 16) ? (qp[r] & 0xFu) : (qp[r - 16] >> 4);
        return dl * (float)gqtab::kvalues_iq4nl[qb];
    } else {
        return 0.0f;
    }
}

// Fast 8-weight lane decoder for one 256-weight superblock (or 8 consecutive elements at k0 = s*256 + lane*8).
// Outputs 8 float32 weights in `w[0..7]` with exact per-block dequantization.
template <int FMT>
__device__ __forceinline__ void decode_8_f32(const uint8_t* __restrict__ rp, int sb_idx, int lane, float (&w)[8],
                                             const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    const int ib = lane >> 2;   // 0..7 (32-elem sub-block)
    const int l  = lane & 3;    // 0..3 (8-elem chunk within sub-block)
    if constexpr (FMT == FMT_G_BF16) {
        const uint8_t* p = rp + (size_t)(sb_idx * 256 + lane * 8) * 2;
        uint4 u;
        memcpy(&u, p, 16);
        w[0] = bf16_f32((uint16_t)(u.x & 0xFFFFu));
        w[1] = bf16_f32((uint16_t)(u.x >> 16));
        w[2] = bf16_f32((uint16_t)(u.y & 0xFFFFu));
        w[3] = bf16_f32((uint16_t)(u.y >> 16));
        w[4] = bf16_f32((uint16_t)(u.z & 0xFFFFu));
        w[5] = bf16_f32((uint16_t)(u.z >> 16));
        w[6] = bf16_f32((uint16_t)(u.w & 0xFFFFu));
        w[7] = bf16_f32((uint16_t)(u.w >> 16));
    } else if constexpr (FMT == FMT_G_F16) {
        const uint8_t* p = rp + (size_t)(sb_idx * 256 + lane * 8) * 2;
        uint4 u;
        memcpy(&u, p, 16);
        h2_unpack(u.x, w[0], w[1]);
        h2_unpack(u.y, w[2], w[3]);
        h2_unpack(u.z, w[4], w[5]);
        h2_unpack(u.w, w[6], w[7]);
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(sb_idx * 8 + ib) * 34;
        const float d = fp16_f32(ld16u(blk));
        const uint32_t q0 = ld32u(blk + 2 + l * 8);
        const uint32_t q1 = ld32u(blk + 6 + l * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = d * (float)(int8_t)((q0 >> (8 * j)) & 0xFFu);
            w[j + 4] = d * (float)(int8_t)((q1 >> (8 * j)) & 0xFFu);
        }
    } else if constexpr (FMT == FMT_G_Q1_0) {
        const uint8_t* blk = rp + (size_t)(sb_idx * 2 + (lane >> 4)) * 18;
        const float d = fp16_f32(ld16u(blk));
        const uint8_t bits = blk[2 + (lane & 15)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = ((bits >> j) & 1u) ? d : -d;
        }
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 84;
        const int n = ib >> 2;
        const int j32 = ib & 3;
        const int l0 = l * 8;
        const int is = (ib << 1) | (l >> 1);
        const uint8_t scb = b[is];
        const float ds = fp16_f32(ld16u(b + 80)) * (float)(scb & 0xFu);
        const float dm = fp16_f32(ld16u(b + 82)) * (float)(scb >> 4);
        const uint8_t* qs = b + 16 + n * 32 + l0;
        const uint32_t u0 = ld32u(qs);
        const uint32_t u1 = ld32u(qs + 4);
        const int sh = 2 * j32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = (int)((u0 >> (8 * j + sh)) & 3u);
            const int q1 = (int)((u1 >> (8 * j + sh)) & 3u);
            w[j]     = fmaf(ds, (float)q0, -dm);
            w[j + 4] = fmaf(ds, (float)q1, -dm);
        }
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 144;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const float ds = fp16_f32(ld16u(b)) * (float)sc;
        const float dm = fp16_f32(ld16u(b + 2)) * (float)mn;
        const uint8_t* qs = b + 16 + ((ib >> 1) << 5) + l * 8;
        const uint32_t u0 = ld32u(qs);
        const uint32_t u1 = ld32u(qs + 4);
        const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = (int)((u0 >> (8 * j + sh)) & 0xFu);
            const int q1 = (int)((u1 >> (8 * j + sh)) & 0xFu);
            w[j]     = fmaf(ds, (float)q0, -dm);
            w[j + 4] = fmaf(ds, (float)q1, -dm);
        }
    } else if constexpr (FMT == FMT_G_Q5_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 176;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const float ds = fp16_f32(ld16u(b)) * (float)sc;
        const float dm = fp16_f32(ld16u(b + 2)) * (float)mn;
        const uint8_t* qs = b + 48 + ((ib >> 1) << 5) + l * 8;
        const uint8_t* qh = b + 16 + l * 8;
        const uint32_t u0 = ld32u(qs), u1 = ld32u(qs + 4);
        const uint32_t h0 = ld32u(qh), h1 = ld32u(qh + 4);
        const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = (int)((u0 >> (8 * j + sh)) & 0xFu) | (int)(((h0 >> (8 * j + ib)) & 1u) << 4);
            const int q1 = (int)((u1 >> (8 * j + sh)) & 0xFu) | (int)(((h1 >> (8 * j + ib)) & 1u) << 4);
            w[j]     = fmaf(ds, (float)q0, -dm);
            w[j + 4] = fmaf(ds, (float)q1, -dm);
        }
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 210;
        const float d = fp16_f32(ld16u(b + 208));
        const int h128 = ib >> 2;     // 0 or 1
        const int qgrp = ib & 3;      // 0..3
        const int l0 = l * 8;         // 0, 8, 16, 24
        const int is = l >> 1;        // 0 for l=0,1 (0..15); 1 for l=2,3 (16..31)
        const uint8_t* ql = b + h128 * 64 + ((qgrp & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + h128 * 32 + l0;
        const int8_t sc = ((const int8_t*)(b + 192 + h128 * 8))[is + 2 * qgrp];
        const float eff = d * (float)sc;
        const int qh_sh = 2 * qgrp;
        const int ql_sh = (qgrp >= 2) ? 4 : 0;
        const uint32_t ql0 = ld32u(ql), ql1 = ld32u(ql + 4);
        const uint32_t qh0 = ld32u(qh), qh1 = ld32u(qh + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo0 = (int)((ql0 >> (8 * j + ql_sh)) & 0xFu);
            const int hi0 = (int)((qh0 >> (8 * j + qh_sh)) & 3u);
            const int lo1 = (int)((ql1 >> (8 * j + ql_sh)) & 0xFu);
            const int hi1 = (int)((qh1 >> (8 * j + qh_sh)) & 3u);
            w[j]     = eff * (float)((lo0 | (hi0 << 4)) - 32);
            w[j + 4] = eff * (float)((lo1 | (hi1 << 4)) - 32);
        }
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 110;
        const float d = fp16_f32(ld16u(b + 108));
        const int n128 = ib >> 2;
        const int j32 = ib & 3;
        const int l0 = l * 8;
        const int is = (ib << 1) | (l >> 1);  // 16-elem sub-block 0..15
        const float eff = d * (float)q3k_scale_at(b + 96, is);
        const uint8_t* qs = b + 32 + n128 * 32 + l0;
        const uint8_t* hm = b + l0;
        const int qsh = 2 * j32;
        const int hsh = 4 * n128 + j32;
        const uint32_t qs0 = ld32u(qs), qs1 = ld32u(qs + 4);
        const uint32_t hm0 = ld32u(hm), hm1 = ld32u(hm + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q2_0 = (int)((qs0 >> (8 * j + qsh)) & 3u);
            const int mb_0 = (int)((hm0 >> (8 * j + hsh)) & 1u);
            const int q2_1 = (int)((qs1 >> (8 * j + qsh)) & 3u);
            const int mb_1 = (int)((hm1 >> (8 * j + hsh)) & 1u);
            w[j]     = eff * (float)(q2_0 - (mb_0 ? 0 : 4));
            w[j + 4] = eff * (float)(q2_1 - (mb_1 ? 0 : 4));
        }
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)sb_idx * 66;
        const uint8_t* gidx = b + 2 + ib * 8;
        const uint32_t aux = ld32u(gidx + 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
        const uint64_t gval = iq2_tab ? iq2_tab[gidx[l]] : gqtab::iq2xxs_grid[gidx[l]];
        const uint32_t g0 = (uint32_t)gval;
        const uint32_t g1 = (uint32_t)(gval >> 32);
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
            w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ2_XS) {
        const uint8_t* b = rp + (size_t)sb_idx * 74;
        const uint8_t sc_n = (l < 2) ? (b[66 + ib] & 0xFu) : (b[66 + ib] >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
        const uint16_t v = ld16u(b + 2 + (ib * 4 + l) * 2);
        const uint64_t gval = iq2_tab ? iq2_tab[v & 511u] : gqtab::iq2xs_grid[v & 511u];
        const uint32_t g0 = (uint32_t)gval;
        const uint32_t g1 = (uint32_t)(gval >> 32);
        const uint32_t sgn = ksigns_even8(v >> 9);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
            w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)sb_idx * 82;
        const uint8_t sc_n = (l < 2) ? (b[74 + ib] & 0xFu) : (b[74 + ib] >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
        const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iq2_tab ? iq2_tab[idx] : gqtab::iq2s_grid[idx];
        const uint32_t g0 = (uint32_t)gval;
        const uint32_t g1 = (uint32_t)(gval >> 32);
        const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
            w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)sb_idx * 98;
        const uint32_t aux = ld32u(b + 66 + ib * 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const uint16_t qpair = ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t g0 = iq3_tab ? iq3_tab[qpair & 0xFFu] : gqtab::iq3xxs_grid[qpair & 0xFFu];
        const uint32_t g1 = iq3_tab ? iq3_tab[qpair >> 8]    : gqtab::iq3xxs_grid[qpair >> 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
            w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ3_S) {
        const uint8_t* b = rp + (size_t)sb_idx * 110;
        const int sc_n = (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
        const float db = fp16_f32(ld16u(b)) * (float)(1 + 2 * sc_n);
        const uint32_t qh = (uint32_t)b[66 + ib];
        const uint16_t qpair = ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t i1 = (uint32_t)(qpair & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
        const uint32_t i2 = (uint32_t)(qpair >> 8)    | ((qh << (7 - 2 * l)) & 256u);
        const uint32_t g0 = iq3_tab ? iq3_tab[i1] : gqtab::iq3s_grid[i1];
        const uint32_t g1 = iq3_tab ? iq3_tab[i2] : gqtab::iq3s_grid[i2];
        const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
            w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ4_NL) {
        const uint8_t* blk = rp + (size_t)(sb_idx * 8 + ib) * 18;
        const float d = fp16_f32(ld16u(blk));
        const uint8_t* qp = blk + 2 + (l & 1) * 8;
        const int sh = (l >= 2) ? 4 : 0;
        const uint32_t u0 = ld32u(qp), u1 = ld32u(qp + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = d * (float)gqtab::kvalues_iq4nl[(u0 >> (8 * j + sh)) & 0xFu];
            w[j + 4] = d * (float)gqtab::kvalues_iq4nl[(u1 >> (8 * j + sh)) & 0xFu];
        }
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)sb_idx * 136;
        const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((ld16u(b + 2) >> (2 * ib)) & 3u) << 4);
        const float dl = fp16_f32(ld16u(b)) * (float)(ls - 32);
        const uint8_t* qp = b + 8 + ib * 16 + (l & 1) * 8;
        const int sh = (l >= 2) ? 4 : 0;
        const uint32_t u0 = ld32u(qp), u1 = ld32u(qp + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * (float)gqtab::kvalues_iq4nl[(u0 >> (8 * j + sh)) & 0xFu];
            w[j + 4] = dl * (float)gqtab::kvalues_iq4nl[(u1 >> (8 * j + sh)) & 0xFu];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = 0.0f;
    }
}

template <int FMT>
__device__ __forceinline__ bool can_fast_decode8(int k0, int lk, int K) {
    if (k0 + lk + 8 > K) return false;
    if constexpr (FMT == FMT_G_BF16 || FMT == FMT_G_F16 || FMT == FMT_G_Q8_0 || FMT == FMT_G_IQ4_NL) return true;
    else if constexpr (FMT == FMT_G_Q1_0) return ((k0 & ~127) + 128) <= K;
    else return ((k0 & ~255) + 256) <= K;
}

struct F8 { float v[8]; };

// Single-copy runtime-format 8-element decoder (noinline prevents 16x IR explosion across MoE/MTP/MLA kernels,
// returns F8 in 8 VGPRs with zero stack/scratch spill and higher occupancy across all AMD RDNA archs).
static __device__ __noinline__ F8 decode_8_f32_sw_val(int code, const uint8_t* rp, int sb_idx, int lane,
                                                      const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    F8 out;
    switch (code) {
        case FMT_G_Q1_0:    decode_8_f32<FMT_G_Q1_0>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q2_K:    decode_8_f32<FMT_G_Q2_K>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q3_K:    decode_8_f32<FMT_G_Q3_K>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q4_K:    decode_8_f32<FMT_G_Q4_K>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q5_K:    decode_8_f32<FMT_G_Q5_K>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q6_K:    decode_8_f32<FMT_G_Q6_K>(rp, sb_idx, lane, out.v); break;
        case FMT_G_IQ2_XXS: decode_8_f32<FMT_G_IQ2_XXS>(rp, sb_idx, lane, out.v, iq2_tab, iq3_tab); break;
        case FMT_G_IQ2_XS:  decode_8_f32<FMT_G_IQ2_XS>(rp, sb_idx, lane, out.v, iq2_tab, iq3_tab); break;
        case FMT_G_IQ2_S:   decode_8_f32<FMT_G_IQ2_S>(rp, sb_idx, lane, out.v, iq2_tab, iq3_tab); break;
        case FMT_G_IQ3_XXS: decode_8_f32<FMT_G_IQ3_XXS>(rp, sb_idx, lane, out.v, iq2_tab, iq3_tab); break;
        case FMT_G_IQ3_S:   decode_8_f32<FMT_G_IQ3_S>(rp, sb_idx, lane, out.v, iq2_tab, iq3_tab); break;
        case FMT_G_IQ4_NL:  decode_8_f32<FMT_G_IQ4_NL>(rp, sb_idx, lane, out.v); break;
        case FMT_G_IQ4_XS:  decode_8_f32<FMT_G_IQ4_XS>(rp, sb_idx, lane, out.v); break;
        case FMT_G_Q8_0:    decode_8_f32<FMT_G_Q8_0>(rp, sb_idx, lane, out.v); break;
        case FMT_G_BF16:    decode_8_f32<FMT_G_BF16>(rp, sb_idx, lane, out.v); break;
        case FMT_G_F16:     decode_8_f32<FMT_G_F16>(rp, sb_idx, lane, out.v); break;
        default:
#pragma unroll
            for (int i = 0; i < 8; ++i) out.v[i] = 0.f;
            break;
    }
    return out;
}

__device__ __forceinline__ void decode_8_f32_sw(int code, const uint8_t* rp, int sb_idx, int lane, float (&w)[8],
                                                const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    const F8 r = decode_8_f32_sw_val(code, rp, sb_idx, lane, iq2_tab, iq3_tab);
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = r.v[i];
}

// Fast-path inline decoder for ALL 4 official GSQ-RCO quant families (IQ2_XXS, IQ2_S, Q2_K, Q3_K),
// dense/MLA/DFly formats (Q8_0, BF16, F16), and companion mixed-quant formats (IQ4_XS, IQ3_XXS, Q4_K, Q6_K)
// across RDNA4/RDNA3/RDNA3.5/RDNA2, eliminating per-superblock noinline ABI call overhead while
// delegating the remaining rare formats to decode_8_f32_sw_val.
__device__ __forceinline__ void decode_8_f32_sw_fast(int code, const uint8_t* rp, int sb_idx, int lane, float (&w)[8],
                                                     const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    if (code == FMT_G_IQ2_XXS)      decode_8_f32<FMT_G_IQ2_XXS>(rp, sb_idx, lane, w, iq2_tab, iq3_tab);
    else if (code == FMT_G_IQ2_S)   decode_8_f32<FMT_G_IQ2_S>(rp, sb_idx, lane, w, iq2_tab, iq3_tab);
    else if (code == FMT_G_Q2_K)    decode_8_f32<FMT_G_Q2_K>(rp, sb_idx, lane, w);
    else if (code == FMT_G_Q3_K)    decode_8_f32<FMT_G_Q3_K>(rp, sb_idx, lane, w);
    else if (code == FMT_G_Q8_0)    decode_8_f32<FMT_G_Q8_0>(rp, sb_idx, lane, w);
    else if (code == FMT_G_BF16)    decode_8_f32<FMT_G_BF16>(rp, sb_idx, lane, w);
    else if (code == FMT_G_F16)     decode_8_f32<FMT_G_F16>(rp, sb_idx, lane, w);
    else if (code == FMT_G_IQ4_XS)  decode_8_f32<FMT_G_IQ4_XS>(rp, sb_idx, lane, w);
    else if (code == FMT_G_IQ3_XXS) decode_8_f32<FMT_G_IQ3_XXS>(rp, sb_idx, lane, w, iq2_tab, iq3_tab);
    else if (code == FMT_G_Q4_K)    decode_8_f32<FMT_G_Q4_K>(rp, sb_idx, lane, w);
    else if (code == FMT_G_Q6_K)    decode_8_f32<FMT_G_Q6_K>(rp, sb_idx, lane, w);
    else                            decode_8_f32_sw(code, rp, sb_idx, lane, w, iq2_tab, iq3_tab);
}

static __device__ __noinline__ float decode_elem_sw(int code, const uint8_t* rp, int k) {
    switch (code) {
        case FMT_G_Q1_0:    return decode_elem<FMT_G_Q1_0>(rp, k);
        case FMT_G_Q2_K:    return decode_elem<FMT_G_Q2_K>(rp, k);
        case FMT_G_Q3_K:    return decode_elem<FMT_G_Q3_K>(rp, k);
        case FMT_G_Q4_K:    return decode_elem<FMT_G_Q4_K>(rp, k);
        case FMT_G_Q5_K:    return decode_elem<FMT_G_Q5_K>(rp, k);
        case FMT_G_Q6_K:    return decode_elem<FMT_G_Q6_K>(rp, k);
        case FMT_G_IQ2_XXS: return decode_elem<FMT_G_IQ2_XXS>(rp, k);
        case FMT_G_IQ2_XS:  return decode_elem<FMT_G_IQ2_XS>(rp, k);
        case FMT_G_IQ2_S:   return decode_elem<FMT_G_IQ2_S>(rp, k);
        case FMT_G_IQ3_XXS: return decode_elem<FMT_G_IQ3_XXS>(rp, k);
        case FMT_G_IQ3_S:   return decode_elem<FMT_G_IQ3_S>(rp, k);
        case FMT_G_IQ4_NL:  return decode_elem<FMT_G_IQ4_NL>(rp, k);
        case FMT_G_IQ4_XS:  return decode_elem<FMT_G_IQ4_XS>(rp, k);
        case FMT_G_Q8_0:    return decode_elem<FMT_G_Q8_0>(rp, k);
        case FMT_G_BF16:    return decode_elem<FMT_G_BF16>(rp, k);
        case FMT_G_F16:     return decode_elem<FMT_G_F16>(rp, k);
        default: return 0.f;
    }
}

// Fast-path inline element decoder for MLA (attn_k_b K=192 / attn_v_b K=512), DFly2.1 rank-128 out_proj,
// and embed_tokens — eliminates millions of noinline ABI calls per decode step on Q8_0 / BF16 / F16 / IQ4_NL.
__device__ __forceinline__ float decode_elem_sw_fast(int code, const uint8_t* rp, int k) {
    if (code == FMT_G_Q8_0)       return decode_elem<FMT_G_Q8_0>(rp, k);
    else if (code == FMT_G_BF16)  return decode_elem<FMT_G_BF16>(rp, k);
    else if (code == FMT_G_F16)   return decode_elem<FMT_G_F16>(rp, k);
    else if (code == FMT_G_IQ4_NL) return decode_elem<FMT_G_IQ4_NL>(rp, k);
    else                          return decode_elem_sw(code, rp, k);
}

// =================================================================================================
// 1. Dense Linear GEMV (M <= 16, handles K multiple of 32/128/256)
// =================================================================================================
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_gemv(const uint8_t* __restrict__ W, int N, int K,
                                                    const __half* __restrict__ X, float* __restrict__ Y, int M) {
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)row * rb;

    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;

        const int nsb = K >> 8;
        for (int s = 0; s < nsb; ++s) {
            float w[8];
            decode_8_f32<FMT>(rp, s, lane, w, iq2p, iq3p);
            const int k0 = s * 256 + lane * 8;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m0 + m < M) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + m) * K + k0);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    h2_unpack(xv.x, x0, x1);
                    h2_unpack(xv.y, x2, x3);
                    h2_unpack(xv.z, x4, x5);
                    h2_unpack(xv.w, x6, x7);
                    acc[m] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3 +
                              w[4] * x4 + w[5] * x5 + w[6] * x6 + w[7] * x7;
                }
            }
        }
        // Tail when K is not a multiple of 256 (e.g. K=128 for indexer/DFly2.1 out_proj, K=192 for attn_k_b).
        const int rem0 = nsb * 256;
        if (rem0 < K) {
            for (int k = rem0 + lane; k < K; k += 32) {
                const float wv = decode_elem<FMT>(rp, k);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m0 + m < M) acc[m] += wv * __half2float(X[(size_t)(m0 + m) * K + k]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + m < M) Y[(size_t)(m0 + m) * N + row] = v;
        }
    }
}

// =================================================================================================
// 2. Dense Linear Prefill GEMM (M > gemv_max_m): Strict Per-Architecture Paths
//    - RDNA4  (gfx120x): native gfx12 Wave32 WMMA 16x16x16 (BM=64, BN=64, BF16-safe FP16 clamp)
//    - RDNA3  (gfx110x): native gfx11 Wave32 WMMA 16x16x16 (BM=64, BN=64 discrete VRAM)
//    - RDNA3.5(gfx115x): native gfx11 Wave32 WMMA 16x16x16 (BM=32, BN=64 Strix Halo UMA)
//    - RDNA2  (gfx103x) & generic: Wave32 fdot2 LDS-tiled 64x64 GEMM (ZERO WMMA instructions)
// =================================================================================================

// Wave32 fdot2 LDS-tiled GEMM (RDNA2 gfx103x + non-WMMA AMD + CUDA fallback): 64x64 output tile, BK=32 (16 half2 pairs), 256 threads (4x4 per thread).
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_fdot2(const uint8_t* __restrict__ W, int N, int K,
                                                          const __half* __restrict__ X, float* __restrict__ Y, int M) {
    __shared__ uint32_t As[16][65];
    __shared__ uint32_t Bs[16][65];
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int ty = tid >> 4, tx = tid & 15;
    const size_t rb = gguf_row_bytes(FMT, K);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    const int lr = tid >> 2;       // 0..63 row inside 64-row tile
    const int lk = (tid & 3) * 8;  // 0, 8, 16, 24 inside BK=32
    const bool am = (m0 + lr) < M;
    const bool bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        uint4 ua = make_uint4(0u, 0u, 0u, 0u);
        uint4 ub = make_uint4(0u, 0u, 0u, 0u);
        if (am && k0 + lk < K) {
            if (k0 + lk + 8 <= K) {
                ua = *reinterpret_cast<const uint4*>(xp + k0 + lk);
            } else {
                float f[8] = {};
                for (int e = 0; e < 8 && k0 + lk + e < K; ++e) f[e] = __half2float(xp[k0 + lk + e]);
                ua.x = h2_pack(f[0], f[1]); ua.y = h2_pack(f[2], f[3]);
                ua.z = h2_pack(f[4], f[5]); ua.w = h2_pack(f[6], f[7]);
            }
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (can_fast_decode8<FMT>(k0, lk, K)) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
            ub.x = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
            ub.y = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
            ub.z = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
            ub.w = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
        }
        const int kk0 = lk >> 1;  // 0, 4, 8, 12
        As[kk0 + 0][lr] = ua.x; As[kk0 + 1][lr] = ua.y; As[kk0 + 2][lr] = ua.z; As[kk0 + 3][lr] = ua.w;
        Bs[kk0 + 0][lr] = ub.x; Bs[kk0 + 1][lr] = ub.y; Bs[kk0 + 2][lr] = ub.z; Bs[kk0 + 3][lr] = ub.w;
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = h2_dot_f32(a[i], b[j], acc[i][j]);
        }
        hy4_sync_lds();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n < N) Y[(size_t)m * N + n] = acc[i][j];
        }
    }
}

#if !HY4_CUDA
using wmma_h8  = _Float16 __attribute__((ext_vector_type(8)));
using wmma_h16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f8  = float __attribute__((ext_vector_type(8)));

// RDNA4 (gfx120x) native WMMA 16x16x16 GEMM: 64x64 tile, BK=32, 8 waves (2x4), 256 threads.
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_wmma_g12(const uint8_t* __restrict__ W, int N, int K,
                                                             const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int ST = 40;  // 32 + 8 bank-conflict pad (16-byte aligned)
    __shared__ __align__(16) _Float16 Xs[64][ST];
    __shared__ __align__(16) _Float16 Ws[64][ST];
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;  // 2x4 waves -> each wave does 2x1 tiles of 16x16 (32x16)
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const size_t rb = gguf_row_bytes(FMT, K);

    wmma_f8 acc[2];
    acc[0] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const bool am = (m0 + lr) < M, bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (am && k0 + lk + 8 <= K) {
            *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(xp + k0 + lk);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[lr][lk + e] = (am && k0 + lk + e < K) ? (_Float16)__half2float(xp[k0 + lk + e]) : (_Float16)0.0f;
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (can_fast_decode8<FMT>(k0, lk, K)) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)clamp_fp16_safe(wf[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)0.0f;
        }
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h8 bf = *reinterpret_cast<const wmma_h8*>(&Ws[wn * 16 + l16][kk * 16 + hi * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_h8 af = *reinterpret_cast<const wmma_h8*>(&Xs[wm * 32 + i * 16 + l16][kk * 16 + hi * 8]);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc[i]);
            }
        }
        hy4_sync_lds();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + wn * 16 + l16;
        if (col >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = m0 + wm * 32 + i * 16 + 8 * hi + q;
            if (row < M) Y[(size_t)row * N + col] = acc[i][q];
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M;
#endif
}

// RDNA3 (gfx110x discrete VRAM) native WMMA 16x16x16 GEMM: 64x64 tile, BK=32, 8 waves (2x4), 256 threads.
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_wmma_g11_rdna3(const uint8_t* __restrict__ W, int N, int K,
                                                                   const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[64][ST];
    __shared__ __align__(16) _Float16 Ws[64][ST];
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const size_t rb = gguf_row_bytes(FMT, K);

    wmma_f8 acc[2];
    acc[0] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const bool am = (m0 + lr) < M, bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (am && k0 + lk + 8 <= K) {
            *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(xp + k0 + lk);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[lr][lk + e] = (am && k0 + lk + e < K) ? (_Float16)__half2float(xp[k0 + lk + e]) : (_Float16)0.0f;
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (can_fast_decode8<FMT>(k0, lk, K)) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)clamp_fp16_safe(wf[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h16 bf = *reinterpret_cast<const wmma_h16*>(&Ws[wn * 16 + l16][kk * 16]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_h16 af = *reinterpret_cast<const wmma_h16*>(&Xs[wm * 32 + i * 16 + l16][kk * 16]);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + wn * 16 + l16;
        if (col >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = m0 + wm * 32 + i * 16 + 2 * q + hi;
            if (row < M) Y[(size_t)row * N + col] = acc[i][q];
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M;
#endif
}

// RDNA3.5 (gfx115x Strix Halo 128 GB UMA) native WMMA 16x16x16 GEMM: BM=64, BN=64, BK=32, 8 waves (2x4 -> 2x1 tiles/wave).
// Matches 64-row weight reuse to halve LPDDR5X UMA weight traffic vs BM=32 while keeping distinct gfx115x compilation.
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_wmma_g11_rdna35(const uint8_t* __restrict__ W, int N, int K,
                                                                    const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[64][ST];
    __shared__ __align__(16) _Float16 Ws[64][ST];
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const size_t rb = gguf_row_bytes(FMT, K);

    wmma_f8 acc[2];
    acc[0] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const bool am = (m0 + lr) < M, bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (am && k0 + lk + 8 <= K) {
            *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(xp + k0 + lk);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[lr][lk + e] = (am && k0 + lk + e < K) ? (_Float16)__half2float(xp[k0 + lk + e]) : (_Float16)0.0f;
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (can_fast_decode8<FMT>(k0, lk, K)) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)clamp_fp16_safe(wf[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h16 bf = *reinterpret_cast<const wmma_h16*>(&Ws[wn * 16 + l16][kk * 16]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_h16 af = *reinterpret_cast<const wmma_h16*>(&Xs[wm * 32 + i * 16 + l16][kk * 16]);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + wn * 16 + l16;
        if (col >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = m0 + wm * 32 + i * 16 + 2 * q + hi;
            if (row < M) Y[(size_t)row * N + col] = acc[i][q];
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M;
#endif
}
#endif  // !HY4_CUDA

template <int FMT>
inline void launch_gguf_linear_t(hipStream_t s, const void* W, int N, int K, const __half* X, float* Y, int M) {
    const HipArch arch = hip_device_arch();
    const ArchTuning tun = arch_tuning(arch);
    if (M <= tun.gemv_max_m && M <= 16) {
        dim3 grid((N + 7) / 8);
        if (M <= 1)      hipLaunchKernelGGL((k_gguf_gemv<FMT, 1>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else if (M <= 2) hipLaunchKernelGGL((k_gguf_gemv<FMT, 2>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else if (M <= 4) hipLaunchKernelGGL((k_gguf_gemv<FMT, 4>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else             hipLaunchKernelGGL((k_gguf_gemv<FMT, 8>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
#if !HY4_CUDA
    if (tun.use_wmma_g12) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        hipLaunchKernelGGL((k_gguf_gemm_wmma_g12<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
    if (tun.use_wmma_g11_rdna35) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        hipLaunchKernelGGL((k_gguf_gemm_wmma_g11_rdna35<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
    if (tun.use_wmma_g11_rdna3) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        hipLaunchKernelGGL((k_gguf_gemm_wmma_g11_rdna3<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
#endif
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    hipLaunchKernelGGL((k_gguf_gemm_fdot2<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
}

// F32 weights with fp16 activations (e.g. GGUF blk.{L}.indexer.proj.weight [16, 3072] F32)
template <int MT>
__global__ void __launch_bounds__(256) k_gguf_linear_f32_h(const float* __restrict__ W, int N, int K,
                                                            const __half* __restrict__ X, float* __restrict__ Y, int M) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float* wp = W + (size_t)row * K;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
        for (int k = lane; k < K; k += 32) {
            const float w = wp[k];
#pragma unroll
            for (int m = 0; m < MT; ++m)
                if (m0 + m < M) acc[m] += w * __half2float(X[(size_t)(m0 + m) * K + k]);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m0 + m < M) Y[(size_t)(m0 + m) * N + row] = v;
        }
    }
}

// 2D-tiled FP32-weight x FP16-activation GEMM for prefill (M >= 16, e.g. indexer.head_weight_projection [16, 3072] F32).
// Fixes the 2-workgroup serial-M bottleneck (1,078 ms on R9700, 1,495 ms on Strix Halo -> ~3-5 ms).
// Uses the EXACT same 32-lane stride-32 FP32 accumulation + XOR butterfly tree as k_gguf_linear_f32_h -> 100% bit-exact (0 ULP diff!).
// Grid: ((N+7)/8, (M+7)/8), Block: 256 (8 waves x 1 row/wave, 8 tokens/CTA, 1 KiB LDS -> max occupancy).
__global__ void __launch_bounds__(256) k_gguf_linear_f32_h_pf(const float* __restrict__ W, int N, int K,
                                                              const __half* __restrict__ X, float* __restrict__ Y, int M) {
    __shared__ float sX[8][32];
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int row = (int)blockIdx.x * 8 + wave;
    const int m0 = (int)blockIdx.y * 8;
    const bool r_ok = row < N;
    const float* wp = r_ok ? (W + (size_t)row * K) : nullptr;
    const int gm_ld = m0 + wave;
    const __half* xp = (gm_ld < M) ? (X + (size_t)gm_ld * K) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gk = k0 + lane;
        sX[wave][lane] = (xp && gk < K) ? __half2float(xp[gk]) : 0.f;
        __syncthreads();
        if (r_ok && gk < K) {
            const float w = wp[gk];
#pragma unroll
            for (int m = 0; m < 8; ++m)
                if (m0 + m < M) acc[m] += w * sX[m][lane];
        }
        __syncthreads();
    }
    if (!r_ok) return;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
        if (lane == 0 && m0 + m < M) Y[(size_t)(m0 + m) * N + row] = v;
    }
}

inline void linear_h_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M) {
    if (fmt == 101) {  // FMT_F32
        if (M >= 16) {
            hip_turbo_stats().f32_pf_tiled_hits.fetch_add(1, std::memory_order_relaxed);
            dim3 grid((N + 7) / 8, (M + 7) / 8);
            hipLaunchKernelGGL(k_gguf_linear_f32_h_pf, grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
            return;
        }
        dim3 grid((N + 7) / 8);
        if (M <= 1)      hipLaunchKernelGGL((k_gguf_linear_f32_h<1>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        else if (M <= 4) hipLaunchKernelGGL((k_gguf_linear_f32_h<4>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        else             hipLaunchKernelGGL((k_gguf_linear_f32_h<8>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        return;
    }
    switch (fmt) {
        case FMT_G_Q1_0:    launch_gguf_linear_t<FMT_G_Q1_0>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q2_K:    launch_gguf_linear_t<FMT_G_Q2_K>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q3_K:    launch_gguf_linear_t<FMT_G_Q3_K>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q4_K:    launch_gguf_linear_t<FMT_G_Q4_K>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q5_K:    launch_gguf_linear_t<FMT_G_Q5_K>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q6_K:    launch_gguf_linear_t<FMT_G_Q6_K>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ2_XXS: launch_gguf_linear_t<FMT_G_IQ2_XXS>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ2_XS:  launch_gguf_linear_t<FMT_G_IQ2_XS>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ2_S:   launch_gguf_linear_t<FMT_G_IQ2_S>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ3_XXS: launch_gguf_linear_t<FMT_G_IQ3_XXS>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ3_S:   launch_gguf_linear_t<FMT_G_IQ3_S>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ4_NL:  launch_gguf_linear_t<FMT_G_IQ4_NL>(s, W, N, K, X, Y, M); break;
        case FMT_G_IQ4_XS:  launch_gguf_linear_t<FMT_G_IQ4_XS>(s, W, N, K, X, Y, M); break;
        case FMT_G_Q8_0:    launch_gguf_linear_t<FMT_G_Q8_0>(s, W, N, K, X, Y, M); break;
        case FMT_G_BF16:    launch_gguf_linear_t<FMT_G_BF16>(s, W, N, K, X, Y, M); break;
        case FMT_G_F16:     launch_gguf_linear_t<FMT_G_F16>(s, W, N, K, X, Y, M); break;
        default:
            fprintf(stderr, "linear_h_gguf: unsupported fmt %d\n", fmt);
            exit(2);
    }
}

// =================================================================================================
// 3. Embeddings (4-stream iHC & 1-stream DFly2.1/MTP) for all GGUF formats
// =================================================================================================
template <int STREAMS>
__global__ void k_embed_gguf(int fmt, const uint8_t* __restrict__ W, int K, const int32_t* __restrict__ ids, float* __restrict__ out, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int64_t id = ids[t];
    const size_t rb = gguf_row_bytes(fmt, K);
    const uint8_t* rp = W + (size_t)id * rb;
    for (int d = threadIdx.x; d < K; d += blockDim.x) {
        const float v = decode_elem_sw_fast(fmt, rp, d);
#pragma unroll
        for (int h = 0; h < STREAMS; ++h) out[((size_t)t * STREAMS + h) * K + d] = v;
    }
}

template <int STREAMS>
inline void embed_gguf_sw(hipStream_t s, int fmt, const void* W, int K, const int32_t* ids, float* out, int T) {
    if (!is_gguf_fmt(fmt)) { fprintf(stderr, "embed_gguf_sw: unsupported fmt %d\n", fmt); exit(2); }
    hipLaunchKernelGGL((k_embed_gguf<STREAMS>), dim3(T), dim3(256), 0, s, fmt, (const uint8_t*)W, K, ids, out, T);
}

inline void embed_hc_gguf(hipStream_t s, int fmt, const void* W, const int32_t* ids, float* x, int T, int K = 3072) {
    embed_gguf_sw<4>(s, fmt, W, K, ids, x, T);
}

inline void embed_rows_gguf(hipStream_t s, int fmt, const void* W, int K, const int32_t* ids, float* out, int T) {
    embed_gguf_sw<1>(s, fmt, W, K, ids, out, T);
}

// =================================================================================================
// 4. GGUF MLA attn_k_b ([NH][512][192]) & attn_v_b ([NH][256][512]) Decode & Prefill Dequant
// =================================================================================================
__global__ void __launch_bounds__(256) k_dequant_gguf_kb(int fmt, const uint8_t* __restrict__ Wkb, __half* __restrict__ wk_out, int NH, bool transpose_to_nope_major) {
    const int r = blockIdx.x;  // h*512 + c
    const int h = r >> 9, c = r & 511;
    const size_t rb = gguf_row_bytes(fmt, 192);
    const uint8_t* rp = Wkb + (size_t)r * rb;
    for (int i = threadIdx.x; i < 192; i += blockDim.x) {
        const __half v = __float2half(clamp_fp16_safe(decode_elem_sw_fast(fmt, rp, i)));
        if (transpose_to_nope_major) wk_out[((size_t)h * 192 + i) * 512 + c] = v;
        else wk_out[((size_t)h * 512 + c) * 192 + i] = v;
    }
}

__global__ void __launch_bounds__(256) k_dequant_gguf_vb(int fmt, const uint8_t* __restrict__ Wvb, __half* __restrict__ wv_out, int NH) {
    const int r = blockIdx.x;  // h*256 + j
    const size_t rb = gguf_row_bytes(fmt, 512);
    const uint8_t* rp = Wvb + (size_t)r * rb;
    __half* dst = wv_out + (size_t)r * 512;
    for (int c = threadIdx.x; c < 512; c += blockDim.x) {
        dst[c] = __float2half(clamp_fp16_safe(decode_elem_sw_fast(fmt, rp, c)));
    }
}

inline void dequant_gguf_kvb(hipStream_t s, int kb_fmt, const void* Wkb, int vb_fmt, const void* Wvb,
                              __half* wk_layer, __half* wv_layer, int NH, bool transpose_k) {
    if (!is_gguf_fmt(kb_fmt)) { fprintf(stderr, "dequant_gguf_kvb kb_fmt=%d\n", kb_fmt); exit(2); }
    if (!is_gguf_fmt(vb_fmt)) { fprintf(stderr, "dequant_gguf_kvb vb_fmt=%d\n", vb_fmt); exit(2); }
    hipLaunchKernelGGL(k_dequant_gguf_kb, dim3(NH * 512), dim3(192), 0, s, kb_fmt, (const uint8_t*)Wkb, wk_layer, NH, transpose_k);
    hipLaunchKernelGGL(k_dequant_gguf_vb, dim3(NH * 256), dim3(256), 0, s, vb_fmt, (const uint8_t*)Wvb, wv_layer, NH);
}

__device__ __forceinline__ void gq_rope_pair(float x0, float x1, int pos, int i, float theta, float& o0, float& o1) {
    const float freq = 1.0f / powf(theta, (float)(2 * i) / 64.0f);
    const float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    o0 = x0 * cs - x1 * sn;
    o1 = x0 * sn + x1 * cs;
}

template <int MT>
__device__ __forceinline__ void mla_q_dec_rope_tail(int tid, int h, int NH, int M,
                                                   const float* __restrict__ q_b, __half* __restrict__ qa,
                                                   int p0_use, float theta, int tp_n,
                                                   const uint8_t (&tpd)[8],
                                                   const uint8_t* __restrict__ tp_depth_dev) {
    for (int idx = tid; idx < MT * 32; idx += 256) {
        const int m = idx >> 5, i = idx & 31;
        if (m >= M) continue;
        const float* qp = q_b + ((size_t)m * NH + h) * 256 + 192 + 2 * i;
        const int d_use = tp_depth_dev ? (int)tp_depth_dev[m & 7] : (int)tpd[m & 7];
        const int rpos = (tp_n > 0) ? (p0_use + d_use) : (p0_use + m);
        float o0, o1;
        gq_rope_pair(qp[0], qp[1], rpos, i, theta, o0, o1);
        *reinterpret_cast<__half2*>(qa + ((size_t)m * NH + h) * 576 + 512 + 2 * i) = __floats2half2_rn(o0, o1);
    }
}

// Decode Q-absorb + RoPE reading GGUF attn_k_b ([NH][512][192]) directly (grid: (NH, 32), block: 256 -> 8 waves x 2 latent cols = 16 cols/block).
template <int MT>
__global__ void __launch_bounds__(256) k_mla_prep_q_dec_gguf(int fmt, const uint8_t* __restrict__ Wkb, const float* __restrict__ q_b,
                                                              __half* __restrict__ qa, int M, int NH, int p0, float theta,
                                                              int tp_n, uint8_t tp_d0, uint8_t tp_d1, uint8_t tp_d2, uint8_t tp_d3,
                                                              uint8_t tp_d4, uint8_t tp_d5, uint8_t tp_d6, uint8_t tp_d7,
                                                              const int* __restrict__ p0_dev, const uint8_t* __restrict__ tp_depth_dev = nullptr) {
    const int h = blockIdx.x, cb = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ float qs[MT][192];
    for (int idx = tid; idx < MT * 192; idx += 256) {
        const int m = idx / 192, i = idx - m * 192;
        qs[m][i] = (m < M) ? q_b[((size_t)m * NH + h) * 256 + i] : 0.f;
    }
    __syncthreads();
    const size_t rb = gguf_row_bytes(fmt, 192);
    const int c0 = cb * 16 + wave * 2;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int c = c0 + rr;
        const uint8_t* rp = Wkb + ((size_t)h * 512 + c) * rb;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
        for (int i = lane; i < 192; i += 32) {
            const float wv = decode_elem_sw_fast(fmt, rp, i);
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += wv * qs[m][i];
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m < M) qa[((size_t)m * NH + h) * 576 + c] = __float2half(v);
        }
    }
    if (cb != 0) return;
    const int p0_use = p0_dev ? *p0_dev : p0;
    const uint8_t tpd[8] = {tp_d0, tp_d1, tp_d2, tp_d3, tp_d4, tp_d5, tp_d6, tp_d7};
    mla_q_dec_rope_tail<MT>(tid, h, NH, M, q_b, qa, p0_use, theta, tp_n, tpd, tp_depth_dev);
}

// FMT-specialized decode Q-absorb + RoPE: stages the q_nope slice (192 floats = 48 uint4
// per head/token; q_b rows are padded to 256 with 64 RoPE elements at [192..255]) into LDS
// once per block, then unpacks 8 contiguous GGUF weights per lane (lane 0..23 covers K=192)
// via decode_8_f32<FMT> instead of six scalar decode_elem_sw_fast calls per row. For all
// specialized formats decode_8_f32<FMT>(rp, 0, lane) at lane<24 is bit-identical to
// decode_elem<FMT>(rp, lane*8+j) with the same gguf_row_bytes(FMT, 192) row stride used
// by the generic kernel (256-wide K-quant/IQ superblocks share sb_idx=0 across k<192).
// IQ codebooks use compile-time LDS staging via IqLdsConst<FMT>.
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_mla_prep_q_dec_gguf_t(const uint8_t* __restrict__ Wkb, const float* __restrict__ q_b,
                                                               __half* __restrict__ qa, int M, int NH, int p0, float theta,
                                                               int tp_n, uint8_t tp_d0, uint8_t tp_d1, uint8_t tp_d2, uint8_t tp_d3,
                                                               uint8_t tp_d4, uint8_t tp_d5, uint8_t tp_d6, uint8_t tp_d7,
                                                               const int* __restrict__ p0_dev, const uint8_t* __restrict__ tp_depth_dev = nullptr) {
    const int h = blockIdx.x, cb = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint4 qs4[MT * 48];
    __shared__ IqLdsConst<FMT> s_iq;
    s_iq.load_and_sync();
    for (int idx = tid; idx < MT * 48; idx += 256) {
        const int m = idx / 48, c4 = idx - m * 48;
        qs4[idx] = (m < M) ? *reinterpret_cast<const uint4*>(q_b + ((size_t)m * NH + h) * 256 + c4 * 4)
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    hy4_sync_lds();
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const size_t rb = gguf_row_bytes(FMT, 192);
    const int c0 = cb * 16 + wave * 2;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int c = c0 + rr;
        const uint8_t* rp = Wkb + ((size_t)h * 512 + c) * rb;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
        if (lane < 24) {
            float w[8];
            decode_8_f32<FMT>(rp, 0, lane, w, iq2p, iq3p);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 x0 = qs4[m * 48 + lane * 2];
                const uint4 x1 = qs4[m * 48 + lane * 2 + 1];
                acc[m] = fmaf(w[0], __uint_as_float(x0.x), acc[m]);
                acc[m] = fmaf(w[1], __uint_as_float(x0.y), acc[m]);
                acc[m] = fmaf(w[2], __uint_as_float(x0.z), acc[m]);
                acc[m] = fmaf(w[3], __uint_as_float(x0.w), acc[m]);
                acc[m] = fmaf(w[4], __uint_as_float(x1.x), acc[m]);
                acc[m] = fmaf(w[5], __uint_as_float(x1.y), acc[m]);
                acc[m] = fmaf(w[6], __uint_as_float(x1.z), acc[m]);
                acc[m] = fmaf(w[7], __uint_as_float(x1.w), acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m < M) qa[((size_t)m * NH + h) * 576 + c] = __float2half(v);
        }
    }
    if (cb != 0) return;
    const int p0_use = p0_dev ? *p0_dev : p0;
    const uint8_t tpd[8] = {tp_d0, tp_d1, tp_d2, tp_d3, tp_d4, tp_d5, tp_d6, tp_d7};
    mla_q_dec_rope_tail<MT>(tid, h, NH, M, q_b, qa, p0_use, theta, tp_n, tpd, tp_depth_dev);
}

// Decode V-up + sigmoid(gate) reading GGUF attn_v_b ([NH][256][512]) directly (grid: (NH, 16), block: 256 -> 8 waves x 2 rows).
template <int MT>
__global__ void __launch_bounds__(256) k_mla_vup_dec_gguf(int fmt, const uint8_t* __restrict__ Wvb, const __half* __restrict__ ctx,
                                                           const float* __restrict__ gate, __half* __restrict__ o, int M, int NH) {
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int j0 = (blockIdx.y * 8 + wave) * 2;
    __shared__ __align__(16) uint4 xs[MT * 64];
    for (int idx = tid; idx < MT * 64; idx += 256) {
        const int m = idx >> 6, c8 = idx & 63;
        xs[idx] = (m < M) ? *reinterpret_cast<const uint4*>(ctx + ((size_t)m * NH + h) * 512 + c8 * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const size_t rb = gguf_row_bytes(fmt, 512);
    for (int rr = 0; rr < 2; ++rr) {
        const int j = j0 + rr;
        const uint8_t* rp = Wvb + ((size_t)h * 256 + j) * rb;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
        for (int s = 0; s < 2; ++s) {
            float wf[8];
            decode_8_f32_sw_fast(fmt, rp, s, lane, wf);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 xv = xs[m * 64 + s * 32 + lane];
                float x0, x1, x2, x3, x4, x5, x6, x7;
                h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
                h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
                acc[m] += wf[0]*x0 + wf[1]*x1 + wf[2]*x2 + wf[3]*x3 +
                          wf[4]*x4 + wf[5]*x5 + wf[6]*x6 + wf[7]*x7;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m < M) {
                const size_t gi = ((size_t)m * NH + h) * 256 + j;
                if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
                o[gi] = __float2half(v);
            }
        }
    }
}

template <int FMT>
inline void launch_mla_prep_q_dec_t(hipStream_t s, const void* Wkb, const float* q_b, __half* qa, int M, int NH, int p0, float theta,
                                    int tp_n, uint8_t d0, uint8_t d1, uint8_t d2, uint8_t d3,
                                    uint8_t d4, uint8_t d5, uint8_t d6, uint8_t d7,
                                    const int* p0_dev, const uint8_t* tp_depth_dev) {
    dim3 g(NH, 32);
    if (M <= 1)      hipLaunchKernelGGL((k_mla_prep_q_dec_gguf_t<FMT, 1>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 2) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf_t<FMT, 2>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 4) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf_t<FMT, 4>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 6) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf_t<FMT, 6>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else             hipLaunchKernelGGL((k_mla_prep_q_dec_gguf_t<FMT, 8>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
}

inline void mla_prep_q_dec_gguf(hipStream_t s, int fmt, const void* Wkb, const float* q_b, __half* qa, int M, int NH, int p0, float theta,
                                 int tp_n = 0, const uint8_t* tp_d = nullptr, const int* p0_dev = nullptr, const uint8_t* tp_depth_dev = nullptr) {
    if (!is_gguf_fmt(fmt)) { fprintf(stderr, "mla_prep_q_dec_gguf: unsupported fmt %d\n", fmt); exit(2); }
    hip_turbo_stats().mla_fast_inline_hits.fetch_add(1, std::memory_order_relaxed);
    const uint8_t d0 = tp_d ? tp_d[0] : 0, d1 = tp_d ? tp_d[1] : 0, d2 = tp_d ? tp_d[2] : 0, d3 = tp_d ? tp_d[3] : 0;
    const uint8_t d4 = tp_d ? tp_d[4] : 0, d5 = tp_d ? tp_d[5] : 0, d6 = tp_d ? tp_d[6] : 0, d7 = tp_d ? tp_d[7] : 0;
#define HY4_MLA_QDEC_T(F) launch_mla_prep_q_dec_t<F>(s, Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev)
    switch (fmt) {
        case FMT_G_Q8_0:    HY4_MLA_QDEC_T(FMT_G_Q8_0);    return;
        case FMT_G_Q6_K:    HY4_MLA_QDEC_T(FMT_G_Q6_K);    return;
        case FMT_G_Q5_K:    HY4_MLA_QDEC_T(FMT_G_Q5_K);    return;
        case FMT_G_Q4_K:    HY4_MLA_QDEC_T(FMT_G_Q4_K);    return;
        case FMT_G_IQ4_XS:  HY4_MLA_QDEC_T(FMT_G_IQ4_XS);  return;
        case FMT_G_IQ4_NL:  HY4_MLA_QDEC_T(FMT_G_IQ4_NL);  return;
        case FMT_G_IQ3_S:   HY4_MLA_QDEC_T(FMT_G_IQ3_S);   return;
        case FMT_G_IQ3_XXS: HY4_MLA_QDEC_T(FMT_G_IQ3_XXS); return;
        case FMT_G_Q3_K:    HY4_MLA_QDEC_T(FMT_G_Q3_K);    return;
        case FMT_G_Q2_K:    HY4_MLA_QDEC_T(FMT_G_Q2_K);    return;
        case FMT_G_IQ2_S:   HY4_MLA_QDEC_T(FMT_G_IQ2_S);   return;
        case FMT_G_IQ2_XS:  HY4_MLA_QDEC_T(FMT_G_IQ2_XS);  return;
        case FMT_G_IQ2_XXS: HY4_MLA_QDEC_T(FMT_G_IQ2_XXS); return;
        case FMT_G_BF16:    HY4_MLA_QDEC_T(FMT_G_BF16);    return;
        case FMT_G_F16:     HY4_MLA_QDEC_T(FMT_G_F16);     return;
        default: break;  // FMT_G_Q1_0 and any other format: generic runtime-switched kernel
    }
#undef HY4_MLA_QDEC_T
    dim3 g(NH, 32);
    if (M <= 1)      hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<1>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 2) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<2>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 4) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<4>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else if (M <= 6) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<6>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
    else             hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<8>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev, tp_depth_dev);
}

inline void mla_vup_dec_gguf(hipStream_t s, int fmt, const void* Wvb, const __half* ctx, const float* gate, __half* o, int M, int NH) {
    if (!is_gguf_fmt(fmt)) { fprintf(stderr, "mla_vup_dec_gguf: unsupported fmt %d\n", fmt); exit(2); }
    hip_turbo_stats().mla_fast_inline_hits.fetch_add(1, std::memory_order_relaxed);
    dim3 g(NH, 16);
    if (M <= 1)      hipLaunchKernelGGL((k_mla_vup_dec_gguf<1>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 2) hipLaunchKernelGGL((k_mla_vup_dec_gguf<2>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 4) hipLaunchKernelGGL((k_mla_vup_dec_gguf<4>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 6) hipLaunchKernelGGL((k_mla_vup_dec_gguf<6>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else             hipLaunchKernelGGL((k_mla_vup_dec_gguf<8>), g, dim3(256), 0, s, fmt, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
}

// =================================================================================================
// 5. GGUF MoE Expert Decode + Grouped Prefill (ALL 16 formats + mixed gate_code != up_code != dn_code)
//    Body layout in sec4 arena: [1536 gate rows][1536 up rows][1536 down rows] (NO sq_xd_dn prefix).
//    ExpertDev bytes: [0..7]=body_off, [8..11]=dn_off, [12]=gate_code, [13]=dn_code, [14]=pad, [15]=up_code (0=>gate_code).
//    Exact Hy4.1 SwiGLU: min(silu(gate), 10.0) * clamp(up, -10.0, +10.0).
// =================================================================================================
template <int FMT, int MT>
__device__ __forceinline__ void gguf_row_dot_1536_inline(const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                         const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    for (int s = 0; s < 6; ++s) {
        float wf[8];
        decode_8_f32<FMT>(rp, s, lane, wf, iq2_tab, iq3_tab);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xv = xs[m * 192 + s * 32 + lane];
            float x0, x1, x2, x3, x4, x5, x6, x7;
            h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
            h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
            acc[m] += wf[0]*x0 + wf[1]*x1 + wf[2]*x2 + wf[3]*x3 +
                      wf[4]*x4 + wf[5]*x5 + wf[6]*x6 + wf[7]*x7;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gguf_row_dot_sw(int code, const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    for (int s = 0; s < 6; ++s) {
        const F8 wf = decode_8_f32_sw_val(code, rp, s, lane, iq2_tab, iq3_tab);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xv = xs[m * 192 + s * 32 + lane];
            float x0, x1, x2, x3, x4, x5, x6, x7;
            h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
            h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
            acc[m] += wf.v[0]*x0 + wf.v[1]*x1 + wf.v[2]*x2 + wf.v[3]*x3 +
                      wf.v[4]*x4 + wf.v[5]*x5 + wf.v[6]*x6 + wf.v[7]*x7;
        }
    }
}

// Zero-ABI-call inline row-dot for ALL 4 official GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + IQ4_XS/IQ3_XXS/Q4_K/Q6_K,
// keeping the MT-token FMA loop shared (compact I-cache, low VGPRs) while inlining decode_8_f32_sw_fast across all 4 AMD arches.
template <int MT>
__device__ __forceinline__ void gguf_row_dot_sw_fast(int code, const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                     const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    for (int s = 0; s < 6; ++s) {
        float wf[8];
        decode_8_f32_sw_fast(code, rp, s, lane, wf, iq2_tab, iq3_tab);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xv = xs[m * 192 + s * 32 + lane];
            float x0, x1, x2, x3, x4, x5, x6, x7;
            h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
            h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
            acc[m] += wf[0]*x0 + wf[1]*x1 + wf[2]*x2 + wf[3]*x3 +
                      wf[4]*x4 + wf[5]*x5 + wf[6]*x6 + wf[7]*x7;
        }
    }
}

// RDNA3.5 UMA fast row-dot: delegates to gguf_row_dot_sw_fast (covers IQ2_XXS, IQ2_S, Q2_K, Q3_K, IQ4_XS, IQ3_XXS, Q4_K, Q6_K).
template <int MT>
__device__ __forceinline__ void gguf_row_dot_sw_rdna35(int code, const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                       const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    gguf_row_dot_sw_fast<MT>(code, rp, xs, lane, acc, iq2_tab, iq3_tab);
}

// Compact 2 KiB LDS codebook staging for MoE decode across RDNA4/RDNA3/RDNA3.5/RDNA2 (holds IQ2_XXS, IQ3_XXS, or IQ3_S in 2 KiB vs 8 KiB,
// keeping MT=8 DFly2.1 decode at 26 KiB < 32 KiB for 2 WGs/CU and MT=1 at 5 KiB; larger 4-8 KiB tables like IQ2_S read L1 const cache directly).
struct IqLdsCompact2K {
    union {
        uint64_t u64[256];  // 2 KiB: iq2xxs(256)
        uint32_t u32[512];  // 2 KiB: iq3xxs(256) or iq3s(512)
    };
};

__device__ __forceinline__ bool fmt_uses_iq64_compact2k(int code) {
    return code == FMT_G_IQ2_XXS;
}

__device__ __forceinline__ bool fmt_uses_iq32_compact2k(int code) {
    return code == FMT_G_IQ3_XXS || code == FMT_G_IQ3_S;
}

__device__ __forceinline__ bool fmt_uses_iq_compact2k(int code) {
    return fmt_uses_iq64_compact2k(code) || fmt_uses_iq32_compact2k(code);
}

__device__ __forceinline__ void load_iq_lds_compact2k(int code, IqLdsCompact2K& s) {
    const int tid = threadIdx.x;
    if (code == FMT_G_IQ2_XXS) {
        s.u64[tid] = gqtab::iq2xxs_grid[tid];
    } else if (code == FMT_G_IQ3_XXS) {
        s.u32[tid] = gqtab::iq3xxs_grid[tid];
    } else if (code == FMT_G_IQ3_S) {
        s.u32[tid] = gqtab::iq3s_grid[tid];
        s.u32[tid + 256] = gqtab::iq3s_grid[tid + 256];
    }
}


__device__ __forceinline__ float hy4_swiglu_clamp(float g, float u) {
    // Official Hy4.1 routed-expert SwiGLU clamp: gate <= +10.0 (no lower bound), up in [-10.0, +10.0].
    const float gc = fminf(g, 10.0f);
    const float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return (gc / (1.0f + expf(-gc))) * uc;
}

// GGUF MoE Decode GU + SwiGLU (grid: (192, min(512, P)), block: 256; RDNA4/RDNA3/RDNA2).
// Uses compact 2 KiB IqLdsCompact2K (26 KiB < 32 KiB at MT=8) + inlined gguf_row_dot_sw_fast. Supports gate_code != up_code!
template <int MT>
__global__ void __launch_bounds__(256) k_moe_gu_gguf_dec(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                          const __half* __restrict__ z, const int* __restrict__ cnt, const int* __restrict__ off,
                                                          const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ nact,
                                                          __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    uint64_t body_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    const uint8_t gate_code = ex_raw[(size_t)e * 16 + 12];
    const uint8_t up_raw = ex_raw[(size_t)e * 16 + 15];
    const uint8_t up_code = up_raw ? up_raw : gate_code;
    __shared__ uint4 xs[MT * 192];
    __shared__ IqLdsCompact2K s_iq;
    load_iq_lds_compact2k(gate_code, s_iq);
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < n) {
            if (zf) {
                const float* zp = zf + (size_t)(pairs[base + m] >> 4) * 1536 + c * 8;
                const float4 a = *(const float4*)zp, b = *(const float4*)(zp + 4);
                v.x = h2_pack(a.x, a.y); v.y = h2_pack(a.z, a.w);
                v.z = h2_pack(b.x, b.y); v.w = h2_pack(b.z, b.w);
            } else {
                v = *(const uint4*)(z + (size_t)(pairs[base + m] >> 4) * 1536 + c * 8);
            }
        }
        xs[i] = v;
    }
    __syncthreads();
    const uint64_t* g_iq64 = fmt_uses_iq64_compact2k(gate_code) ? s_iq.u64 : nullptr;
    const uint32_t* g_iq32 = fmt_uses_iq32_compact2k(gate_code) ? s_iq.u32 : nullptr;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const size_t gate_rb = gguf_row_bytes(gate_code, 1536);
    const size_t up_rb = gguf_row_bytes(up_code, 1536);
    const uint8_t* wg = sec4 + body_off;
    const uint8_t* wu = wg + (size_t)1536 * gate_rb;
    const bool swap_lds = (up_code != gate_code) && fmt_uses_iq_compact2k(up_code);
    auto run = [&](auto tag) {
        constexpr int MTE = decltype(tag)::value;
        float ag[MTE], au[MTE];
#pragma unroll
        for (int m = 0; m < MTE; ++m) { ag[m] = 0.f; au[m] = 0.f; }
        gguf_row_dot_sw_fast<MTE>(gate_code, wg + (size_t)r * gate_rb, xs, lane, ag, g_iq64, g_iq32);
        const uint64_t* u_iq64 = (up_code == gate_code) ? g_iq64 : nullptr;
        const uint32_t* u_iq32 = (up_code == gate_code) ? g_iq32 : nullptr;
        if (swap_lds) {
            __syncthreads();
            load_iq_lds_compact2k(up_code, s_iq);
            __syncthreads();
            u_iq64 = fmt_uses_iq64_compact2k(up_code) ? s_iq.u64 : nullptr;
            u_iq32 = fmt_uses_iq32_compact2k(up_code) ? s_iq.u32 : nullptr;
        }
        gguf_row_dot_sw_fast<MTE>(up_code, wu + (size_t)r * up_rb, xs, lane, au, u_iq64, u_iq32);
#pragma unroll
        for (int m = 0; m < MTE; ++m) {
            float g = ag[m], u = au[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
            if (lane == 0 && m < n) {
                h2[(size_t)(base + m) * 1536 + r] = __float2half(hy4_swiglu_clamp(g, u));
            }
        }
    };
    if (n <= 1) run(std::integral_constant<int, 1>{});
    else if (n <= 2) run(std::integral_constant<int, (2 < MT ? 2 : MT)>{});
    else if (n <= 4) run(std::integral_constant<int, (4 < MT ? 4 : MT)>{});
    else if (n <= 8) run(std::integral_constant<int, (8 < MT ? 8 : MT)>{});
    else run(std::integral_constant<int, MT>{});
}

// GGUF MoE Decode Down (grid: (96, min(512, P)), block: 256; each wave = 2 output rows; RDNA4/RDNA3/RDNA2).
// Uses compact 2 KiB IqLdsCompact2K + inlined gguf_row_dot_sw_fast.
template <int MT>
__global__ void __launch_bounds__(256) k_moe_dn_gguf_dec(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                          const float* __restrict__ topk_w, const int* __restrict__ cnt, const int* __restrict__ off,
                                                          const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ nact,
                                                          const __half* __restrict__ h2, float* __restrict__ y) {
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const uint8_t dn_code = ex_raw[(size_t)e * 16 + 13];
    __shared__ uint4 xs[MT * 192];
    __shared__ IqLdsCompact2K s_iq;
    load_iq_lds_compact2k(dn_code, s_iq);
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        xs[i] = (m < n) ? *(const uint4*)(h2 + (size_t)(base + m) * 1536 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const uint64_t* iq64 = fmt_uses_iq64_compact2k(dn_code) ? s_iq.u64 : nullptr;
    const uint32_t* iq32 = fmt_uses_iq32_compact2k(dn_code) ? s_iq.u32 : nullptr;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    const size_t rb = gguf_row_bytes(dn_code, 1536);
    const uint8_t* dn = sec4 + body_off + dn_off;
    auto run = [&](auto tag) {
        constexpr int MTE = decltype(tag)::value;
        for (int rr = 0; rr < 2; ++rr) {
            const int r = r0 + rr;
            float a[MTE];
#pragma unroll
            for (int m = 0; m < MTE; ++m) a[m] = 0.f;
            gguf_row_dot_sw_fast<MTE>(dn_code, dn + (size_t)r * rb, xs, lane, a, iq64, iq32);
#pragma unroll
            for (int m = 0; m < MTE; ++m) {
                float v = a[m];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
                if (lane == 0 && m < n) {
                    const int pid = pairs[base + m];
                    y[(size_t)pid * 1536 + r] = v * topk_w[pid];
                }
            }
        }
    };
    if (n <= 1) run(std::integral_constant<int, 1>{});
    else if (n <= 2) run(std::integral_constant<int, (2 < MT ? 2 : MT)>{});
    else if (n <= 4) run(std::integral_constant<int, (4 < MT ? 4 : MT)>{});
    else if (n <= 8) run(std::integral_constant<int, (8 < MT ? 8 : MT)>{});
    else run(std::integral_constant<int, MT>{});
}

#if !HY4_CUDA
// RDNA3.5 (gfx115x Strix Halo UMA) dedicated MoE Decode GU + SwiGLU: compact 2 KiB LDS + inlined hot-format dot
// (eliminates per-superblock noinline ABI call overhead and 8 KiB LDS occupancy cliff on 40-CU Strix Halo,
// leaving RDNA4/RDNA3/RDNA2 decode kernels untouched).
template <int MT>
__global__ void __launch_bounds__(256) k_moe_gu_gguf_dec_rdna35(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                                 const __half* __restrict__ z, const int* __restrict__ cnt, const int* __restrict__ off,
                                                                 const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ nact,
                                                                 __half* __restrict__ h2, const float* __restrict__ zf) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    uint64_t body_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    const uint8_t gate_code = ex_raw[(size_t)e * 16 + 12];
    const uint8_t up_raw = ex_raw[(size_t)e * 16 + 15];
    const uint8_t up_code = up_raw ? up_raw : gate_code;
    __shared__ uint4 xs[MT * 192];
    __shared__ IqLdsCompact2K s_iq;
    load_iq_lds_compact2k(gate_code, s_iq);
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < n) {
            if (zf) {
                const float* zp = zf + (size_t)(pairs[base + m] >> 4) * 1536 + c * 8;
                const float4 a = *(const float4*)zp, b = *(const float4*)(zp + 4);
                v.x = h2_pack(a.x, a.y); v.y = h2_pack(a.z, a.w);
                v.z = h2_pack(b.x, b.y); v.w = h2_pack(b.z, b.w);
            } else {
                v = *(const uint4*)(z + (size_t)(pairs[base + m] >> 4) * 1536 + c * 8);
            }
        }
        xs[i] = v;
    }
    __syncthreads();
    const uint64_t* g_iq64 = fmt_uses_iq64_compact2k(gate_code) ? s_iq.u64 : nullptr;
    const uint32_t* g_iq32 = fmt_uses_iq32_compact2k(gate_code) ? s_iq.u32 : nullptr;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const size_t gate_rb = gguf_row_bytes(gate_code, 1536);
    const size_t up_rb = gguf_row_bytes(up_code, 1536);
    const uint8_t* wg = sec4 + body_off;
    const uint8_t* wu = wg + (size_t)1536 * gate_rb;
    const bool swap_lds = (up_code != gate_code) && fmt_uses_iq_compact2k(up_code);
    auto run = [&](auto tag) {
        constexpr int MTE = decltype(tag)::value;
        float ag[MTE], au[MTE];
#pragma unroll
        for (int m = 0; m < MTE; ++m) { ag[m] = 0.f; au[m] = 0.f; }
        gguf_row_dot_sw_rdna35<MTE>(gate_code, wg + (size_t)r * gate_rb, xs, lane, ag, g_iq64, g_iq32);
        const uint64_t* u_iq64 = (up_code == gate_code) ? g_iq64 : nullptr;
        const uint32_t* u_iq32 = (up_code == gate_code) ? g_iq32 : nullptr;
        if (swap_lds) {
            __syncthreads();
            load_iq_lds_compact2k(up_code, s_iq);
            __syncthreads();
            u_iq64 = fmt_uses_iq64_compact2k(up_code) ? s_iq.u64 : nullptr;
            u_iq32 = fmt_uses_iq32_compact2k(up_code) ? s_iq.u32 : nullptr;
        }
        gguf_row_dot_sw_rdna35<MTE>(up_code, wu + (size_t)r * up_rb, xs, lane, au, u_iq64, u_iq32);
#pragma unroll
        for (int m = 0; m < MTE; ++m) {
            float g = ag[m], u = au[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
            if (lane == 0 && m < n) {
                h2[(size_t)(base + m) * 1536 + r] = __float2half(hy4_swiglu_clamp(g, u));
            }
        }
    };
    if (n <= 1) run(std::integral_constant<int, 1>{});
    else if (n <= 2) run(std::integral_constant<int, (2 < MT ? 2 : MT)>{});
    else if (n <= 4) run(std::integral_constant<int, (4 < MT ? 4 : MT)>{});
    else if (n <= 8) run(std::integral_constant<int, (8 < MT ? 8 : MT)>{});
    else run(std::integral_constant<int, MT>{});
#else
    (void)sec4; (void)ex_raw; (void)z; (void)cnt; (void)off; (void)pairs; (void)active; (void)nact; (void)h2; (void)zf;
#endif
}

// RDNA3.5 (gfx115x Strix Halo UMA) dedicated MoE Decode Down: compact 2 KiB LDS + inlined hot-format dot.
template <int MT>
__global__ void __launch_bounds__(256) k_moe_dn_gguf_dec_rdna35(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                                 const float* __restrict__ topk_w, const int* __restrict__ cnt, const int* __restrict__ off,
                                                                 const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ nact,
                                                                 const __half* __restrict__ h2, float* __restrict__ y) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const uint8_t dn_code = ex_raw[(size_t)e * 16 + 13];
    __shared__ uint4 xs[MT * 192];
    __shared__ IqLdsCompact2K s_iq;
    load_iq_lds_compact2k(dn_code, s_iq);
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        xs[i] = (m < n) ? *(const uint4*)(h2 + (size_t)(base + m) * 1536 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const uint64_t* iq64 = fmt_uses_iq64_compact2k(dn_code) ? s_iq.u64 : nullptr;
    const uint32_t* iq32 = fmt_uses_iq32_compact2k(dn_code) ? s_iq.u32 : nullptr;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    const size_t rb = gguf_row_bytes(dn_code, 1536);
    const uint8_t* dn = sec4 + body_off + dn_off;
    auto run = [&](auto tag) {
        constexpr int MTE = decltype(tag)::value;
        for (int rr = 0; rr < 2; ++rr) {
            const int r = r0 + rr;
            float a[MTE];
#pragma unroll
            for (int m = 0; m < MTE; ++m) a[m] = 0.f;
            gguf_row_dot_sw_rdna35<MTE>(dn_code, dn + (size_t)r * rb, xs, lane, a, iq64, iq32);
#pragma unroll
            for (int m = 0; m < MTE; ++m) {
                float v = a[m];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
                if (lane == 0 && m < n) {
                    const int pid = pairs[base + m];
                    y[(size_t)pid * 1536 + r] = v * topk_w[pid];
                }
            }
        }
    };
    if (n <= 1) run(std::integral_constant<int, 1>{});
    else if (n <= 2) run(std::integral_constant<int, (2 < MT ? 2 : MT)>{});
    else if (n <= 4) run(std::integral_constant<int, (4 < MT ? 4 : MT)>{});
    else if (n <= 8) run(std::integral_constant<int, (8 < MT ? 8 : MT)>{});
    else run(std::integral_constant<int, MT>{});
#else
    (void)sec4; (void)ex_raw; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)active; (void)nact; (void)h2; (void)y;
#endif
}
#endif  // !HY4_CUDA

// Grouped MoE Prefill (M > dec_lim): RDNA2/generic Wave32 fdot2 tiled kernel (BM=32, BN=64, BK=32) for GU and DN.
// Consumes k_moe_route compact bucketed worklists (wl_e, wl_ty, wcnt_p) + inlined decode_8_f32_sw_fast.
template <bool IS_GU>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_fdot2(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                            const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                            const int* __restrict__ cnt, const int* __restrict__ off,
                                                            const int* __restrict__ pairs, const int* __restrict__ wl_e,
                                                            const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
                                                            __half* __restrict__ h2_out, float* __restrict__ y_out) {
    const int wi = blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0) + (int)blockIdx.z * 32;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code = up_raw ? up_raw : gate_code;
    const int dn_code = (int)ex_raw[(size_t)e * 16 + 13];
    const int code0 = IS_GU ? gate_code : dn_code;
    const size_t rb0 = gguf_row_bytes(code0, 1536);
    const size_t rb1 = IS_GU ? gguf_row_bytes(up_code, 1536) : 0u;
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb0) : nullptr;

    __shared__ uint32_t As[16][33];
    __shared__ uint32_t Bs0[16][65];
    __shared__ uint32_t Bs1[IS_GU ? 16 : 1][IS_GU ? 65 : 1];
    __shared__ int s_row[32];
    __shared__ IqLdsUnion s_iq;

    const int tid = threadIdx.x;
    if (tid < 32) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    load_iq_lds_runtime(code0, s_iq);
    __syncthreads();
    const uint64_t* iq64_0 = fmt_uses_iq64_lds(code0) ? s_iq.u64 : nullptr;
    const uint32_t* iq32_0 = fmt_uses_iq32_lds(code0) ? s_iq.u32 : nullptr;
    const uint64_t* iq64_1 = (IS_GU && up_code == gate_code) ? iq64_0 : nullptr;
    const uint32_t* iq32_1 = (IS_GU && up_code == gate_code) ? iq32_0 : nullptr;

    const int ty = tid >> 4;  // 0..15 -> 2 rows/thread
    const int tx = tid & 15;  // 0..15 -> 4 cols/thread
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    float ag[2][4], au[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { ag[i][j] = 0.f; au[i][j] = 0.f; }

    for (int k0 = 0; k0 < 1536; k0 += 32) {
        if (lr < 32) {
            uint4 ua = make_uint4(0u, 0u, 0u, 0u);
            if (s_row[lr] >= 0) ua = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
            const int kk0 = lk >> 1;
            As[kk0 + 0][lr] = ua.x; As[kk0 + 1][lr] = ua.y; As[kk0 + 2][lr] = ua.z; As[kk0 + 3][lr] = ua.w;
        }
        {
            const int sb = k0 >> 8;
            const int lane8 = ((k0 & 255) + lk) >> 3;
            const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb0;
            float wf[8];
            decode_8_f32_sw_fast(code0, wp0, sb, lane8, wf, iq64_0, iq32_0);
            const int kk0 = lk >> 1;
            Bs0[kk0 + 0][lr] = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
            Bs0[kk0 + 1][lr] = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
            Bs0[kk0 + 2][lr] = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
            Bs0[kk0 + 3][lr] = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
            if constexpr (IS_GU) {
                const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb1;
                decode_8_f32_sw_fast(up_code, wp1, sb, lane8, wf, iq64_1, iq32_1);
                Bs1[kk0 + 0][lr] = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
                Bs1[kk0 + 1][lr] = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
                Bs1[kk0 + 2][lr] = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
                Bs1[kk0 + 3][lr] = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
            }
        }
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint32_t a0 = As[kk][ty * 2 + 0], a1 = As[kk][ty * 2 + 1];
            uint32_t b0[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) b0[j] = Bs0[kk][tx + 16 * j];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ag[0][j] = h2_dot_f32(a0, b0[j], ag[0][j]);
                ag[1][j] = h2_dot_f32(a1, b0[j], ag[1][j]);
            }
            if constexpr (IS_GU) {
                uint32_t b1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) b1[j] = Bs1[kk][tx + 16 * j];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    au[0][j] = h2_dot_f32(a0, b1[j], au[0][j]);
                    au[1][j] = h2_dot_f32(a1, b1[j], au[1][j]);
                }
            }
        }
        hy4_sync_lds();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ml = m0 + ty * 2 + i;
        if (ml >= n) continue;
        const int pid = IS_GU ? (base + ml) : pairs[base + ml];
        const float wt = IS_GU ? 1.0f : topk_w[pid];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tx + 16 * j;
            if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[i][j], au[i][j]));
            else y_out[(size_t)pid * 1536 + col] = ag[i][j] * wt;
        }
    }
}

#if !HY4_CUDA
// RDNA4 (gfx120x) native WMMA grouped MoE prefill (BM=32 for wl16/wl32, BM=64 for wl64/wl128; BN=64, BK=32, 8 waves = 2x4).
// Consumes compact worklists (wl_e, wl_ty, wcnt_p) + inlined decode_8_f32_sw_fast (zero empty 3D WGs, 2x weight reuse at BM=64).
template <bool IS_GU, int BM = 32>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_wmma_g12(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                               const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                               const int* __restrict__ cnt, const int* __restrict__ off,
                                                               const int* __restrict__ pairs, const int* __restrict__ wl_e,
                                                               const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
                                                               __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(BM == 32 || BM == 64, "k_moe_gguf_pf_wmma_g12: BM must be 32 or 64");
    constexpr int MTW = BM / 32;
    const int wi = blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0) + (int)blockIdx.z * BM;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code = up_raw ? up_raw : gate_code;
    const int dn_code = (int)ex_raw[(size_t)e * 16 + 13];
    const int code0 = IS_GU ? gate_code : dn_code;
    const size_t rb0 = gguf_row_bytes(code0, 1536);
    const size_t rb1 = IS_GU ? gguf_row_bytes(up_code, 1536) : 0u;
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb0) : nullptr;

    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[BM][ST];
    __shared__ __align__(16) _Float16 Ws0[64][ST];
    __shared__ __align__(16) _Float16 Ws1[IS_GU ? 64 : 1][IS_GU ? ST : 1];
    __shared__ int s_row[BM];
    __shared__ IqLdsUnion s_iq;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    if (tid < BM) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    load_iq_lds_runtime(code0, s_iq);
    __syncthreads();
    const uint64_t* iq64_0 = fmt_uses_iq64_lds(code0) ? s_iq.u64 : nullptr;
    const uint32_t* iq32_0 = fmt_uses_iq32_lds(code0) ? s_iq.u32 : nullptr;
    const uint64_t* iq64_1 = (IS_GU && up_code == gate_code) ? iq64_0 : nullptr;
    const uint32_t* iq32_1 = (IS_GU && up_code == gate_code) ? iq32_0 : nullptr;

    wmma_f8 ag[MTW];
    wmma_f8 au[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        ag[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
        au[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    for (int k0 = 0; k0 < 1536; k0 += 32) {
        if (lr < BM) {
            if (s_row[lr] >= 0) *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
            else *reinterpret_cast<uint4*>(&Xs[lr][lk]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int sb = k0 >> 8;
            const int lane8 = ((k0 & 255) + lk) >> 3;
            const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb0;
            float wf[8];
            decode_8_f32_sw_fast(code0, wp0, sb, lane8, wf, iq64_0, iq32_0);
#pragma unroll
            for (int q = 0; q < 8; ++q) Ws0[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            if constexpr (IS_GU) {
                const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb1;
                decode_8_f32_sw_fast(up_code, wp1, sb, lane8, wf, iq64_1, iq32_1);
#pragma unroll
                for (int q = 0; q < 8; ++q) Ws1[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            }
        }
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_h8 af[MTW];
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                af[i] = *reinterpret_cast<const wmma_h8*>(&Xs[wm * (MTW * 16) + i * 16 + l16][kk * 16 + hi * 8]);
            }
            const wmma_h8 b0 = *reinterpret_cast<const wmma_h8*>(&Ws0[wn * 16 + l16][kk * 16 + hi * 8]);
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                ag[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[i], b0, ag[i]);
            }
            if constexpr (IS_GU) {
                const wmma_h8 b1 = *reinterpret_cast<const wmma_h8*>(&Ws1[wn * 16 + l16][kk * 16 + hi * 8]);
#pragma unroll
                for (int i = 0; i < MTW; ++i) {
                    au[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[i], b1, au[i]);
                }
            }
        }
        hy4_sync_lds();
    }
    const int col = n0 + wn * 16 + l16;
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int ml = m0 + wm * (MTW * 16) + i * 16 + 8 * hi + q;
            if (ml < n) {
                const int pid = IS_GU ? (base + ml) : pairs[base + ml];
                if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[i][q], au[i][q]));
                else y_out[(size_t)pid * 1536 + col] = ag[i][q] * topk_w[pid];
            }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// RDNA3 (gfx110x discrete VRAM) native WMMA grouped MoE prefill (BM=32 for wl16/wl32, BM=64 for wl64/wl128; BN=64, BK=32 + LDS IQ staging).
template <bool IS_GU, int BM = 32>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_wmma_g11_rdna3(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                                     const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                                     const int* __restrict__ cnt, const int* __restrict__ off,
                                                                     const int* __restrict__ pairs, const int* __restrict__ wl_e,
                                                                     const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
                                                                     __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    static_assert(BM == 32 || BM == 64, "k_moe_gguf_pf_wmma_g11_rdna3: BM must be 32 or 64");
    constexpr int MTW = BM / 32;
    const int wi = blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0) + (int)blockIdx.z * BM;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code = up_raw ? up_raw : gate_code;
    const int dn_code = (int)ex_raw[(size_t)e * 16 + 13];
    const int code0 = IS_GU ? gate_code : dn_code;
    const size_t rb0 = gguf_row_bytes(code0, 1536);
    const size_t rb1 = IS_GU ? gguf_row_bytes(up_code, 1536) : 0u;
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb0) : nullptr;

    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[BM][ST];
    __shared__ __align__(16) _Float16 Ws0[64][ST];
    __shared__ __align__(16) _Float16 Ws1[IS_GU ? 64 : 1][IS_GU ? ST : 1];
    __shared__ int s_row[BM];
    __shared__ IqLdsUnion s_iq;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    if (tid < BM) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    load_iq_lds_runtime(code0, s_iq);
    __syncthreads();
    const uint64_t* iq64_0 = fmt_uses_iq64_lds(code0) ? s_iq.u64 : nullptr;
    const uint32_t* iq32_0 = fmt_uses_iq32_lds(code0) ? s_iq.u32 : nullptr;
    const uint64_t* iq64_1 = (IS_GU && up_code == gate_code) ? iq64_0 : nullptr;
    const uint32_t* iq32_1 = (IS_GU && up_code == gate_code) ? iq32_0 : nullptr;

    wmma_f8 ag[MTW];
    wmma_f8 au[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        ag[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
        au[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    for (int k0 = 0; k0 < 1536; k0 += 32) {
        if (lr < BM) {
            if (s_row[lr] >= 0) *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
            else *reinterpret_cast<uint4*>(&Xs[lr][lk]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int sb = k0 >> 8;
            const int lane8 = ((k0 & 255) + lk) >> 3;
            const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb0;
            float wf[8];
            decode_8_f32_sw_fast(code0, wp0, sb, lane8, wf, iq64_0, iq32_0);
#pragma unroll
            for (int q = 0; q < 8; ++q) Ws0[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            if constexpr (IS_GU) {
                const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb1;
                decode_8_f32_sw_fast(up_code, wp1, sb, lane8, wf, iq64_1, iq32_1);
#pragma unroll
                for (int q = 0; q < 8; ++q) Ws1[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_h16 af[MTW];
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                af[i] = *reinterpret_cast<const wmma_h16*>(&Xs[wm * (MTW * 16) + i * 16 + l16][kk * 16]);
            }
            const wmma_h16 b0 = *reinterpret_cast<const wmma_h16*>(&Ws0[wn * 16 + l16][kk * 16]);
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                ag[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], b0, ag[i]);
            }
            if constexpr (IS_GU) {
                const wmma_h16 b1 = *reinterpret_cast<const wmma_h16*>(&Ws1[wn * 16 + l16][kk * 16]);
#pragma unroll
                for (int i = 0; i < MTW; ++i) {
                    au[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], b1, au[i]);
                }
            }
        }
        __syncthreads();
    }
    const int col = n0 + wn * 16 + l16;
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int ml = m0 + wm * (MTW * 16) + i * 16 + 2 * q + hi;
            if (ml < n) {
                const int pid = IS_GU ? (base + ml) : pairs[base + ml];
                if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[i][q], au[i][q]));
                else y_out[(size_t)pid * 1536 + col] = ag[i][q] * topk_w[pid];
            }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// RDNA3.5 (gfx115x Strix Halo 128 GB UMA) native WMMA grouped MoE prefill: BM=32 for wl16/wl32, BM=64 for wl64/wl128,
// BN=64, BK=32 (23.8 KiB LDS < 32 KiB -> 2 WGs/CU while halving LPDDR5X weight traffic on wl64/wl128) + compact worklists + inlined GSQ-RCO fast decoder.
template <bool IS_GU, int BM = 32>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_wmma_g11_rdna35(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                                      const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                                      const int* __restrict__ cnt, const int* __restrict__ off,
                                                                      const int* __restrict__ pairs, const int* __restrict__ wl_e,
                                                                      const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
                                                                      __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    static_assert(BM == 32 || BM == 64, "k_moe_gguf_pf_wmma_g11_rdna35: BM must be 32 or 64");
    constexpr int MTW = BM / 32;
    const int wi = blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0) + (int)blockIdx.z * BM;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code = up_raw ? up_raw : gate_code;
    const int dn_code = (int)ex_raw[(size_t)e * 16 + 13];
    const int code0 = IS_GU ? gate_code : dn_code;
    const size_t rb0 = gguf_row_bytes(code0, 1536);
    const size_t rb1 = IS_GU ? gguf_row_bytes(up_code, 1536) : 0u;
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb0) : nullptr;

    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[BM][ST];
    __shared__ __align__(16) _Float16 Ws0[64][ST];
    __shared__ __align__(16) _Float16 Ws1[IS_GU ? 64 : 1][IS_GU ? ST : 1];
    __shared__ int s_row[BM];
    __shared__ IqLdsUnion s_iq;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    if (tid < BM) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    load_iq_lds_runtime(code0, s_iq);
    __syncthreads();
    const uint64_t* iq64_0 = fmt_uses_iq64_lds(code0) ? s_iq.u64 : nullptr;
    const uint32_t* iq32_0 = fmt_uses_iq32_lds(code0) ? s_iq.u32 : nullptr;
    const uint64_t* iq64_1 = (IS_GU && up_code == gate_code) ? iq64_0 : nullptr;
    const uint32_t* iq32_1 = (IS_GU && up_code == gate_code) ? iq32_0 : nullptr;

    wmma_f8 ag[MTW];
    wmma_f8 au[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        ag[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
        au[i] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    for (int k0 = 0; k0 < 1536; k0 += 32) {
        if (lr < BM) {
            if (s_row[lr] >= 0) *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
            else *reinterpret_cast<uint4*>(&Xs[lr][lk]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int sb = k0 >> 8;
            const int lane8 = ((k0 & 255) + lk) >> 3;
            const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb0;
            float wf[8];
            decode_8_f32_sw_fast(code0, wp0, sb, lane8, wf, iq64_0, iq32_0);
#pragma unroll
            for (int q = 0; q < 8; ++q) Ws0[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            if constexpr (IS_GU) {
                const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb1;
                decode_8_f32_sw_fast(up_code, wp1, sb, lane8, wf, iq64_1, iq32_1);
#pragma unroll
                for (int q = 0; q < 8; ++q) Ws1[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_h16 af[MTW];
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                af[i] = *reinterpret_cast<const wmma_h16*>(&Xs[wm * (MTW * 16) + i * 16 + l16][kk * 16]);
            }
            const wmma_h16 b0 = *reinterpret_cast<const wmma_h16*>(&Ws0[wn * 16 + l16][kk * 16]);
#pragma unroll
            for (int i = 0; i < MTW; ++i) {
                ag[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], b0, ag[i]);
            }
            if constexpr (IS_GU) {
                const wmma_h16 b1 = *reinterpret_cast<const wmma_h16*>(&Ws1[wn * 16 + l16][kk * 16]);
#pragma unroll
                for (int i = 0; i < MTW; ++i) {
                    au[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], b1, au[i]);
                }
            }
        }
        __syncthreads();
    }
    const int col = n0 + wn * 16 + l16;
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int ml = m0 + wm * (MTW * 16) + i * 16 + 2 * q + hi;
            if (ml < n) {
                const int pid = IS_GU ? (base + ml) : pairs[base + ml];
                if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[i][q], au[i][q]));
                else y_out[(size_t)pid * 1536 + col] = ag[i][q] * topk_w[pid];
            }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}
#endif  // !HY4_CUDA

// =================================================================================================
// 6. DFly2.1 Candidate Scoring for ALL GGUF lm_head / logit_correction.out_proj formats
// =================================================================================================
__global__ void __launch_bounds__(256) k_dfly_cand_score_gguf(int fmt, const uint8_t* __restrict__ W, int K,
                                                               const int32_t* __restrict__ cand,
                                                               const __half* __restrict__ h,
                                                               float* __restrict__ score, int N,
                                                               float scale, bool add_to_existing) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const size_t rb = gguf_row_bytes(fmt, K);
    const uint8_t* rp = W + (size_t)cand[k] * rb;
    float acc = 0.f;
    const int nsb = K >> 8;
    for (int s = 0; s < nsb; ++s) {
        float wf[8];
        decode_8_f32_sw_fast(fmt, rp, s, lane, wf);
        const uint4 hv = *reinterpret_cast<const uint4*>(h + s * 256 + lane * 8);
        float x0, x1, x2, x3, x4, x5, x6, x7;
        h2_unpack(hv.x, x0, x1); h2_unpack(hv.y, x2, x3);
        h2_unpack(hv.z, x4, x5); h2_unpack(hv.w, x6, x7);
        acc += wf[0] * x0 + wf[1] * x1 + wf[2] * x2 + wf[3] * x3 +
               wf[4] * x4 + wf[5] * x5 + wf[6] * x6 + wf[7] * x7;
    }
    for (int i = nsb * 256 + lane; i < K; i += 32) {
        acc += decode_elem_sw_fast(fmt, rp, i) * __half2float(h[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) {
        if (add_to_existing) score[k] += scale * acc;
        else score[k] = scale * acc;
    }
}

inline void dfly_cand_score_gguf(hipStream_t s, int fmt, const void* W, int K, const int32_t* cand,
                                  const __half* h, float* score, int N, float scale = 1.0f, bool add_to_existing = false) {
    if (!is_gguf_fmt(fmt)) { fprintf(stderr, "dfly_cand_score_gguf: unsupported fmt %d\n", fmt); exit(2); }
    hip_turbo_stats().mla_fast_inline_hits.fetch_add(1, std::memory_order_relaxed);
    dim3 g((N + 7) / 8);
    hipLaunchKernelGGL(k_dfly_cand_score_gguf, g, dim3(256), 0, s, fmt, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing);
}

// Device-slot variant for Hy4DflyDevChain (0 host syncs between slots): reads j = *d_slot_j, skips when *d_done != 0.
__global__ void __launch_bounds__(256) k_dfly_cand_score_gguf_dev(int fmt, const uint8_t* __restrict__ W, int K,
                                                                   const int32_t* __restrict__ cand_all,
                                                                   const int32_t* __restrict__ d_slot_j,
                                                                   const int32_t* __restrict__ d_done,
                                                                   const __half* __restrict__ h,
                                                                   float* __restrict__ score, int N,
                                                                   float scale, bool add_to_existing) {
    if (d_done && *d_done != 0) return;
    const int j = *d_slot_j;
    if (j < 1) return;
    const int32_t* cand = cand_all + (size_t)(j - 1) * N;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const size_t rb = gguf_row_bytes(fmt, K);
    const uint8_t* rp = W + (size_t)cand[k] * rb;
    float acc = 0.f;
    const int nsb = K >> 8;
    for (int s = 0; s < nsb; ++s) {
        float wf[8];
        decode_8_f32_sw_fast(fmt, rp, s, lane, wf);
        const uint4 hv = *reinterpret_cast<const uint4*>(h + s * 256 + lane * 8);
        float x0, x1, x2, x3, x4, x5, x6, x7;
        h2_unpack(hv.x, x0, x1); h2_unpack(hv.y, x2, x3);
        h2_unpack(hv.z, x4, x5); h2_unpack(hv.w, x6, x7);
        acc += wf[0] * x0 + wf[1] * x1 + wf[2] * x2 + wf[3] * x3 +
               wf[4] * x4 + wf[5] * x5 + wf[6] * x6 + wf[7] * x7;
    }
    for (int i = nsb * 256 + lane; i < K; i += 32) {
        acc += decode_elem_sw_fast(fmt, rp, i) * __half2float(h[i]);
    }
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0) {
        if (add_to_existing) score[k] += scale * acc;
        else score[k] = scale * acc;
    }
}

inline void dfly_cand_score_gguf_dev(hipStream_t s, int fmt, const void* W, int K, const int32_t* cand_all,
                                      const int32_t* d_slot_j, const int32_t* d_done,
                                      const __half* h, float* score, int N, float scale = 1.0f, bool add_to_existing = false) {
    if (!is_gguf_fmt(fmt)) { fprintf(stderr, "dfly_cand_score_gguf_dev: unsupported fmt %d\n", fmt); exit(2); }
    hip_turbo_stats().mla_fast_inline_hits.fetch_add(1, std::memory_order_relaxed);
    dim3 g((N + 7) / 8);
    hipLaunchKernelGGL(k_dfly_cand_score_gguf_dev, g, dim3(256), 0, s, fmt, (const uint8_t*)W, K, cand_all, d_slot_j, d_done, h, score, N, scale, add_to_existing);
}

// =================================================================================================
// 7. Multi-Format GGUF Engram Row Decode + RMSNorm Kernels (BF16/F16=192B, Q8_0=102B, IQ4_NL=54B)
// =================================================================================================
__global__ void k_engram_rows_bf16(const uint8_t* __restrict__ raw, const float* __restrict__ lnw /*[16][96]*/,
                                   const uint8_t* __restrict__ valid /*[T][16]*/, __half* __restrict__ r) {
    const int t = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* row = raw + ((size_t)t * 16 + c) * 192;
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v[j] = bf16_f32(ld16u(row + (size_t)(lane + 32 * j) * 2));
        ss += v[j] * v[j];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o);
    const float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    const float vm = valid[(size_t)t * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) r[(size_t)t * 1536 + c * 96 + lane + 32 * j] = __float2half(v[j] * inv * lnw[c * 96 + lane + 32 * j] * vm);
}

__global__ void k_engram_rows_f16(const uint8_t* __restrict__ raw, const float* __restrict__ lnw /*[16][96]*/,
                                  const uint8_t* __restrict__ valid /*[T][16]*/, __half* __restrict__ r) {
    const int t = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* row = raw + ((size_t)t * 16 + c) * 192;
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v[j] = fp16_f32(ld16u(row + (size_t)(lane + 32 * j) * 2));
        ss += v[j] * v[j];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o);
    const float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    const float vm = valid[(size_t)t * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) r[(size_t)t * 1536 + c * 96 + lane + 32 * j] = __float2half(v[j] * inv * lnw[c * 96 + lane + 32 * j] * vm);
}

__global__ void k_engram_rows_q8_0(const uint8_t* __restrict__ raw, const float* __restrict__ lnw /*[16][96]*/,
                                   const uint8_t* __restrict__ valid /*[T][16]*/, __half* __restrict__ r) {
    const int t = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* row = raw + ((size_t)t * 16 + c) * 102;
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const uint8_t* blk = row + j * 34;
        v[j] = fp16_f32(ld16u(blk)) * (float)(int8_t)blk[2 + lane];
        ss += v[j] * v[j];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o);
    const float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    const float vm = valid[(size_t)t * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) r[(size_t)t * 1536 + c * 96 + lane + 32 * j] = __float2half(v[j] * inv * lnw[c * 96 + lane + 32 * j] * vm);
}

__global__ void k_engram_rows_iq4_nl(const uint8_t* __restrict__ raw, const float* __restrict__ lnw /*[16][96]*/,
                                     const uint8_t* __restrict__ valid /*[T][16]*/, __half* __restrict__ r) {
    const int t = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* row = raw + ((size_t)t * 16 + c) * 54;
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const uint8_t* blk = row + j * 18;
        const uint8_t qb = (lane < 16) ? (blk[2 + lane] & 0xFu) : (blk[2 + lane - 16] >> 4);
        v[j] = fp16_f32(ld16u(blk)) * (float)gqtab::kvalues_iq4nl[qb];
        ss += v[j] * v[j];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o);
    const float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    const float vm = valid[(size_t)t * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) r[(size_t)t * 1536 + c * 96 + lane + 32 * j] = __float2half(v[j] * inv * lnw[c * 96 + lane + 32 * j] * vm);
}

inline void engram_rows_dispatch(hipStream_t s, int engram_fmt, const uint8_t* raw, const float* lnw,
                                  const uint8_t* valid, __half* r, int T) {
    switch (engram_fmt) {
        case 43: hipLaunchKernelGGL(k_engram_rows_fp8,    dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
        case 30: hipLaunchKernelGGL(k_engram_rows_bf16,   dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
        case 1:  hipLaunchKernelGGL(k_engram_rows_f16,    dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
        case 8:  hipLaunchKernelGGL(k_engram_rows_q8_0,   dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
        case 20: hipLaunchKernelGGL(k_engram_rows_iq4_nl, dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
        default: hipLaunchKernelGGL(k_engram_rows,        dim3(T), dim3(512), 0, s, raw, lnw, valid, r); break;
    }
}

}  // namespace gq
}  // namespace hy4
