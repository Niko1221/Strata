#pragma once
// engine/src/glimmer/glimmer_gb10_sm121.cuh
// Clean-room MIT NVIDIA DGX Spark GB10 (sm_121 / sm_121a, 48 SMs, 128 GiB LPDDR5X UMA)
// per-architecture policy, zero-extra-VRAM 16-row MMA-tile unlock, and native Blackwell
// block-scaled mxf4nvf4 dispatch helpers for Muse-Glimmer 1.5.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict per-architecture separation:
//   GB10 (sm_121, 48 SMs, 273 GB/s LPDDR5X UMA) != BW_BIG (sm_120 >= 160 SMs) != BW_SMALL (sm_120 < 160 SMs).
//   - Unlocks zero-overhead (+0.0 MiB) 16-row MMA-tiled weights (all 10 formats: Q4_K, Q6_K, Q3_K, Q2_K,
//     IQ4_XS, Q5_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS) + fused QKVG + fused FFN Gate+Up->SwiGLU->Q8_1 +
//     coalesced tiled MXFP8 prefill while keeping 4.5-bpw R4 shadow OFF (saves LPDDR5X bandwidth!).
//   - Unlocks native clean-room PTX mxf4nvf4 (glimmer_nvfp4_fast.cuh) for NVFP4 on sm_121a up to T=16
//     (zero cuBLASLt M=128 padding waste on 48 SMs + immune to CUDA 12.8 cuBLASLt sm_121 NVFP4 quirks).
//   - Calibrates T=1 Split-KV splits for 48 SMs (24 splits x 2 KV heads = 48 CTAs = 1 exact full wave)
//     to minimize partial-buffer traffic over 273 GB/s unified LPDDR5X.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::glimmer::gb10 {

inline bool is_gb10(int sm_major, int sm_minor) noexcept {
    return sm_major == 12 && sm_minor == 1;
}

inline bool allow_inplace_tiles(int sm_major, int sm_minor) noexcept {
    if (!is_gb10(sm_major, sm_minor)) return false;
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_GB10_INPLACE_TILES");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool allow_nvfp4_fast(int sm_major, int sm_minor) noexcept {
    if (!is_gb10(sm_major, sm_minor)) return false;
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_GB10_NVFP4_FAST");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// On 48-SM GB10 (273 GB/s UMA), native PTX mxf4nvf4 wins at T=1..7 (+1.0-1.7% pure T=1 decode),
// while cuBLASLt FP4 TMA GEMM (nvfp4_prepack) is ~1.8x faster at T=16 (DFlash-2 verify width).
// Real GB10 silicon A/B proved max_t=7 beats max_t=16 by +80% on NVFP4 DFlash decode (58.45 vs 32.39 tok/s).
// Optional GLIMMER_GB10_NVFP4_MAX_T allows A/B testing 7 vs 16 on live GB10 silicon.
inline int nvfp4_fast_max_t(int sm_major, int sm_minor) noexcept {
    if (!is_gb10(sm_major, sm_minor)) return 7;
    static const int max_t = [] {
        const char* v = std::getenv("GLIMMER_GB10_NVFP4_MAX_T");
        if (v != nullptr && v[0] != '\0') {
            const int parsed = std::atoi(v);
            if (parsed == 7 || parsed == 16 || parsed == 32) return parsed;
        }
        return 7;
    }();
    return max_t;
}

// On 48-SM GB10 with n_kv=2, 24 splits/KV-head launches 48 CTAs = 1 exact full SM wave
// without inflating partial-reduction traffic over 273 GB/s unified LPDDR5X.
inline int preferred_kv_splits_t1(int sm_major, int sm_minor, int sm_count, int n_kv, int fallback) noexcept {
    if (!is_gb10(sm_major, sm_minor) || sm_count <= 0 || n_kv <= 0) return fallback;
    static const int env_sp = [] {
        const char* v = std::getenv("GLIMMER_GB10_KV_SPLITS_T1");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (env_sp > 0) return std::clamp(env_sp, 4, 64);
    const int wave_splits = std::max(8, sm_count / n_kv);
    return std::clamp(wave_splits, 8, 64);
}

// On GB10 sm_121, cuBLASLt NVFP4 prefill corrupted outputs on CUDA 12.8 while MXFP8 was 4.6x faster
// than BF16 and bit-exact. Keep MXFP8 default for generic quantized prefill on GB10 unless explicitly
// A/B tested via GLIMMER_GB10_NVFP4_PREFILL=1.
inline bool allow_cublaslt_nvfp4_prefill(int sm_major, int sm_minor) noexcept {
    if (!is_gb10(sm_major, sm_minor)) return true;
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_GB10_NVFP4_PREFILL");
        return (v != nullptr && v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

}  // namespace strata::glimmer::gb10
