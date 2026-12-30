#pragma once
// Cleanroom isolated Blackwell Wave-3 (sm120_v3 / xl_sm120.cuh) IQ2_CH / IQ2 / IQ3 / IQ4_XS MoE backend.
// Strictly excludes ODR-incompatible two_cards/ headers (deferred to v0.2.48) and lives in isolated
// namespace `strata::cuda::sm120_v3` so Wave-2 `sm120/` and Wave-3 `sm120_v3/` never collide.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

struct Sm120V3Stats {
    std::uint64_t xl_moe_calls = 0;
    std::uint64_t xl_moe_tokens = 0;
};

#if defined(STRATA_HY4_FLASH_HAVE_SM120) && STRATA_HY4_FLASH_HAVE_SM120

/// True when `STRATA_HY4_FLASH_SM120_V3_XL=1` is explicitly enabled (opt-in OFF by default: rejected on
/// Blackwell PRO 6000 silicon due to ActQ16 logit drift mean_kld=0.0129, top1=91.07%, and DFly2.1 1-row parity divergence).
bool sm120_v3_xl_enabled() noexcept;

/// True when all three expert quant types are supported by Wave-3 `xl_sm120.cuh`
/// (IQ2_XXS=16, IQ2_XS=17, IQ2_S=22, IQ3_XXS=18, IQ3_S=21, IQ4_XS=23).
bool sm120_v3_moe_supported(int gate_type, int up_type, int down_type) noexcept;

/// Pre-allocate codebooks & graph-capturable scratch (< 10 MiB) on the active Blackwell device
/// BEFORE CUDA graph capture begins. Safe no-op on non-Blackwell GPUs.
bool sm120_v3_prepare_device();

/// Execute routed MoE Gate + Up + Clamped SwiGLU + Down + Weighted Combine for `n_tok = 1..8`
/// directly on raw GGUF expert planes (0 weight repack, 100% CUDA Graph capturable, ActQ16 main path).
bool sm120_v3_moe_run(int gate_type, int up_type, int down_type,
                      const void* gate_base, std::size_t gate_stride,
                      const void* up_base, std::size_t up_stride,
                      const void* down_base, std::size_t down_stride,
                      const float* routed_in,
                      const std::int32_t* slot_ids,
                      const float* rw,
                      float* latent_out,
                      int dim, int ff, int top_k, int n_tok,
                      float swiglu_clamp, void* stream);

Sm120V3Stats sm120_v3_stats() noexcept;
void sm120_v3_stats_reset() noexcept;

/// Unit parity self-test comparing Wave-3 `xl_sm120` (IQ2_XXS Gate/Up + IQ3_XXS Down, ActQ16)
/// against exact FP32 dequant reference AND `own::mmvq` (Rule-E Q8_1) on Blackwell.
bool sm120_v3_iq_selftest(double* out_v3_vs_f32_max, double* out_v3_vs_f32_cos,
                          double* out_mmvq_vs_f32_max, double* out_mmvq_vs_f32_cos);

#else

inline bool sm120_v3_xl_enabled() noexcept { return false; }
inline bool sm120_v3_moe_supported(int, int, int) noexcept { return false; }
inline bool sm120_v3_prepare_device() { return false; }
inline bool sm120_v3_moe_run(int, int, int, const void*, std::size_t, const void*, std::size_t,
                             const void*, std::size_t, const float*, const std::int32_t*,
                             const float*, float*, int, int, int, int, float, void*) { return false; }
inline Sm120V3Stats sm120_v3_stats() noexcept { return {}; }
inline void sm120_v3_stats_reset() noexcept {}
inline bool sm120_v3_iq_selftest(double*, double*, double*, double*) { return true; }

#endif

}  // namespace strata::hy4_flash::own
