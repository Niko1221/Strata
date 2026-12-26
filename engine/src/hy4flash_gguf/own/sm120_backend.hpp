#pragma once
// Cleanroom Blackwell (sm_120a) Wave-2 dispatch seam for hy4flash_gguf.
// Built into a dedicated 120a-only static library when Blackwell architectures are enabled;
// compiles to zero-overhead inline stubs on pre-Blackwell / HIP builds.

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

#if defined(STRATA_HY4_FLASH_HAVE_SM120) && STRATA_HY4_FLASH_HAVE_SM120

/// True when running on a Blackwell GPU (cc >= 120) and STRATA_HY4_FLASH_SM120 != 0.
bool sm120_enabled() noexcept;
/// Sub-gates (all default ON when sm120_enabled(), set =0 for A/B benchmarking).
bool sm120_dense_enabled() noexcept;
bool sm120_moe_enabled() noexcept;
bool sm120_moe_gu_enabled() noexcept;

/// Pre-initialize per-device Wave-2 state, codebooks, and scratch buffers (call before graph capture).
void sm120_prepare_device();

/// Dense BF16 GEMV (e.g. LM head [120832, 3072], BF16 trunk) via dense_sm120 (ActF32).
bool sm120_bf16_gemv(const float* x, const std::uint16_t* w, float* y,
                     int n_in, int n_out, int ncols, void* stream);

/// Dense Q8_0 / Q6_K / IQ4_XS GEMV from own::act_format decode images via dense_sm120 (ActQ81).
bool sm120_dense_q8_act(int type, const void* w, const void* x_own_q8, float* y,
                        int n_in, int n_out, int ncols, void* stream);

/// Dense Q8_0 GEMV from FP32 activations via dense_sm120 (ActF32).
bool sm120_dense_q8_f32(const void* w, const float* x, float* y,
                        int n_in, int n_out, int ncols, void* stream);

/// Dense F32 GEMV (e.g. MoE router [512, 3072]) via dense_sm120 (ActF32).
bool sm120_dense_f32(const float* w, const float* x, float* y,
                     int n_in, int n_out, int ncols, void* stream);

/// Routed MoE grouped GEMV (IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS via iq_sm120; Q4_K/Q4_0 via q4_sm120;
/// Q6_K/Q8_0 via dense_sm120) from own::act_format decode images (supports w_index[g] < 0 skips).
bool sm120_moe_grouped(int type, const void* weights, std::size_t w_stride,
                       const void* x_own_q8, std::size_t x_stride, float* y,
                       int n_in, int n_out, int n_group, const std::int32_t* w_index,
                       void* stream);

#else

inline bool sm120_enabled() noexcept { return false; }
inline bool sm120_dense_enabled() noexcept { return false; }
inline bool sm120_moe_enabled() noexcept { return false; }
inline bool sm120_moe_gu_enabled() noexcept { return false; }
inline void sm120_prepare_device() {}
inline bool sm120_bf16_gemv(const float*, const std::uint16_t*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_q8_act(int, const void*, const void*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_q8_f32(const void*, const float*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_f32(const float*, const float*, float*, int, int, int, void*) { return false; }
inline bool sm120_moe_grouped(int, const void*, std::size_t, const void*, std::size_t, float*,
                              int, int, int, const std::int32_t*, void*) { return false; }

#endif

}  // namespace strata::hy4_flash::own
