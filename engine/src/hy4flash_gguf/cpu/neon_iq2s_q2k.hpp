// engine/src/hy4flash_gguf/cpu/neon_iq2s_q2k.hpp
// Clean-room ARM64 NEON (+ SDOT) SIMD row kernels for the 6 quant formats missing NEON
// coverage in own_rows_neon.cpp: IQ2_S, Q2_K, IQ3_S, Q5_K, IQ4_XS, and IQ4_NL
// (targeting DGX Spark GB10 aarch64 and Apple Silicon ARM64).
//
// Reproduces the exact 32-lane xor-butterfly reduction contract of own_rows.hpp bit-for-bit (0-ULP).
#pragma once

#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "own/act_format.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::cpu::neon_v2 {

/// Telemetry counters for zero-env ARM64 NEON dispatch proof.
struct NeonExtStats {
    std::atomic<std::uint64_t> iq2_s_calls{0};
    std::atomic<std::uint64_t> q2_k_calls{0};
    std::atomic<std::uint64_t> iq3_s_calls{0};
    std::atomic<std::uint64_t> q5_k_calls{0};
    std::atomic<std::uint64_t> iq4_xs_calls{0};
    std::atomic<std::uint64_t> iq4_nl_calls{0};
    std::atomic<std::uint64_t> fused_gu_calls{0};

    void reset() noexcept;
};

NeonExtStats& neon_ext_stats() noexcept;

/// True on ARM64 builds compiled with NEON support; false on non-ARM64 targets.
bool neon_ext_compiled() noexcept;

/// True when the ARM64 build has hardware SDOT (__ARM_FEATURE_DOTPROD) enabled.
bool neon_ext_has_dotprod() noexcept;

/// Returns the ARM64 NEON row-dot kernel for any of the 6 newly vectorized formats
/// (IQ2_S, Q2_K, IQ3_S, Q5_K, IQ4_XS, IQ4_NL), or nullptr on non-ARM64 / other types.
own_rows::DotRowsFn neon_ext_for_type(int type) noexcept;

/// Direct entry points (on non-ARM64 builds these delegate safely to scalar reference kernels).
void iq2_s_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                        const void* const* act, int nt, int r0, int r1, float* const* out);
void q2_k_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                       const void* const* act, int nt, int r0, int r1, float* const* out);
void iq3_s_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                        const void* const* act, int nt, int r0, int r1, float* const* out);
void q5_k_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                       const void* const* act, int nt, int r0, int r1, float* const* out);
void iq4_xs_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                         const void* const* act, int nt, int r0, int r1, float* const* out);
void iq4_nl_rows_neon_v2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                         const void* const* act, int nt, int r0, int r1, float* const* out);

/// L1-tiled fused Gate + Up + Clamped SwiGLU + Rule-E Q8_1 quantization on ARM64 NEON
/// (reuses NEON kernels for all 6 extended formats and existing NEON kernels for others).
void neon_fused_gu_swiglu_quant_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                     int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                     std::int64_t k, float swiglu_clamp,
                                     const void* const* act, int nt, int r0, int r1,
                                     void* const* hq_out, float* const* ff_out_opt = nullptr);

}  // namespace strata::hy4_flash::cpu::neon_v2
