// engine/src/hy4flash_gguf/cpu/fused_gu_cpu.hpp
// Clean-room fused CPU Gate+Up+Clamped-SwiGLU+Rule-E Q8_1 and 2-row SIMD row kernels
// for Hy4.1-Flash experts (AVX2 2-row activation reuse + AVX-512 VNNI 2x2 fused + x86 SIMD IQ4_NL).
//
// Zero std::isfinite() hot scans; zero heap allocations; 0-ULP bit-exact with own_rows::scalar_kernels(),
// own::own_silu, and own::quantize_act_block across all supported quant formats.
#pragma once

#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "own/act_format.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::cpu::fused_v2 {

/// Lock-free telemetry counters proving zero-env dispatch on target silicon.
struct DispatchStats {
    std::atomic<std::uint64_t> fused_gu_calls{0};
    std::atomic<std::uint64_t> fused_gu_quant_calls{0};
    std::atomic<std::uint64_t> fused_gu_vnni_hits{0};
    std::atomic<std::uint64_t> fused_gu_avx2_hits{0};
    std::atomic<std::uint64_t> fused_gu_scalar_hits{0};
    std::atomic<std::uint64_t> fused_down_calls{0};
    std::atomic<std::uint64_t> iq4_nl_simd_hits{0};
    std::atomic<std::uint64_t> simd_swiglu_blocks{0};
    std::atomic<std::uint64_t> expert_eval_calls{0};

    void reset() noexcept;
};

struct DispatchStatsSnapshot {
    std::uint64_t fused_gu_calls = 0;
    std::uint64_t fused_gu_quant_calls = 0;
    std::uint64_t fused_gu_vnni_hits = 0;
    std::uint64_t fused_gu_avx2_hits = 0;
    std::uint64_t fused_gu_scalar_hits = 0;
    std::uint64_t fused_down_calls = 0;
    std::uint64_t iq4_nl_simd_hits = 0;
    std::uint64_t simd_swiglu_blocks = 0;
    std::uint64_t expert_eval_calls = 0;
};

DispatchStats& dispatch_stats() noexcept;
DispatchStatsSnapshot dispatch_stats_snapshot() noexcept;
void reset_dispatch_stats() noexcept;

/// True when `type` has dedicated AVX2 2-row + AVX-512 VNNI fused Gate+Up and single-matrix SIMD kernels.
/// Covers all 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K,
/// IQ4_XS, Q8_0, and x86 SIMD IQ4_NL.
bool has_fused_simd(int type) noexcept;

/// Best active CPU tier selected automatically from CPUID with zero env vars (Vnni > Avx2 > Scalar).
own_rows::Tier active_tier() noexcept;

/// Direct x86 SIMD single-matrix row-dot kernels for IQ4_NL (type 20: 32 values, 18 bytes/block).
/// 0-ULP bit-exact to own_rows::scalar_kernels().for_type(kTypeIQ4_NL).
void iq4_nl_rows_avx2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out);
void iq4_nl_rows_vnni(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out);
void iq4_nl_rows_x86(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                     const void* const* act, int nt, int r0, int r1, float* const* out);

/// Single-matrix 2-row SIMD row-dot kernel (AVX2 2-row activation reuse + AVX-512 VNNI 2-row + x86 SIMD IQ4_NL).
/// 0-ULP bit-exact to own_rows::scalar_kernels().
/// `tier_override`: -1 for active_tier(), or static_cast<int>(own_rows::Tier::Scalar|Avx2|Vnni).
void dot_rows_v2(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                 const void* const* act, int nt, int r0, int r1, float* const* out,
                 int tier_override = -1);

/// Fused Gate + Up + Clamped SwiGLU -> float output `ff_out[t][r]` for r in [r0, r1), t in [0, nt).
/// Shares ActPack + activation loads across Gate & Up in L1 tiles with zero std::isfinite() hot scans
/// and vectorized 0-ULP bit-exact own_silu. Supports mixed `gate_type != up_type`.
void fused_gu_swiglu_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                          int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                          std::int64_t k, float swiglu_clamp,
                          const void* const* act, int nt, int r0, int r1,
                          float* const* ff_out, int tier_override = -1);

/// Fused Gate + Up + Clamped SwiGLU + Rule-E Q8_1 (ActBlock) quantization directly in L1 registers.
/// Writes quantized ActBlocks into `static_cast<own::ActBlock*>(hq_out[t])[r / 32]` for every 32-row
/// block in [r0, r1). Optionally also stores unquantized SwiGLU floats into `ff_out_opt[t][r]` when non-null.
/// Requires r0 and r1 to be multiples of 32 (if unaligned, only full 32-row blocks starting at r0 are quantized).
void fused_gu_swiglu_quant_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                std::int64_t k, float swiglu_clamp,
                                const void* const* act, int nt, int r0, int r1,
                                void* const* hq_out, float* const* ff_out_opt = nullptr,
                                int tier_override = -1);

/// Down-projection dispatch using dot_rows_v2 (2-row AVX2 / VNNI + x86 SIMD IQ4_NL).
void fused_down_rows(int down_type, const std::uint8_t* down_w, std::size_t down_rb,
                     std::int64_t ff, const void* const* hq, int nt, int r0, int r1,
                     float* const* out, int tier_override = -1);

/// Complete single-expert fused CPU evaluation (zero std::isfinite hot scans, L1 fused GU+SwiGLU+Q8_1 -> Down).
/// `act_in[t]` points to dim/32 Rule-E ActBlocks; `out[t]` receives `dim` floats.
void fused_expert_eval(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                       int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                       int down_type, const std::uint8_t* down_w, std::size_t down_rb,
                       std::int64_t dim, std::int64_t ff, float swiglu_clamp,
                       const void* const* act_in, int nt, float* const* out,
                       int tier_override = -1);

/// Vectorized 0-ULP bit-exact Clamped SwiGLU + Rule-E Q8_1 quantizer on a 32-element L1 tile.
void swiglu_quant_tile32(const float g[32], const float u[32], float clamp,
                         own::ActBlock* hq_out, float* h_opt = nullptr,
                         int tier_override = -1);

}  // namespace strata::hy4_flash::cpu::fused_v2
