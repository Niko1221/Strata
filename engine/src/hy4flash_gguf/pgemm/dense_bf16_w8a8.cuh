// Cleanroom direct native BF16 (`CUDA_R_16BF`) and Q8_0 W8A8 (`CUBLAS_COMPUTE_32I`) dense prefill GEMM for Hy4.1-Flash.
//
// Eliminates Smoking Gun #1 (14A §1.1 & 16A §1.1):
//   1. Direct in-place `cublasGemmEx(CUDA_R_16BF)` on `sm_80+`: reads BF16 dense trunk weights directly from HBM with
//      ZERO BF16->FP16 weight materialization into DRAM (`3x` HBM reduction + zero weight dequant launches!).
//   2. Direct Q8_0 -> W8A8 INT8 Tensor Core (`CUBLAS_COMPUTE_32I`) on `sm_80`, `sm_89`, `sm_90`, `sm_120` (discrete):
//      single-pass Q8_0 -> per-row INT8 conversion (zero FP16 weight scratch!), optional persistent W8A8 weight cache,
//      and pre-quantized `X_i8` reuse across sibling projections.
//   3. CRITICAL PER-ARCH SAFETY GUARDRAILS (16A):
//      - `sm_86` (RTX 3090 / 3060 / A4000 / A6000) MUST keep W8A8 STRICTLY OFF (#10804 128K needle-recall guard!).
//      - `sm_121` / integrated UMA (DGX Spark GB10) MUST keep W8A8 STRICTLY OFF (R2 KL gate + FP16 TC wins!).
//      - `< sm_80` (Turing/Volta/Pascal) MUST keep `CUDA_R_16BF` TC OFF (no hardware BF16 Tensor Cores).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::hy4_flash::pgemm {

/// Pure per-architecture safety gate for direct BF16 Tensor Core GEMM (`CUDA_R_16BF`).
/// True on `sm_80+` (`cc >= 80`, including `sm_80, sm_86, sm_89, sm_90, sm_120, sm_121`).
constexpr bool bf16_tc_allowed_for_cc(int cc) noexcept {
    return cc >= 80;
}

/// Pure per-architecture safety gate for W8A8 INT8 Tensor Core dense GEMM (`CUBLAS_COMPUTE_32I`).
/// STRICTLY OFF on `sm_86` (#10804 128K needle recall) and `sm_121` / integrated UMA (DGX Spark GB10)!
/// Allowed ONLY on verified 128K-safe architectures: `sm_80` (A100), `sm_89` (Ada), `sm_90` (Hopper),
/// and discrete `sm_120` (Blackwell PRO 6000 / RTX 50 series, `!integrated`).
constexpr bool w8a8_dense_allowed_for_cc(int cc, bool integrated) noexcept {
    if (integrated) return false;
    if (cc == 86 || cc == 121) return false;
    return cc == 80 || cc == 89 || cc == 90 || cc == 120;
}

/// Query runtime safety gates for the active (or specified) CUDA device.
bool bf16_tc_allowed_on_device(int device = -1) noexcept;
bool w8a8_dense_allowed_on_device(int device = -1) noexcept;

/// Fast vectorized FP32 -> BF16 conversion (`float4 -> uint2` round-to-nearest-even) for pre-converting activations ONCE
/// before calling `gemm_bf16_preconverted` across sibling dense projections.
bool convert_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::int64_t n_elems, void* stream);

/// Fast single-pass per-row symmetric quantization of FP32 activations `[rows, cols]` -> `(X_i8, X_scale)`.
bool quantize_f32_rows_i8(const float* src_f32, std::int8_t* dst_i8, float* dst_scale,
                          std::int64_t rows, std::int64_t cols, void* stream);

/// Fast single-pass per-row symmetric quantization of FP16 activations `[rows, cols]` -> `(X_i8, X_scale)`.
bool quantize_f16_rows_i8(const std::uint16_t* src_f16, std::int8_t* dst_i8, float* dst_scale,
                          std::int64_t rows, std::int64_t cols, void* stream);

/// Direct single-pass raw `Q8_0` weight matrix `[N, K]` (34 B per 32 elems) -> per-row symmetric `(W_i8, W_scale)`.
/// Zero FP16 intermediate buffer!
bool quantize_q8_0_weights_to_i8(const void* w_q8_0, std::int8_t* dst_i8, float* dst_scale,
                                 std::int64_t N, std::int64_t K, void* stream);

/// Dispatch telemetry counters for zero-env verification.
struct DenseBf16W8A8Stats {
    std::uint64_t bf16_direct_calls = 0;
    std::uint64_t w8a8_q8_calls = 0;
    std::uint64_t w8a8_cache_hits = 0;
    std::uint64_t w8a8_arch_blocked = 0;  // calls cleanly refused on sm_86 / sm_121 / legacy
};

class DenseBf16W8A8 {
public:
    DenseBf16W8A8();
    ~DenseBf16W8A8();
    DenseBf16W8A8(const DenseBf16W8A8&) = delete;
    DenseBf16W8A8& operator=(const DenseBf16W8A8&) = delete;

    /// Initialize with caller-owned stream, scratch buffer (used for transient X_bf16 / X_i8 / uncached W_i8),
    /// and cuBLAS workspace. Does not allocate persistent caches unless `set_w8a8_cache_budget` is configured.
    bool init_external(void* stream, void* scratch, std::size_t scratch_bytes,
                       void* cublas_workspace, std::size_t cublas_ws_bytes, std::string& err);

    /// Rebind cuBLAS handle to a new stream.
    bool set_stream(void* stream);

    /// Configure optional persistent per-row W8A8 weight cache (`budget_bytes == 0` disables caching; default `0`).
    /// Keeps at least `vram_reserve_bytes` free VRAM so expert slots are never stolen.
    void set_w8a8_cache_budget(std::size_t budget_bytes, std::size_t vram_reserve_bytes = (3ull << 30));

    /// Release all cached W8A8 weight entries.
    void clear_w8a8_cache();

    /// Direct in-place BF16 Tensor Core GEMM (`sm_80+`): `Y[T, N] = X_bf16[T, K] * W_bf16[N, K]^T + beta * Y`.
    /// ZERO weight copy, ZERO FP16 DRAM round-trip!
    bool gemm_bf16_preconverted(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16, float* y,
                                int T, std::int64_t N, std::int64_t K,
                                std::int64_t ldy = 0, float beta = 0.0f);

    /// Direct in-place BF16 GEMM taking FP32 activations `x_f32[T, K]` (converts X to BF16 inside scratch, reads W in-place).
    bool gemm_bf16_f32x(const float* x_f32, const std::uint16_t* w_bf16, float* y,
                        int T, std::int64_t N, std::int64_t K,
                        std::int64_t ldy = 0, float beta = 0.0f);

    /// Direct W8A8 INT8 Tensor Core GEMM (`CUBLAS_COMPUTE_32I`) for raw `Q8_0` weights `[N, K]` and FP32 activations `[T, K]`.
    /// Returns `false` (launching nothing) on `sm_86`, `sm_121` (GB10), `< sm_80`, or if `beta != 0` / alignment / scratch
    /// requirements are not met, allowing clean fallback to FP16 TC.
    bool gemm_q8_0_w8a8_f32x(const float* x_f32, const void* w_q8_0, float* y,
                             int T, std::int64_t N, std::int64_t K, std::int64_t ldy = 0);

    /// Direct W8A8 INT8 Tensor Core GEMM for raw `Q8_0` weights `[N, K]` and FP16 activations `[T, K]`.
    bool gemm_q8_0_w8a8_f16x(const std::uint16_t* x_f16, const void* w_q8_0, float* y,
                             int T, std::int64_t N, std::int64_t K, std::int64_t ldy = 0);

    /// Direct W8A8 INT8 Tensor Core GEMM with caller-prequantized `(X_i8, X_scale)` (for zero-overhead sibling projection reuse!).
    bool gemm_q8_0_w8a8_prequant(const std::int8_t* x_i8, const float* x_scale, const void* w_q8_0, float* y,
                                 int T, std::int64_t N, std::int64_t K, std::int64_t ldy = 0);

    DenseBf16W8A8Stats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::hy4_flash::pgemm
