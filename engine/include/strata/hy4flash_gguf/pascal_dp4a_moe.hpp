// Cleanroom Pascal sm_61 (GTX 1080 Ti / Tesla P40 / GP102-GP106, plus non-TC GTX 16xx)
// Warp-Broadcast Dp4aTile MoE & Dense GEMM + BF16->FP32 cublasSgemm Helper for Hy4.1-Flash.
//
// Strictly separated from Pascal GP100 (sm_60, Tesla P100) which has NO hardware __dp4a:
//   - Supported quant formats: all 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + Q8_0 (+ Q4_K, Q6_K).
//   - Uses Strata's Rule-E activation format (own/act_format.hpp: 40 B / 32 vals).
//   - Stages split-16 IQ codebooks (`sGrid`) directly into shared memory (`<= 48 KiB` static_assert)
//     to eliminate global codebook / L1D thrashing.
//   - Three adaptive Dp4aTile shapes:
//       * Cfg 0 (Small-T, 32x8):  128 threads, 4-way K-parallel warp-broadcast (100% active even at T=1).
//       * Cfg 1 (Med-T,   64x32): 256 threads, 4x2 register-tiled __dp4a.
//       * Cfg 2 (Large-T, 64x64): 256 threads, 4x4 register-tiled __dp4a (16 IDP4A per 8 LDS words).
//   - Dense Q8_0 fast path stages 64x64x64 transposed tiles directly into SMEM (`9.5 KiB`) with zero
//     FP16 dequantization and zero non-TC 1:64 FP16 cuBLAS calls.
//   - BF16 dense & strided-batched (`wk_b` / `wv_b`) helpers widen BF16 -> FP32 (`u32 << 16`) and
//     dispatch native FP32 `cublasSgemm` / `cublasSgemmStridedBatched` (~10-11 TFLOPS vs 4.3 TFLOPS FP16).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::pgemm {

/// Compact tile descriptor matching prompt_gemm / pgemm_tc_legacy binary layout.
struct PascalTileDesc {
    std::int32_t z;      ///< expert index in [0, n)
    std::int32_t tok0;   ///< starting row offset within expert z's range [0, bounds[z+1] - bounds[z])
};

/// Grouped MoE / dense GEMM descriptor for Pascal sm_61 __dp4a prefill.
/// Computes for each expert z in [0, n) and each routed row r in [bounds[z], bounds[z+1]):
///     dst[out_row * ld_dst + j] = W_z[j, :] . Xq[in_row, :]
/// where:
///   - W_z is `w_ptrs[z] + w_ptr_byte_offset` if `w_ptrs != nullptr`, else `w + z * expert_bytes`.
///   - in_row is `xq_row_map[r]` if `xq_row_map != nullptr`, else `r`.
///   - out_row is `ids[r]` if `ids != nullptr`, else `r`.
struct PascalDp4aProduct {
    const void* w = nullptr;                       ///< flat weight base (used when w_ptrs == nullptr)
    const void* const* w_ptrs = nullptr;           ///< optional device array [n] of per-expert weight pointers
    std::size_t w_ptr_byte_offset = 0;             ///< optional byte offset added to each non-null w_ptrs[z]
    int type = 0;                                  ///< quant type id (IQ2_XXS=16, IQ2_S=22, Q2_K=10, Q3_K=11, Q8_0=8, Q4_K=12, Q6_K=14)
    std::int64_t w_rows = 0;                       ///< output rows N per expert
    std::int64_t w_cols = 0;                       ///< inner dimension K (multiple of block elems: 256 for K/IQ, 32 for Q8_0)
    std::size_t expert_bytes = 0;                  ///< byte stride between experts when w_ptrs == nullptr
    int n = 1;                                     ///< number of experts / groups
    const void* xq = nullptr;                      ///< Rule-E quantized activations (ActBlock = 40 B / 32 vals), 4-byte aligned
    const std::int32_t* xq_row_map = nullptr;      ///< optional device gather map [total_rows] -> activation row index in xq
    const std::int32_t* bounds = nullptr;          ///< device [n + 1] cumulative row boundaries per expert (optional when n == 1)
    const std::int32_t* ids = nullptr;             ///< optional device [total_rows] output row indices; nullptr = identity r
    const PascalTileDesc* tiles = nullptr;         ///< optional compact device tile list [n_tiles]
    std::int32_t n_tiles = 0;                      ///< number of entries in `tiles` when `tiles != nullptr`
    std::int64_t max_rows = 0;                     ///< largest expert row count (or token count when n == 1 & bounds == nullptr)
    std::int64_t opt_rows = 0;                     ///< typical rows/expert hint for tile selection (0 = max_rows)
    float* dst = nullptr;                          ///< F32 output buffer [*, ld_dst]
    std::int64_t ld_dst = 0;                       ///< output row stride in floats (>= w_rows)
};

/// True iff `device` (default: current CUDA device) is Pascal sm_61/sm_62 (GTX 10 / Tesla P40)
/// or non-Tensor-Core Turing sm_75 (GTX 16xx / T400 / T600 / T1000). Strictly false on sm_60 (Tesla P100).
bool pascal_dp4a_device_supported(int device = -1);

/// True iff `type` is supported by the Pascal sm_61 Dp4aTile MoE & dense GEMM suite.
bool pascal_dp4a_type_supported(int type);

/// True iff `p` is valid and `device` supports the Pascal sm_61 Dp4aTile path.
bool pascal_dp4a_can_run(const PascalDp4aProduct& p, int device = -1);

/// Execute `p` on `stream` using Pascal sm_61 warp-broadcast / register-tiled Dp4aTile kernels.
/// `cfg_override`: -1 = automatic tile selection, 0 = 32x8 Small-T, 1 = 64x32 Med-T, 2 = 64x64 Large-T.
bool pascal_dp4a_run(const PascalDp4aProduct& p, void* stream, int cfg_override = -1);

/// Fast dense Q8_0 __dp4a GEMM shortcut (n == 1, direct transposed SMEM staging, zero bounds/ids indirection).
/// Computes dst[t * ld_dst + j] = W_q80[j, :] . Xq[t, :] for t in [0, n_tok), j in [0, w_rows).
bool pascal_dp4a_dense_q8(const void* w_q80, const void* xq, float* dst,
                          std::int64_t w_rows, std::int64_t w_cols, std::int64_t n_tok,
                          std::int64_t ld_dst, void* stream, int cfg_override = -1);

/// Standalone Rule-E activation quantizer (F32 [rows, ld] -> ActBlock [rows, cols / 32]).
void pascal_dp4a_quantize_act(const float* x, const std::int32_t* ids, void* xq,
                              std::int64_t cols, std::int64_t ld, std::int64_t rows, void* stream);

/// Vectorized BF16 (uint16_t) -> F32 conversion (`uint32_t(h) << 16`).
void pascal_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream);

/// Architecture-safe Pascal BF16 dense GEMM: widens BF16 weights into bounded FP32 scratch
/// (`w_f32_scratch`, `scratch_floats` >= `min(n_out, 256) * n_in`) and calls native FP32 `cublasSgemm`.
/// Computes y[t * n_out + o] = sum_k w_bf16[o * n_in + k] * x_f32[t * n_in + k].
/// `cublas_handle` is a `cublasHandle_t` passed as `void*` to keep headers free of cublas_v2.h.
bool pascal_bf16_dense_sgemm(void* cublas_handle, const std::uint16_t* w_bf16, const float* x_f32,
                             float* y_f32, std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok,
                             float* w_f32_scratch, std::int64_t scratch_floats, void* stream);

/// Architecture-safe Pascal strided-batched BF16 GEMM (for per-head `wk_b` / `wv_b`):
/// Widens BF16 group weights into bounded FP32 scratch and calls `cublasSgemmStridedBatched`.
/// Group g in [0, n_groups):
///   W_g = w_bf16 + g * w_stride_elems  [n_out, n_in] row-major
///   X_g = x_f32  + g * x_stride_elems  [n_tok, n_in] row-major
///   Y_g = y_f32  + g * y_stride_elems  [n_tok, n_out] row-major
bool pascal_bf16_batched_sgemm(void* cublas_handle, const std::uint16_t* w_bf16, std::int64_t w_stride_elems,
                               const float* x_f32, std::int64_t x_stride_elems,
                               float* y_f32, std::int64_t y_stride_elems,
                               std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok, int n_groups,
                               float* w_f32_scratch, std::int64_t scratch_floats, void* stream);

/// Zero-env dispatch telemetry counters for QA sign-off.
struct PascalDp4aMoeStats {
    std::uint64_t moe_launches = 0;
    std::uint64_t dense_q8_launches = 0;
    std::uint64_t bf16_sgemm_launches = 0;
    std::uint64_t ctas_launched = 0;
};

PascalDp4aMoeStats pascal_dp4a_moe_stats();
void pascal_dp4a_moe_reset_stats();

}  // namespace strata::hy4_flash::pgemm
