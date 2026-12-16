#pragma once
#include "strata/qwen38/quant_tensor.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::qwen38 {

/// Execution path counters for PrefillGemmWorkspace diagnostics.
struct PrefillGemmStats {
    uint64_t fp16_gemm_calls = 0;
    uint64_t fp8_gemm_calls = 0;
    uint64_t fp8_fallback_shape = 0;
    uint64_t fp8_fallback_no_algo = 0;
    uint64_t matvec_fallback_calls = 0;
    uint64_t fused_wmma_calls = 0;
    uint64_t q8_batch_calls = 0;
};

/// Bounded L2-persisting workspace for polymorphic dequantization + cuBLAS Tensor Core GEMM.
class PrefillGemmWorkspace {
public:
    /// Default 20 MiB L2-persisting dequant weight tile buffer + token-scaled FP16 staging.
    static constexpr size_t kDefaultTileBufBytes = 20ull * 1024 * 1024;

    PrefillGemmWorkspace() = default;
    ~PrefillGemmWorkspace();
    PrefillGemmWorkspace(const PrefillGemmWorkspace&) = delete;
    PrefillGemmWorkspace& operator=(const PrefillGemmWorkspace&) = delete;

    /// Exact GPU byte budget required by init() for admission accounting.
    static size_t estimate_bytes(int max_tokens, int max_k, size_t tile_buf_bytes = kDefaultTileBufBytes);

    /// Query runtime cuBLAS library version (e.g. 130000+).
    static int cublas_version();

    /// Allocate weight tile buffer(s) and FP16/FP8 activation/output staging (in bytes).
    void init(int max_tokens, int max_k, size_t tile_buf_bytes = kDefaultTileBufBytes);
    void release();

    /// Clear active L2 persisting access policy window on stream and reset persisting L2 lines to normal.
    void reset_l2_window(cudaStream_t stream);

    /// Total GPU bytes allocated by this workspace.
    size_t allocated_bytes() const { return total_bytes_; }

    PrefillGemmStats stats() const;
    void reset_stats();

    /// Normalize and stage shared input activations X[n_tokens, K] once across projections.
    void prepare_activation(const float* x_fp32, int n_tokens, int K, cudaStream_t stream);

    /// Multiply prepared activations against weight[rows, K]: Y[n_tokens, rows] = X * W^T.
    void matmul_batch_prepared(const StrataQuantTensor& weight, float* y_fp32,
                               int n_tokens, cudaStream_t stream);

    /// Polymorphic batched matrix multiply: Y[n_tokens, rows] = X[n_tokens, n] * W[rows, n]^T.
    /// Automatically dispatches to cuBLAS Tensor Core GEMM for n_tokens >= 4 (and matvec for smaller).
    void matmul_batch(const StrataQuantTensor& weight, const float* x_fp32, float* y_fp32,
                      int n_tokens, cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t total_bytes_ = 0;
};

/// Experimental packed-weight WMMA. x is FP16 [tokens,K], y is FP32 [tokens,N].
void matmul_fused_wmma_fp16(const StrataQuantTensor& weight, const half* x_fp16, float* y_fp32,
                           int n_tokens, cudaStream_t stream);

/// Expose tiled FP16 dequantization for direct unit testing.
void dequant_rows_fp16(const StrataQuantTensor& weight, int row_start, int tile_rows,
                       half* dst_fp16, cudaStream_t stream);

} // namespace strata::qwen38
