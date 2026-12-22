#pragma once
// engine/src/glimmer/glimmer_vision_cuda.hpp - Zero-cuBLAS CUDA BF16 GEMM & ViT attention helper

#include <cstdint>

namespace strata::glimmer::vision_cuda {

// Returns true if the BF16 weight matrix associated with `cache_key` is already resident on GPU.
bool has_cached_weight(const void* cache_key);

// Computes y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T on GPU using cached BF16 weights (zero cuBLAS).
// `w_bf16_host` may be nullptr only if `has_cached_weight(cache_key)` is already true.
// `x_staged`: caller promises `x_host` is unchanged since the immediately preceding GPU linear call.
// Returns false on OOM or any CUDA error so the caller falls back cleanly to CPU.
bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged);

// Computes bidirectional multi-head self-attention for ViT layer on GPU (zero cuBLAS).
// Returns false on unsupported head_dim (>128), OOM, or CUDA error so caller falls back to CPU.
bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale);

// Releases all cached GPU vision weights and staging buffers.
void clear_cache();

} // namespace strata::glimmer::vision_cuda
