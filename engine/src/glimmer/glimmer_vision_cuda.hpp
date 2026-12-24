#pragma once
// engine/src/glimmer/glimmer_vision_cuda.hpp - Zero-cuBLAS CUDA/HIP BF16 GEMM & ViT attention helper

#include <cstdint>

namespace strata::glimmer::vision_cuda {

// Returns true if the BF16 weight matrix associated with `cache_key` is already resident on GPU.
bool has_cached_weight(const void* cache_key);

// Computes y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T on GPU using cached or streamed BF16 weights (zero BLAS).
// `w_bf16_host` may be nullptr only if `has_cached_weight(cache_key)` is already true.
// `x_staged`: caller promises `x_host` is unchanged since the immediately preceding GPU linear call.
// Automatically streams weights & chunks T when free VRAM is tight (< ~1.5 GiB headroom).
// Returns false on OOM or any GPU error so the caller falls back cleanly to CPU.
bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged);

#if defined(STRATA_GLIMMER_HIP)
// Direct Q8_0 (qtype=8, 34B per 32 elems) GPU GEMM — skips host dequant and cuts PCIe traffic ~2x.
bool linear_q8_0(const void* cache_key, const uint8_t* w_q8_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged);
bool linear_q8_0_gelu_stage(const void* cache_key, const uint8_t* w_q8_host,
                            const float* bias_host,
                            int n_in, int n_out, const float* x_host, int T);
#endif

// Computes bidirectional multi-head self-attention for ViT layer on GPU (zero BLAS).
// Automatically chunks across heads when free VRAM is tight.
// Returns false on unsupported head_dim (>128), OOM, or GPU error so caller falls back to CPU.
bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale);

// Releases temporary streaming weight & staging buffers after an image encode completes
// (preserves persistently cached weights when running on high-VRAM GPUs).
void end_image_encode();

// Releases all cached GPU vision weights and staging buffers.
void clear_cache();

} // namespace strata::glimmer::vision_cuda
