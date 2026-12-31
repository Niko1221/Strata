#pragma once
// engine/src/glimmer/glimmer_vision_cuda.hpp - CUDA/HIP helper for the picture encoder (matrix products, attention, all layers on the card)

#include <cstdint>
#include <functional>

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
// #11447: Direct Q8_0 (qtype=8, 34B per 32 elems) GPU GEMM — skips host dequant and halves PCIe traffic.
bool linear_q8_0(const void* cache_key, const uint8_t* w_q8_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged);
bool linear_q8_0_gelu_stage(const void* cache_key, const uint8_t* w_q8_host,
                            const float* bias_host,
                            int n_in, int n_out, const float* x_host, int T);
// Gate #10 Universal ALL-GPU Dynamic Elastic Vision control & telemetry.
void set_allow_warm_keep(bool allow);
void last_elastic_stats(size_t& peak_bytes, size_t& idle_bytes, bool& warm_kept);
#endif

// Computes bidirectional multi-head self-attention for ViT layer on GPU (zero BLAS).
// Automatically chunks across heads when free VRAM is tight.
// Returns false on unsupported head_dim (>128), OOM, or GPU error so caller falls back to CPU.
bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale);

struct TowerMatrix {
    const void* key = nullptr;   // the weight's identity in the card cache
    int n_in = 0, n_out = 0;
    const float* bias = nullptr;
};

struct TowerLayer {
    const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
    TowerMatrix q, k, v, out, up, down;
};

struct TowerView {
    int grid_w = 0, grid_h = 0, n_embd = 0, n_ff = 0, n_head = 0, n_layers = 0, merge = 0;
    float eps = 1e-5f;
    const float *rope_cos = nullptr, *rope_sin = nullptr;   // [max(grid_w, grid_h), head_dim / 4]
    const float *post_w = nullptr, *post_b = nullptr;
    const TowerLayer* layers = nullptr;
    TowerMatrix mm[3];
    int device = 0;
};

// All layers and the projector without leaving the card: x_host [patches, n_embd] after the first norm -> emb_host.
// `host_rows` gives a matrix as BF16 when it is not on the card. False (no memory, error, stop): use the calls above.
bool encode_tower(const TowerView& tw, const float* x_host, float* emb_host,
                  const std::function<const uint16_t*(const TowerMatrix&)>& host_rows,
                  const std::function<bool()>& stop);

// Releases temporary streaming weight & staging buffers after an image encode completes
// (preserves persistently cached weights when running on high-VRAM GPUs).
void end_image_encode();

// Releases all cached GPU vision weights and staging buffers.
void clear_cache();

} // namespace strata::glimmer::vision_cuda
