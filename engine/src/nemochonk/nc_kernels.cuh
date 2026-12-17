// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): true on sm_80+ (Ampere/Ada/Hopper/Blackwell), false on sm_75 (Turing)
bool nc_device_has_bf16_tc(int dev_id);
int  nc_device_sm_version(int dev_id);

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_logit,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_logit, const float* d_ret_logit,
                   float max_forget, int T, int H, int R, cudaStream_t stream);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into 6 contiguous GDP output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

// Deinterleave fused [T, N_total] into 5 contiguous DSA output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BOTH native BF16 and native FP8-E4M3FN block-32 UE8M0
struct NcLinearWeight {
    __nv_bfloat16* bf16 = nullptr;      // [N, K] BF16 when !is_fp8
    uint8_t*       fp8  = nullptr;      // [N, K] F8_E4M3FN when is_fp8
    uint8_t*       e8m0 = nullptr;      // [N, K/32] UE8M0 block scales when is_fp8
    int            N    = 0;
    int            K    = 0;
    bool           is_fp8 = false;
};

// Dispatch BF16 or FP8-E4M3 block-32 linear (scratch needed when (is_fp8 || sm_75) && M>4)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

// Apply 64-wide FWHT and quantize FP32 vector [T, K] (K % 64 == 0) into [T, K/64] Q8_1_G64 blocks
void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

// sk_bits = 4 (S4_K, 134B/256w), 3 (S3_K, 102B/256w), or 2 (S2_K, 70B/256w)
void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PR #7310) ----
// Copies `n_floats` from peer device `src` into mapped portable host buffer `dst_mapped`,
// issues `__threadfence_system()`, and atomically publishes `val` to `d_flag_dev` on the last block.
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// Polls mapped portable host flag `*d_flag_dev >= want_val` in hardware on the primary GPU,
// then issues `__threadfence_system()` before subsequent reads of `dst_mapped`.
void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream);

}  // namespace strata::nemochonk
