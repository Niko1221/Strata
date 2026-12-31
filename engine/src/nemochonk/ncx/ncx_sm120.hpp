// ncx_sm120.hpp - Cleanroom Blackwell (sm_120a) Wave-2 adapter for NemoChonk:
//   - Task 22: tier v2 tuning tables (`table_adapters_v2.hpp`) across BW_BIG / BW_MID / BW_SMALL
//   - Task 13 / 19: Wave-2 IQ routed experts + column-ordered lossless W2 zero-skip (`nemochonk_sm120.cuh`, `zeroskip_sm120.cuh`)
//   - Task 13e: single-matrix IQ trunk GEMV/GEMM (`iq_single_sm120.cuh`)
//   - Task 14b: INT8 tensor-core quantized prefill GEMM (`prefill_sm120.cuh`)
//   - Task 15 (P16): OverlappedMoe async PCIe H2D overlap for Blackwell POOL+pinned-RAM (`expert_overlap_sm120.cuh`)
//   - Task 18 / 18c: planar Q8_0 + opt-in FP8 sparse-idx DSA attention + exact FP16 top-k indexer
//   - Task 20: Dual-Blackwell fused AllReduce (`allreduce_sm120.cuh`) for `ncx_peer.cu`
// Compiled strictly into its own sm_120a TU (ncx_sm120.cu) when CUDA >= 12.8 targets sm_120; stubbed elsewhere.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncx::sm120 {

// Initialize Blackwell sm_120a device handle, register NemoChonk GGUF codebooks, and allocate persistent workspace.
// Returns true iff running on sm_120 (compute capability 12.x) and sm_120a TU is linked.
bool init(int device = 0);

// True if code is supported by Wave-2 iq_sm120 (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
// Wave-0 guardrail: even-level formats (IQ2_*, IQ3_XXS) route strictly to Wave-2 iq_sm120, never Wave-1.
bool supports_iq_code(int code);

// Exact 16-byte-aligned byte size of one column-ordered W2 [768, 4096] matrix for `code` (0 if unsupported).
size_t zeroskip_w2_bytes(int code);

// Host lossless repacker: raw GGUF W2 [768, 4096] -> zero-initialized column-ordered dst (zeroskip_w2_bytes(code) bytes).
// Zero requantization: exact same codes, signs, and scales reordered by column for 88% ReLU^2 zero skipping.
bool zeroskip_repack_w2(int code, const uint8_t* raw_w2, uint8_t* dst_col_w2);

// Run full routed experts (W1 -> soft-tanh Relu2 -> W2 -> weighted combine) for T = 1..8 on Blackwell sm_120a with PDL
// and Task 22 v2 tier tuning tables.
bool launch_routed_experts(int c1, int c2,
                           const uint8_t* const* d_w1_ptrs,
                           const uint8_t* const* d_w2_ptrs,
                           bool w2_is_zeroskip,
                           const int32_t* d_ids,
                           const float* d_wts,
                           const void* d_latent_bf16,
                           int T,
                           void* d_zroute_bf16,
                           cudaStream_t st);

// ---- Task 13e: Single-matrix IQ trunk GEMV/GEMM (`iq_single_sm120.cuh`, M = 1, 4, 8) ----
bool launch_iq_single_bf16(int code, const uint8_t* raw, const void* x_bf16,
                           int M, int N, int K, bool act, float cs,
                           void* y_bf16, cudaStream_t st);

// ---- Task 14b: INT8 tensor-core quantized prefill GEMM (`prefill_sm120.cuh`, M >= 16) ----
bool supports_prefill_code(int code);
bool launch_prefill_dense_bf16(int code, const uint8_t* raw, const void* x_bf16,
                               int M, int N, int K, bool act, float cs,
                               void* y_bf16, cudaStream_t st);

// ---- Task 15 (P16): OverlappedMoe async PCIe H2D overlap (`expert_overlap_sm120.cuh`) ----
bool overlap_init(int n_moe_layers,
                  const int* layer_c1, const int* layer_c2, const uint32_t* layer_w2off,
                  const uint8_t* const* resident_ptrs, const uint8_t* const* host_ptrs,
                  const float* const* layer_bias_ptrs,
                  const uint8_t* sample_pinned, size_t sample_bytes,
                  double expected_misses, cudaStream_t st);
bool overlap_update_tables(const uint8_t* const* resident_ptrs,
                           const uint8_t* const* host_ptrs,
                           cudaStream_t st);
bool overlap_supports_layer(int moe_slot);
bool overlap_launch_layer(int moe_slot,
                          const float* d_router_f32,
                          const void* d_latent_bf16,
                          void* d_zroute_bf16,
                          cudaStream_t st);
void overlap_wake_all();
bool overlap_healthy();
void overlap_destroy();

// ---- Task 18 / 18c: Planar Q8_0 + Opt-In FP8 sparse-idx DSA attention & exact FP16 indexer ----
bool kv_store_q8_planar(const void* d_k_bf16, const void* d_v_bf16,
                        int8_t* d_k_q8, void* d_ks_f16,
                        int8_t* d_v_q8, void* d_vs_f16,
                        int pos_start, int T, cudaStream_t st);
bool kv_attention_q8_planar(const void* d_q_bf16,
                            const int8_t* d_k_q8, const int8_t* d_v_q8,
                            const void* d_ks_f16, const void* d_vs_f16,
                            int cap, const int32_t* sparse_idx, int topk,
                            int pos_start, int T, void* d_out_bf16, cudaStream_t st);
bool kv_store_fp8_planar(const void* d_k_bf16, const void* d_v_bf16,
                         uint8_t* d_k_fp8, float* d_ks_f32,
                         uint8_t* d_v_fp8, float* d_vs_f32,
                         int pos_start, int T, cudaStream_t st);
bool kv_attention_fp8_planar(const void* d_q_bf16,
                             const uint8_t* d_k_fp8, const uint8_t* d_v_fp8,
                             const float* d_ks_f32, const float* d_vs_f32,
                             int cap, const int32_t* sparse_idx, int topk,
                             int pos_start, int T, void* d_out_bf16, cudaStream_t st);
bool idx_append_fp16(const void* d_k_idx_bf16, void* d_ikc_f16, int pos_start, int T, cudaStream_t st);
bool index_topk_fp16(const void* d_q_idx_bf16, const void* d_w_idx_bf16,
                     const void* d_ikc_f16, int pos_start, int T, int topk, int max_ctx,
                     int32_t* d_topk_out, cudaStream_t st);

// ---- Task 20: Dual-Blackwell fused AllReduce (`allreduce_sm120.cuh`) for `ncx_peer.cu` ----
bool peer_ar_init(int dev0, int dev1, int max_rows, bool p2p);
bool peer_ar_launch(int rank, const float* d_part_f32, float* d_sum_f32, int M, int D, cudaStream_t st, bool pdl);
bool peer_ar_ok();
void peer_ar_destroy();

// ---- Wave-3 Isolated Blackwell sm_120a Decode Suite (`sm120_v3/ncx/`, `ncx_sm120_v3.cu`) ----
// Strictly discrete sm_120a (excludes GB10 & prompt_nemochonk_sm120.cuh); ActQ16 direct-load xl + iqd + iqm.
bool v3_init(int device = 0);
bool v3_supports_iq_code(int code);
bool v3_launch_routed_experts(int c1, int c2,
                              const uint8_t* const* d_w1_ptrs,
                              const uint8_t* const* d_w2_ptrs,
                              const int32_t* d_ids,
                              const float* d_wts,
                              const void* d_latent_bf16,
                              int T,
                              float clamp_scale,
                              void* d_zroute_bf16,
                              cudaStream_t st);
bool v3_launch_iq_single_bf16(int code, const uint8_t* raw, const void* x_bf16,
                              int M, int N, int K, bool act, float cs,
                              void* y_bf16, cudaStream_t st);
bool v3_launch_iq_single_f32(int code, const uint8_t* raw, const void* x_bf16,
                             int M, int N, int K, float* y_f32, cudaStream_t st);
void v3_print_dispatch_summary();

}  // namespace ncx::sm120
