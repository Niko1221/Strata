#pragma once
// SPDX-License-Identifier: MIT
// engine/src/dsv41/sycl/ds4_sycl_w4_esimd.hpp
// Cleanroom Wave-4 Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 / bmg-g21 B580, GRF128, 0 B spills)
// ESIMD XMX DPAS adapters for DeepSeek-V4.1-Flash (`strata-dsv41`):
//   1. `xe2_prompt_moe_gemm`  : 1-launch persistent chunked prompt MoE (Q1_0, Q4_K, IQ4_NL, IQ2_*, IQ3_*)
//                               with WG-leader spin-waits (gave_up=0) and DSV41 clamped SwiGLU.
//   2. `xe2_verify_gemm_q5_k` : Packed-tile Q5_K verify/decode XMX DPAS GEMM (0 B extra VRAM via
//                               in-place 16-row panel repack on static VRAM weights).
//   3. `xe2_fused_head_sample`: 1-launch fused Q5_K LM-head + greedy argmax (`output.weight` 129280x5120).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include <sycl/sycl.hpp>
#include "compat/cuda_runtime.h"

#include <cstddef>
#include <cstdint>

namespace strata::ds4::sycl_w4 {

// 1. One-launch chunked prompt MoE (`xe2_prompt_moe_gemm`) invoked from ds4_model.cu::run_set() under STRATA_DS4_SYCL.
//    Replaces per-expert set_gate_up + set_down + fat_* + moe_combine with 1 persistent XMX DPAS kernel launch.
bool w4_prompt_moe_set_esimd(cudaStream_t s,
                             const uint8_t* wbase, size_t stride, const size_t tr[3],
                             int tg, int td,
                             const int* d_bounds, int row0, int nrows, int n_exp,
                             int T, int top_k, int D, int H, float limit,
                             const float* x, const int* pos, const float* rw, float* acc);

// 2. Packed-tile Q5_K verify/decode GEMM & fused LM-head + greedy argmax (0 B extra VRAM).
bool w4_q5k_mv_esimd(sycl::queue& q, int dev,
                     const uint8_t* w, size_t ld,
                     const float* xf, size_t xf_cs,
                     float* y, size_t ycs, const float* bias, float alpha,
                     int N, int K, int ncol);

// Consume already-computed greedy argmax from fused `head<Q5_K>` inside `sample_tokens()`.
bool w4_try_consume_head_argmax(sycl::queue& q, int dev,
                                const float* logits, int T, int V, int32_t* out_tok);

// Invalidate cached fused-head argmax when logits are mutated in-place (e.g., DSpark markov_add).
void w4_invalidate_head_argmax(int dev, const float* logits) noexcept;

// In-place packed Q5_K dequantization fallback for chunked prefill `dequant_rows()` / `f16_rows()`.
bool w4_is_packed_q5k(const void* ptr) noexcept;
bool w4_dequant_packed_q5k_rows(sycl::queue& q, int dev,
                                const void* raw, size_t ld, int k, int n,
                                uint16_t* dst, int ldd, bool bf16);

// Pre-repack a dense Q5_K VRAM tensor in-place during model load (reuses 16 MiB scratch, 0 B persistent extra VRAM).
void w4_prepack_q5k_device(cudaStream_t s, const uint8_t* w, int N, int K);
void w4_release_pack_scratch(int dev) noexcept;

// Notify Wave-4 cache whenever a device allocation is freed in ds4_sycl_rt::free_device().
void w4_on_device_free(const void* ptr) noexcept;

}  // namespace strata::ds4::sycl_w4
