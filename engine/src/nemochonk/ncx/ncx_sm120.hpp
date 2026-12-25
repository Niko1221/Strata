// ncx_sm120.hpp - Cleanroom Blackwell (sm_120a) Wave-2 routed expert + Task 19 zero-skip adapter for NemoChonk.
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

// True if code is supported by Task 19 column-ordered lossless W2 zero-skip (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q8_0).
bool supports_zeroskip_code(int code);

// Exact 16-byte-aligned byte size of one column-ordered W2 [768, 4096] matrix for `code` (0 if unsupported).
size_t zeroskip_w2_bytes(int code);

// Host lossless repacker: raw GGUF W2 [768, 4096] -> zero-initialized column-ordered dst (zeroskip_w2_bytes(code) bytes).
// Zero requantization: exact same codes, signs, and scales reordered by column for 88% ReLU^2 zero skipping.
bool zeroskip_repack_w2(int code, const uint8_t* raw_w2, uint8_t* dst_col_w2);

// Run full routed experts (W1 -> soft-tanh Relu2 -> W2 -> weighted combine) for T = 1..8 on Blackwell sm_120a with PDL.
// d_w1_ptrs / d_w2_ptrs: device arrays of [512] pointers for this MoE layer (16-byte aligned when w2_is_zeroskip).
// Returns true if launched, false if unsupported (caller falls back cleanly to standard ncx_iq_experts).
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

}  // namespace ncx::sm120
