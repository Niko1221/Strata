// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_qsa_r9700.hpp - Radeon AI PRO R9700 (gfx1201) 128K-256K Lossless QSA Indexer & Top-K:
//   1. r9700_qsa_block_scores_n16: Single-read batched N<=16 exact QSA block scorer (reads 128K ix_pooled
//      ONCE for all N<=16 verify queries instead of twice/16x; 0-ULP bit-exact!).
//   2. r9700_qsa_block_topk_256k: Lossless TK_PER_MAX=66 (270,336 > 262,144 tokens) single-CTA radix top-k
//      with 8-bank privatized LDS histogram (100% bit-exact tie-breaking & ascending cell order!).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

bool r9700_qsa_block_scores_n16(const float* pooled, const float* dead, const float* q_idx,
                                const int32_t* steps, int nq, int64_t max_blocks,
                                float* out_scores, cudaStream_t s);

bool r9700_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                               int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s);

}  // namespace strata::q4lite::gpu
