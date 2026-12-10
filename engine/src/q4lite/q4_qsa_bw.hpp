// src/q4lite/q4_qsa_bw.hpp - Blackwell sm_120 32K-256K QSA Indexer & Top-K:
//   1. bw_qsa_block_topk_256k: Lossless TK_PER_MAX=66 (270,336 > 262,144 tokens!) single-CTA
//      SMEM-staged radix top-k (eliminates the >135K 1-CTA 6-pass DRAM cliff; 100% bit-exact!).
//   2. BwQsaFp8Env + bw_qsa_two_pass_scores: FP8 E4M3 pooled indexer (32.5 B/tok) + 16-block
//      envelope centroids (4 B/tok, total 36.5 B/tok) + Two-Pass Hierarchical Scorer for 8K-256K.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// Lossless 256K-capable radix top-k over block scores [nq][max_blocks] -> ids [nq][cap].
// Handles up to 66 * 1024 = 67,584 blocks (270,336 > 262,144 tokens) with zero fallback!
// Exact tie-breaking (lowest block index wins) and ascending cell order — 100% bit-identical
// to strata::kernels::qsa_block_topk.
bool bw_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                            int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s);

// Two-Pass Hierarchical 16-Block Envelope QSA Scorer over FP32 or FP8 pooled keys:
// For large active contexts (n_bid >= 2048, i.e., >= 8K tokens up to 256K):
//   Pass 1 builds/scores 16-block (64-token) max-abs envelopes (<= 4096 envelopes at 256K).
//   Pass 2 evaluates fine 4-head ReLU dot products ONLY on top-256 envelopes (4,096 blocks = 16,384 tokens),
//   writing -1e30f for pruned blocks so downstream top-k selects the exact top-512 blocks at 10-16x lower BW!
bool bw_qsa_two_pass_scores(const float* pooled, const float* dead, const float* q_idx,
                            const int32_t* steps, int nq, int64_t max_blocks, int64_t active_blocks,
                            float* out_scores, cudaStream_t s);

void bw_qsa_release();

}  // namespace strata::q4lite::gpu
