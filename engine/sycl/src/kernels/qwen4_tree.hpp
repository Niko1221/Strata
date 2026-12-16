#pragma once
#include "strata/kernels/rope_scaling.hpp"
#include <cstdint>

namespace strata::kernels {
// The upper half of the existing 64-word draft result is unused by the
// linear selector. The first 32 words still hold its tokens and scores.
namespace df2_tree {
constexpr int max_rows = 8;
constexpr int tokens = 32, parents = tokens + max_rows, depths = parents + max_rows, count = depths + max_rows;
static_assert(count < 64);
} // namespace df2_tree

void df2_device_tree(const float* hidden, const float* unary, const int32_t* tokens, const uint16_t* pred, const uint16_t* succ, int rank,
                     int drafts, const int32_t* anchor, int32_t* output, void* stream, float cut);

// Scratch for each sibling is independent. Only completed prefix blocks
// before the root are shared. The activation positions stay absolute.
void qwen4_tree_pools(float* rows, int stride, int T, int n, int tail_words, int pool_offset, const int32_t* root, float* dead,
                      const float* gamma, float eps, int max_cells, const RopeScaling& scaling, void* stream);

// Use the shared prefix up to the root block, then the completed blocks
// for the current row (two slots per row, produced by qwen4_stage::prepare).
void qwen4_tree_scores(const float* pooled, const float* dead, const float* blocks, const float* queries,
                       const int32_t* steps, int n, int64_t stride, float* scores, void* stream);
} // namespace strata::kernels
