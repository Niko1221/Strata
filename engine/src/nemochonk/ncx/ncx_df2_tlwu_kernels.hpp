// ncx_df2_tlwu_kernels.hpp - top-32 candidate kernels for tlwu's 16-row DFlash2 block.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace ncx::df2::tlwu {

constexpr int kTopK = 32;
constexpr int kTopBlocks = 64;

// Scratch: rows * kTopBlocks * kTopK * 2 uint32_t words.
void launch_topk32(const float* logits, int vocab, uint32_t* scratch, float* val, int32_t* tok,
                   int rows, cudaStream_t stream);
// pair_scratch: (1 + (rows - 1) * kTopK) * kTopK floats.
void launch_select32(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                     float* pair_scratch, bool q4, cudaStream_t stream);

}  // namespace ncx::df2::tlwu
