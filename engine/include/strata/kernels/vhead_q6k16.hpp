// include/strata/kernels/vhead_q6k16.hpp - the verify head's Q6_K matvec for 9..16 columns in one pass (dec2).
//
// Today a window wider than 8 columns runs the head as groups of at most 8 columns (native_mmvq_il), each group reading
// the whole matrix.  This reads it once: the same kernel structure as native_mmvq_il_kernel<IlQ6K, NC, R> (a warp a
// row, lane l's block chunks and its four partial sums, the same per-column dot, the same warp sum), so each column is
// bitwise the column of the 8-column call (vhead_q6k16_parity checks it).  CUDA, sm_86, the q4_lite build with a window
// wider than 8; STRATA_HEAD_IL16=0 keeps the groups of 8.
#pragma once

#include <cstddef>

namespace strata::kernels {

/// True where the one-pass head applies (the build, the card, STRATA_HEAD_IL16 not 0).
bool vhead_q6k16_supported();
/// Bytes of the 16-column interleaved activation copy for n_in inputs.
std::size_t vhead_q6k16_il_bytes(int n_in);
/// y[c * n_out + r] = row r of the Q6_K matrix `w` (n_out x n_in) dot column c of the q8_1 activations `x_q8_1`
/// (ncols contiguous columns of n_in / 32 blocks), c < ncols, 9 <= ncols <= 16; `x_il` is vhead_q6k16_il_bytes of
/// scratch.  Returns false (nothing launched) where it does not apply.
bool vhead_q6k16(const void* w, const void* x_q8_1, void* x_il, float* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::kernels
