// include/strata/kernels/head_wide.hpp - the output matrix (Q6_K, 2048 inputs) for up to 32 tokens in one pass, with the greedy pick in the same launch
// (src/kernels/cuda/head_wide.cu).  Opt-in: STRATA_HEAD_WIDE.  Mode 1 is bit-identical to the engine's steps of 2 to 32 tokens, mode 2 is NOT: it has the
// bits of the engine's step of one token on an RTX 5090.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// STRATA_HEAD_WIDE: 0 / unset off; 1 for steps of 9..32 tokens; 2 for steps of STRATA_HEAD_WIDE_FROM (default 9, at least 2) to 32 tokens, on cards with 84
/// units and more, with the rounding of a one-token step.
int head_wide_mode();
/// The switch is on and the kernel takes this matrix (type 14 = Q6_K, 2048 inputs, a multiple of 16 rows) and this width.
bool head_wide_wanted(int weight_type, int n_in, int n_out, int T);
/// `logits` != null: logits[t * n_out + row] for T rows of q8_1 activations.
/// `logits` == null: only out_tokens[t] = the lowest row with the largest value (NaN and -inf never picked, 0 when there is none: sample_tokens' greedy
/// pick) and, where `nonfinite` is not null, nonfinite[t * nonfinite_stride] = 1 if the row holds a NaN or an infinity, the rest of the stride 0.
/// `scratch`: head_wide_scratch_bytes(T) of device memory.  False: nothing launched, the caller takes its own path.
bool head_wide(const void* weights, const void* x_q8_1, int T, int n_out, float* logits, void* scratch, int32_t* out_tokens, uint32_t* nonfinite,
               int nonfinite_stride, void* stream);
/// Mode 2 whatever the switch says (head_wide calls it for mode 2; the check program calls both).
bool head_wide_lab(const void* weights, const void* x_q8_1, int T, int n_out, float* logits, void* scratch, int32_t* out_tokens, uint32_t* nonfinite,
                   int nonfinite_stride, void* stream);
std::size_t head_wide_scratch_bytes(int T);

}  // namespace strata::kernels
