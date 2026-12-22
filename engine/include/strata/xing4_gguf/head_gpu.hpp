// Xing4.0's output head: the reference ends on a MEAN of the four mHC streams, then output_norm and the LM
// head.  There is no `output_hc_fn/base/scale` in this file, so hy4-flash's output_head() (which requires all
// three) cannot serve it.
#pragma once

#include <cstddef>

namespace strata::xing4_0 {

/// Scratch for the mean reduction and the head's Q8 activation image.
std::size_t output_head_mean_scratch_bytes(int n_embd, int n_tok);

/// `streams` is [n_tok][hc][n_embd].  The mean is written to `scratch`, normalised by `output_norm`, optionally
/// copied to `hidden_out` ([n_tok][n_embd], all rows), and the last `logits_rows` rows are projected into
/// `logits` as [vocab][logits_rows].  `logits_rows` 0 returns after the hidden state (MTP / chunk tail).
void output_head_mean(const float* streams, const float* output_norm, const void* output, int output_type,
                      int n_embd, int hc, int vocab, int n_tok, float rms_eps, float* logits, int logits_rows,
                      float* hidden_out, void* scratch, void* stream);

}  // namespace strata::xing4_0
