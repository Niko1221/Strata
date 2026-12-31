// include/strata/kernels/hc_read.hpp - the hyper-connection read of Qwen4-35B-A3B's shape in one or two launches, up to 32 tokens in one pass over the
// weights.  Bit for bit the results of fused_gr_read_multi (R_out, rs, inject_out, mixed, q8_mixed), which calls these first.
#pragma once

#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels {

/// Q8_0 weights.  STRATA_HC_FAST=3 .. 5 for 1..8 tokens, STRATA_HC_WIDE=1 .. 4 for 9..32 (both off when unset; hc_read.cu says what the numbers mean).
/// True: launched, and *q8 says whether the q8_1 images were written.  False: nothing was launched, the caller takes its own kernels.
bool hc_read_q8(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, bool* q8);

/// Tests: the modes for every later call, whatever the environment says (-1 = the environment's choice).  rows: 16 or 32 matrix rows a `down` block,
/// split: groups of tokens side by side in a wide read (1, 2, 4).
void hc_read_force(int fast, int wide, int rows, int split);
/// Tests: the form the last call launched: 0 none (declined), 3..5 = STRATA_HC_FAST's forms, 11 .. 14 = STRATA_HC_WIDE's.
int hc_read_last();

}  // namespace strata::kernels
