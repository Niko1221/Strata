// src/q4lite/q4_spec.hpp - the small device kernels of the graph-based speculative cycle (verify window -> accept -> commit -> drafter), launch-only (capturable).
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

// *keep = 1 + the number of leading j < N - 1 with am[j] == ids[j + 1]   (greedy acceptance of the drafts ids[1..N-1]; the token ids[0] is always kept)
void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s);

// PLE conv of a verify window: like ple_conv_add but the history is NOT advanced (ple_hist_commit does that for the kept rows)
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s);
// hist <- the last (K-1)*dil values of [hist, gvn rows 0 .. *keep - 1]; scratch: ch * (K-1) * dil floats
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s);

// drafter: token ids of the refresh rows of a window: row i < keep - 1 -> win[i + 1] (an accepted draft), row keep - 1 -> am[keep - 1] (the new token), the rest 0
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s);
// out[HD] = row (keep ? *keep - 1 : n - 1) of R [n][HD]
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s);
// *dst = *a + *b + add
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s);
// report[0] = *keep, report[1 + i] = am[i] (i < 4), report[5 + j] = dr[j] (j < 3)
void pack_report(const int* keep, const int* am, const int* dr, int* report, cudaStream_t s);

}  // namespace strata::q4lite::gpu
