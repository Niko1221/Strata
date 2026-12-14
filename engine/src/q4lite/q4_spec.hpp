// src/q4lite/q4_spec.hpp - the small device kernels of the graph-based speculative cycle (verify window -> accept -> commit -> drafter), launch-only (capturable).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::gpu {

// *keep = 1 + the number of leading j < N - 1 with am[j] == ids[j + 1]   (greedy acceptance of the drafts ids[1..N-1]; the token ids[0] is always kept)
void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s);

// PLE conv of a verify window: like ple_conv_add but the history is NOT advanced (ple_hist_commit does that for the kept rows)
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s);
// hist <- the last (K-1)*dil values of [hist, gvn rows 0 .. *keep - 1]; scratch: ch * (K-1) * dil floats
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s);
// Tree16 PLE conv (walks d_parent[16] for ancestor taps) and Tree16 PLE history commit along d_win_slots[0..*keep-1]
void ple_conv_only_tree(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_parent, int N, int ch, int K, int dil, cudaStream_t s);
void ple_hist_commit_tree(const float* gvn, float* hist, float* scratch, const int* d_win_slots, const int* keep, int ch, int K, int dil, cudaStream_t s);
// Capture block-input tap for layer slot `tap_slot` of `n_taps` from x [N][D] into taps_out [N][n_taps * D] (float4 vectorized)
void df2_capture_tap(const float* x, float* taps_out, int N, int D, int n_taps, int tap_slot, cudaStream_t s);

// drafter: token ids of the refresh rows of a window: row i < keep - 1 -> win[i + 1] (an accepted draft), row keep - 1 -> am[keep - 1] (the new token), the rest 0
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s);
// out[HD] = row (keep ? *keep - 1 : n - 1) of R [n][HD]
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s);
// drafter tail refresh (--mtp-tail T): the last T of the *keep kept rows of an N-row window: ids_out[T] (as build_refresh_ids), R_out[T][HD] (rows clamped to N - 1),
// aux[0] = *p0 + max(0, *keep - T) (position of the first tail row), aux[1] = *keep - max(0, *keep - T) (rows to keep among the T)
void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s);
// *dst = *a + *b + add
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s);
// report[0] = *keep, report[1 + i] = am[i] (i < 16), report[17 + j] = dr[j] (j < 8), report[25 + j] = float bits of conf[j]   (40 ints; am must hold 16 readable ints, dr 8)
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s);
// *out = the largest softmax probability of the logits row lg[n] (the draft head's confidence in its argmax)
void top1_prob(const float* lg, int n, float* out, cudaStream_t s);

// ---- STRATA_HALO_Q4 Stage 2: single-launch Wave32 screen-head Top-1 + Top-2 + min_p confidence gate (0 CPU syncs, capturable)
// screen_ids: optional [n_screen] vocab id map (nullptr = identity 0..n_screen-1); masks Qwen4 raw NUL token 188 when screen_ids != nullptr.
// out_top2_id / out_top1_prob / out_continue may be nullptr if unused.
void screen_top2_minp_gate(const float* logits, const int* screen_ids, int n_screen, float min_p_thresh, int* out_top1_id, int* out_top2_id, float* out_top1_prob, int* out_continue, cudaStream_t s);

// ---- STRATA_HALO_Q4 Stage 2: 16-node Eagle-2 dynamic tree metadata & 0.0-ULP PLE/accept tree kernels
struct TreeMetaHost {
    int32_t token_id[16] = {};
    int32_t parent[16] = {};
    int32_t primary_child[16] = {};
    int32_t secondary_child[16] = {};
    uint16_t ancestor_mask[16] = {};
    int32_t conv4_taps[16][4] = {};   // < 0 indexes pre-round history ring, >= 0 indexes window slot
    int32_t ple_taps[16][3] = {};     // L1 PLE dilated conv (K=3, dil=3) ancestor tap indices
    int32_t depth[16] = {};
};

// Builds exact ancestor_mask, conv4_taps and ple_taps for an N-node (N <= 16) Eagle-2 tree (default parents = [1,2,2,2,2,2,2,2,1] when parents == nullptr).
void build_strix_16node_eagle2_tree(const int32_t* slot_tokens, const int32_t* parents, int N, TreeMetaHost& out);

// 0.0-ULP tree PLE conv (reads exact ancestor taps d_ple_taps[N * K]) without advancing hist
void ple_conv_tree_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_ple_taps, int N, int ch, int K, int dil, cudaStream_t s);
// 0.0-ULP tree PLE history commit along winning path d_path_slots[0 .. *d_keep - 1]
void ple_hist_tree_commit(const float* gvn, float* hist, float* scratch, const int* d_path_slots, const int* d_keep, int ch, int K, int dil, cudaStream_t s);
// On-device Eagle-2 tree acceptance walk from root slot 0: writes winning slot path d_path_slots[0..*d_keep-1], *d_keep (1..N), and *d_bonus_tok
void spec_accept_tree(const int* am, const int* ids, const int* d_primary, const int* d_secondary, int N, int* d_path_slots, int* d_keep, int* d_bonus_tok, cudaStream_t s);

}  // namespace strata::q4lite::gpu
