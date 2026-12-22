// Xing4.0-29B-A4B's mHC CUDA path.
//
// Kept separate from hy4-flash's `ihc.cu` on purpose: the two models differ in three numerical places
// (no epsilon on either gate, post fixed at 2*sigmoid, and a Sinkhorn-combined residual update). Sharing a
// mode flag would put Xing4's equations in the Hy4 runtime's hot loop; separate functions leave Hy4 byte
// identical and let a mismatch show up as one failing test rather than a family drift.
#pragma once

#include "strata/xing4_gguf/mat.hpp"

#include <cstddef>

namespace strata::xing4_0 {

/// Scratch one pre-half needs: the flat normalised row in F32 plus its Q8_1 image.
std::size_t hc_scratch_bytes(int hc_width, int n_tok);

/// Flat unweighted RMS over each token's hc*hidden stream row.
void hc_flat_rms(const float* x, float* out, int hc_width, int n_tok, float eps, void* stream);

/// pre = sigmoid(logit), post = 2*sigmoid(logit). No hc_eps on either (that epsilon is Sinkhorn's only).
void hc_gates(const float* mixes, const float* scale, const float* base, int hc, int n_tok, int n_out,
              float* pre, float* post, void* stream);

/// clamp -> row-max shift -> exp -> `iters` rounds of row-normalise then column-normalise.
/// `mixes` addresses the first of this token's hc*hc comb logits; `scale[2]` and `base[2*hc]` are applied
/// before the clamp. `comb` is [n_tok][hc][hc], row k giving stream k's weight over source stream j.
void hc_comb_sinkhorn(const float* mixes, const float* scale, const float* base, int hc, int n_tok, int n_out,
                      int iters, float eps, float clamp_min, float clamp_max, float* comb, void* stream);

/// reduced[t][d] = sum_k pre[t][k] * x[t][k][d].
void hc_reduce(const float* x, const float* pre, int hidden, int hc, int n_tok, float* reduced, void* stream);

/// out[t][k][d] = post[t][k] * y[t][d] + sum_j comb[t][k][j] * residual[t][j][d].
void hc_post_streams(const float* post, const float* comb, const float* y, const float* residual, int hc,
                     int hidden, int n_tok, float* out, void* stream);

/// The whole pre half: flat RMS -> hc_fn projection -> gates -> Sinkhorn -> reduce over the original streams.
/// `fn` is [n_out][hc*hidden], `mixes` [n_tok][n_out], `scratch` at least hc_scratch_bytes(hc*hidden, n_tok).
/// `fn_type` uses ggml's stable type ids (0 F32, 1 F16, 12 Q4_K, 14 Q6_K, ...).
void hc_pre_streams(const float* x, const void* fn, int fn_type, const float* scale, const float* base, int hidden,
                    int hc, int n_tok, int n_out, float rms_eps, int sinkhorn_iters, float sink_eps,
                    float clamp_min, float clamp_max, void* scratch, float* mixes, float* pre, float* post,
                    float* comb, float* reduced, void* stream,
                    xing4_0::MatCtx* mc = nullptr);

}  // namespace strata::xing4_0
