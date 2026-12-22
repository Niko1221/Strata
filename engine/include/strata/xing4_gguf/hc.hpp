// Xing4.0-29B-A4B's mHC (hyper-connection) reference, host-side.
//
// The engine's ihc.cu implements hy4-flash's variant: its gates add hc_eps, its post_streams is
// `residual + y*post`, and it has no Sinkhorn.  Xing4's HuggingFace module differs in all three places
// (modeling_xing4_0.py:458-483):
//
//   pre  = sigmoid(pre_w  * pre_scale  + pre_b)          <- no epsilon
//   post = 2 * sigmoid(post_w * post_scale + post_b)     <- no epsilon
//   comb = clamp(comb_logits, -30, 30) -> subtract each row's max -> exp
//          -> 20 x (row normalise /(row_sum + eps), column normalise /(col_sum + eps))
//   out[t][k][d] = post[t][k] * y[t][d] + sum_j comb[t][k][j] * residual[t][j][d]
//
// These functions are the host reference the CUDA port is checked against (and, later, the CPU fallback).
// Layouts follow ihc.cu so a kernel can be a direct translation: token-major, then stream, then hidden.
#pragma once

namespace strata::xing4_0 {

/// The two gate families from one `mixes` row. `mixes[t]` holds `n_out = 2*hc + hc*hc` values: pre logits,
/// post logits, comb logits. `scale` is `{pre, post, comb}`, `base` is `2*hc + hc*hc` values. No epsilon is
/// added to either gate - that is the Xing4 difference from hy4-flash, and it is not cosmetic near 0.
void hc_gates(const float* mixes, int n_out, const float* scale, const float* base, int hc, int n_tok,
              float* pre, float* post);

/// The whole pre-half (modeling_xing4_0.py:466-483): flat unweighted RMS over hc*hidden with `rms_eps`, one
/// linear `hc_fn` ([(2+hc)*hc][hc*hidden]) to the mixes, the gates, Sinkhorn, and
/// `collapsed = sum_k pre_k * stream_k`.  `pre`/`post` are [n_tok][hc], `comb` [n_tok][hc][hc], `collapsed`
/// [n_tok][hidden].  `scratch` holds hc*hidden (flat) + (2*hc+hc*hc) (mixes) floats.
void hc_pre_streams(const float* streams, const float* hc_fn, const float* hc_base, const float* hc_scale, int hc,
                    int hidden, int n_tok, float rms_eps, int sinkhorn_iters, float sink_eps, float clamp_min,
                    float clamp_max, float* pre, float* post, float* comb, float* collapsed, float* scratch);

/// Sinkhorn-normalise one token's `hc*hc` comb logits into `comb` (row-major, `comb[k*hc + j]` is the weight
/// stream k gives to stream j). The order is HuggingFace's: clamp, row-max shift, exp, then `iters` rounds of
/// row-then-column normalisation, each denominator taking `eps`. The last round leaves COLUMN sums near 1.
void sinkhorn_comb(const float* logits, int hc, int iters, float eps, float clamp_min, float clamp_max,
                   float* comb);

/// The residual update, token-major: out[t][k][d] = post[t][k]*y[t][d] + sum_j comb[t][k][j]*residual[t][j][d].
void hc_post_streams(const float* post, const float* comb, const float* y, const float* residual, int hc,
                     int hidden, int n_tok, float* out);

}  // namespace strata::xing4_0
