// src/q4lite/q4_glue.hpp - the small Qwen4-specific device ops around the matrix kernels: hyper-connection (GatedResidual), router, shared-expert merge,
// embedding replication.  Plain float32 kernels, [tokens, features] row-major, one launch each; portable (no tensor cores, no PTX, no cp.async).
// Semantics = phaseA-tests/qwen4/ref/modeling_qwen4_moe.py (Qwen4MoeTextGatedResidual, Qwen4MoeTextTopKRouter, Qwen4MoeTextSparseMoeBlock).
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

// hn[t] = groupRMS(h[t]; groups of D over hcD = hc * D values; weight 1 + w, eps) (Qwen4MoeTextRMSNorm with group_size D)
void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s);
// t = silu(t / hc), in place; t [N, rank]
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s);
// x[t][d] = mean over the hc branches c of sigmoid(u[t][c*D + d]) * hn[t][c*D + d]   (u = input_mix_weight_up output, pre-sigmoid)
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s);
// h[t][c*D + d] += y[t][d] * 2 * sigmoid(raw[t][c] / hc)      (raw = block_inject_weight output [N, hc])
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s);
// h[t][c*D + d] = x[t][d] for every branch c (the embedding repeated hc times)
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s);

// router: logits [N, E] -> softmax (fp32), top_k (ties: lower index), renormalised when norm_topk; idx [N, top_k] int, w [N, top_k] float
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s);
// y[t][d] = sum_k w[t][k] * ye[t*top_k + k][d] + sigmoid(sg[t]) * sh[t][d]     (routed experts + gated shared expert; y is written, not accumulated)
void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s);

// ---- PLE (Qwen4MoeTextPLELayer).  key_n / q_n: group-normed key projection / residual stream [N, hc*D]; value [N, D]
// gv[t][c*D + d] = sigmoid(g) * value[t][d] with g = sqrt(max(|gate|, 1e-6)) * sign(gate), gate = sum_d key_n[t][c][d] * q_n[t][c][d] / sqrt(D)
void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s);
// h[t][ch] += gv[t][ch] + silu( sum_j w[ch][j] * x[t - (K-1-j)*dil][ch] ), x = gvn (the group-normed gv) with the history before the call hist [hc*D][(K-1)*dil]
// (oldest first; zeros at the start of a sequence); hist is advanced to the last (K-1)*dil inputs.  scratch: hc*D*(K-1)*dil floats.
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s);
void ple_hist_advance(const float* gvn, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s);

// ---- MTP / Loop / Vision / Argmax helpers ----
void rmsnorm_1pw(const float* x, const float* w_raw, int N, int D, float eps, float* y, cudaStream_t s);
void mtp_add_emb(float* r_m, const float* e2, int N, int hc, int D, cudaStream_t s);
void swiglu_f32(const float* g, const float* u, int total, float* out, cudaStream_t s);
void argmax_rows(const float* logits, int N, int V, int* out_ids, cudaStream_t s);

void loop_delta_rmsnorm(const float* r_exit, const float* r_entry, const float* w_raw, int N, int HD, float eps, float* dn, cudaStream_t s);
void loop_silu(float* x, int total, cudaStream_t s);
void loop_gate_add(const float* r_entry, const float* upd, const float* gate_w, int N, int HD, float* r_mixed, cudaStream_t s);
void loop_scale_add(float* y, const float* dy, const float* d_omega, float fixed_scale, int N, int D, cudaStream_t s);

void bias_gelu_erf(float* x, const float* b, int N, int D, cudaStream_t s);
void bias_add(float* x, const float* b, int N, int D, cudaStream_t s);

}  // namespace strata::q4lite::gpu
