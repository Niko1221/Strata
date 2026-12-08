// src/q4lite/q4_glue.hpp - the small Qwen4-specific device ops around the matrix kernels: hyper-connection (GatedResidual), router, shared-expert merge,
// embedding replication.  Plain float32 kernels, [tokens, features] row-major, one launch each; portable (no tensor cores, no PTX, no cp.async).
// Semantics = phaseA-tests/qwen4/ref/modeling_qwen4_moe.py (Qwen4MoeTextGatedResidual, Qwen4MoeTextTopKRouter, Qwen4MoeTextSparseMoeBlock).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::q4lite::gpu {

// hn[t] = groupRMS(h[t]; groups of D over hcD = hc * D values; weight 1 + w, eps) (Qwen4MoeTextRMSNorm with group_size D)
void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s);
void hc_norm_rot(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, float* rot, cudaStream_t s);
void hc_inject_norm_rot(float* h, const float* y, const float* raw_inj, const float* w, int N, int hc, int D, float eps, float* hn, float* rot, cudaStream_t s);
// t = silu(t / hc), in place; t [N, rank]
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s);
// x[t][d] = mean over the hc branches c of sigmoid(u[t][c*D + d]) * hn[t][c*D + d]   (u = input_mix_weight_up output, pre-sigmoid)
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s);
// h[t][c*D + d] += y[t][d] * 2 * sigmoid(raw[t][c] / hc)      (raw = block_inject_weight output [N, hc])
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s);
// h[t][c*D + d] = x[t][d] for every branch c (the embedding repeated hc times)
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s);
// Stage 7: Fused embed_s8k + fwht128 + hc_repeat in one launch (bit-exact, 0 intermediate x/xr traffic)
void embed_fwht_hc_s8k(const uint8_t* embed_s8k, int D, const int* d_ids, int N, int hc, float* h_out, cudaStream_t s);

// router: logits [N, E] -> softmax (fp32), top_k (ties: lower index), renormalised when norm_topk; idx [N, top_k] int, w [N, top_k] float
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s);
// y[t][d] = sum_k w[t][k] * ye[t*top_k + k][d] + sigmoid(sg[t]) * sh[t][d]     (routed experts + gated shared expert; y is written, not accumulated)
void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s);

// greedy token of every row of logits [N, V] -> out[N]: a multi-block scan with a ticket merge (Ling's single-block argmax_rows needs ~230 us over 248K logits).  Same result:
// the lowest index among the equal maxima.  slot: first scratch slot (row r uses slot + r, < 4096): calls that can be in flight together use different slots.
// STRATA_Q4_D_ARGMAX (default on, =0 off) turns it on (argmax_rows_q4 falls back to Ling's kernel otherwise).
void argmax_rows_par(const float* logits, int N, int V, int* out, int slot, cudaStream_t s);
void argmax_rows_q4(const float* logits, int N, int V, int* out, int slot, cudaStream_t s);

// one token: moe_merge and hc_inject in one launch (h[c][d] += y[d] * 2 * sigmoid(raw[c] / hc), y as moe_merge builds it); STRATA_Q4_D_MI (default on, =0 off) in the decode graph
void moe_merge_inject(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int top_k, int D, int hc, float* h, cudaStream_t s);
// multi-token N >= 1 form of moe_merge + hc_inject (used by verify windows and batched steps)
void moe_merge_inject_n(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s);
void moe_merge_inject_n_h16(const uint16_t* ye_h16, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s);

// ---- PLE (Qwen4MoeTextPLELayer).  key_n / q_n: group-normed key projection / residual stream [N, hc*D]; value [N, D]
// gv[t][c*D + d] = sigmoid(g) * value[t][d] with g = sqrt(max(|gate|, 1e-6)) * sign(gate), gate = sum_d key_n[t][c][d] * q_n[t][c][d] / sqrt(D)
void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s);
// h[t][ch] += gv[t][ch] + silu( sum_j w[ch][j] * x[t - (K-1-j)*dil][ch] ), x = gvn (the group-normed gv) with the history before the call hist [hc*D][(K-1)*dil]
// (oldest first; zeros at the start of a sequence); hist is advanced to the last (K-1)*dil inputs.  scratch: hc*D*(K-1)*dil floats.
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s);

}  // namespace strata::q4lite::gpu
