// src/mimo2/mimo2_kernels.cuh - the MiMo-V2.6-Flash device kernels of W2 (attention) and W3 (routing), the parts
// no existing engine kernel covers: partial RoPE over asymmetric heads, GQA window attention with sink logits,
// and the sigmoid noaux_tc router.  The expert GEMMs themselves go through ds4_iq.cuh (the IQ2_XXS/XS roles are
// its tg/td pair, exactly the IQ2_Mix build's).  The semantics are the CPU reference's (mimo2_graph.cpp), which
// the parity gate pins to the HF teacher; the device kernels are held to the same numbers on the GPU side (W4).
//
// Working rows are F32 (the window's working rows, ds4_kernels.cuh's convention: the values that must survive
// exactly).  The attention takes the KV rows as the caller keeps them: a full layer's growing bank or a SWA
// layer's ring of the last `window` slots (slot = position % window, the CPU reference's rule).
#pragma once

#include <cuda_runtime.h>

namespace strata::mimo2::kern {

/// Partial RoPE in place on `rows` heads' rows of head_dim `hd`: the first `rope_dims` dims of each row rotate
/// in half-pairs (i, i + rope_dims/2) by angle pos * inv_freq[i], the rest pass through.  inv_freq: rope_dims/2
/// F32 values (1/base^(2i/rope_dims), the layer's own base - the full and SWA tables differ on the source).
/// rows_here: how many rows this buffer holds per call (the q section's or the k section's rows of the chunk);
/// pos0: the first row's position (rows are consecutive positions).
void rope_partial(float* rows, int rows_here, int hd, int rope_dims, const float* inv_freq, int pos0,
                  cudaStream_t s);

/// GQA window attention with sink logits, one kernel for the chunked prompt and the decode steps.
///   q: [T][n_head][dk] after rope; kc / vc: the layer's KV rows - a full layer's [n_pos][kv][dk / dv] bank or a
///      SWA layer's ring [window][kv][dk / dv] (slot = position % window);
///   kv0: the position kc/vc row 0 holds (0 for a full bank, the ring's oldest kept position's base for a ring
///      the caller wrapped: pass the ring's own slot rule via `ring` instead - kv0 stays 0 and rows are read at
///      (position % window));
///   ring + window: the SWA rule (a query at pos sees [pos-window+1, pos]); full layers take ring = false;
///   sinks: [n_head] F32, or null (the source's full layers carry none): the sink logit joins the softmax and
///      its probability is dropped;
///   out: [T][n_head][dv].
/// scale: 1/sqrt(dk).  One block a (query, head); 128 threads.
void attention(const float* q, const float* kc, const float* vc, const float* sinks, float* out, int t, int pos0,
               int n_head, int kv_heads, int dk, int dv, bool ring, int window, float scale, cudaStream_t s);

/// The sigmoid noaux_tc router: logits [t][n_expert] (the router GEMM's F32 rows), bias [n_expert] or null;
/// out_idx [t][top_k] (the selection, biased), out_w [t][top_k] (the bare scores, normalized by their sum with
/// the +1e-20 denominator, times routed_scale).  n_group 1 (the source's): the top-k is over every expert.
void route_topk(const float* logits, const float* bias, int* out_idx, float* out_w, int t, int n_expert,
                int top_k, float routed_scale, bool norm_topk, cudaStream_t s);

}  // namespace strata::mimo2::kern
