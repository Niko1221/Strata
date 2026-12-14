// include/strata/kernels/router_top10.hpp - the MoE router, host-callable (P2.S2).
//
// logits (n_tokens, n_expert) -> the top-k experts per token with renormalised weights.  Semantics are
// `ref/moe.py::router`'s: softmax over ALL experts, stable descending argsort (ties break by index), gather,
// then renormalise with ggml's 2**-14 lower clamp.
//
// The BF16 GEMV that PRODUCES the logits is a separate kernel and is not here; this handles the routing only,
// which is why `logits` is taken as an f32 buffer the caller has already filled.
#pragma once

#include <cstdint>

namespace strata::kernels {

// `stream` may be null, in which case the call synchronises before returning.  `ids` is (n_tokens, k) int32 and
// `weights` is (n_tokens, k) f32, both device pointers.  k must be <= 64.
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream);

/// Tests: 0 is the portable kernel, 1 the fast kernel, and 2 the fast kernel
/// forced onto its serial-sum path. Returns false outside 65..512 experts or k=1..32.
bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant);

// Opt-in test-time calibration state (issue #9554).  Set once at startup; the router wrapper reads it on every
// call.  `calib` 1 = "token_alpha": the renormalised routed weights are rescaled per token by
// mass(top-k) / mass(top-k_train) ("Watch Your Norms" Eq. 4, arXiv:2612.13386), so a routed-expert count that
// differs from the trained width keeps the residual norm the MoE block adds at training time.  Default 0: the
// wrapper and the kernels stay exactly what they were.
void moe_route_calib_set(int k_train, int calib);

// True once --moe-top-k has changed the routed width from the trained one (#9554).  The fused prefill path is
// compiled for the trained width and keeps running it; this is how the prefill guard tells the decode-time
// override apart from a real geometry mismatch.
bool moe_route_calib_active();

}  // namespace strata::kernels
