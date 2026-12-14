#pragma once
// Reuse the shared declarations as upstream adds verify and batching APIs.
#include "../../../../include/strata/kernels/verify_kernels.hpp"

namespace strata::kernels {
// Replay the accepted prefix and write recurrent state without output rows.
void gdn_commit_state_multi(float*, const float*, int, const float*, const float*,
                            int, int, int, const int32_t*, void*);

/// Qwen4 Battlemage read-only verification. When xq_out is present, also emit the
/// standalone quantizer's Q8_1 image. Returns false if the path is unavailable.
bool gdn_try_qwen4_readonly_norm(const float* state, const float* h, int conv_channels, const float* gate,
                                 const float* beta, const float* z, const float* gamma, float eps,
                                 float* y, int h_k, int h_v, int n_tok, void* stream, void* xq_out);

}
