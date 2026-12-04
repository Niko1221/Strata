// src/q4lite/q4_gdn_tc.hpp - the tensor-core scan of the GDN prompt recurrence for the Qwen4 pairing (q4_gdn_tc.cuh: a pairing-adapted copy of src/prefill/gdn_tc.cuh), sm_80+.
//
// gdn_tc_scan(state, h, gate, beta, oc, T, stream) = strata::prefill::gdn_chunk_recurrence's contract (state [S rows][hv][S cols] updated in place; h [T][conv_dim] post-conv with q / k L2-normalised;
// gate [T][hv] pre-exp; beta [T][hv] sigmoided; oc [T][hv][S] = the un-normed o / sqrt(S)) on the tensor cores: f16x3 products, fp32 accumulation, within ~1e-4 of the FP32 chunk scan.
// Returns false, having launched nothing, when the card cannot run it (below sm_80, too little shared memory per block, no scratch memory) or T < 128: the caller keeps the FP32 chunk scan.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite {

bool gdn_tc_scan(float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T, cudaStream_t stream);

}  // namespace strata::q4lite
