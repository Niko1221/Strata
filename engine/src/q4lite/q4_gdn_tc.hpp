// src/q4lite/q4_gdn_tc.hpp - the tensor-core scan of the GDN prompt recurrence for the Qwen4 pairing (q4_gdn_tc.cuh: a pairing-adapted copy of src/prefill/gdn_tc.cuh), sm_80+.
//
// gdn_tc_scan(state, h, gate, beta, oc, T, stream) = strata::prefill::gdn_chunk_recurrence's contract (state [S rows][hv][S cols] updated in place; h [T][conv_dim] post-conv with q / k L2-normalised;
// gate [T][hv] pre-exp; beta [T][hv] sigmoided; oc [T][hv][S] = the un-normed o / sqrt(S)) on the tensor cores: f16x3 products, fp32 accumulation, within ~1e-4 of the FP32 chunk scan.
// Returns false, having launched nothing, when the card cannot run it (below sm_80, too little shared memory per block, no scratch memory) or T < 128: the caller keeps the FP32 chunk scan.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite {

bool gdn_tc_scan(float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T, cudaStream_t stream,
                 const float* z = nullptr, const float* gamma = nullptr, float eps = 0.0f, float* y = nullptr, bool* norm_done = nullptr);

// HIP (gfx11 / gfx12, q4_gdn_wmma.cu): the chunked scan on the WMMA matrix cores with the output norm and the z gate fused: y [T][value_dim] FP32 = rmsnorm(o) * gamma * sigmoid(z), FP16-rounded.  scratch: at least T * value_dim * 4
// bytes (the caller's oc buffer).  Returns false, having launched nothing, on any other device (CUDA builds: always) or for T < 64: the caller keeps the FP32 chunk scan + out_norm_kernel.
bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* scratch, int64_t T, float* y, cudaStream_t stream);
bool gdn_wmma_scan_y16_r9700(float* state, const float* hist, const float* qkv, const float* conv_w, const float* h_f32, const float* gate, const float* beta, const float* z, const float* gamma,
                             float eps, void* h_scratch, void* oc_scratch, int64_t T, bool use_h16, const uint16_t*& y16_out, cudaStream_t stream);

}  // namespace strata::q4lite
