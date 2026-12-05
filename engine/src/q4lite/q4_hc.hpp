// src/q4lite/q4_hc.hpp - see q4_hc.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// the fused read supports hc = 4, D = 2048, rank = 256, K = hc * D (Qwen4-35B-A3B) and 1..4 tokens
bool hc_fused_ok(int hc, int D, int rank, int K, int N);

// N tokens.  h [N][hc*D] -> x [N][D] (mixed input), raw [N][hc] (inject weights, when q_inj != null), through packed S8_K matrices (q int8 + ep fp32 scales).
// scratch: hn [N][hc*D], rot [N][hc*D], t [N][rank].  Same math as hc_norm + fwht128 + down GEMV + hc_down_act + fwht128 + up GEMV + hc_mix + inject GEMV.
void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s);

// one token, the same read over the FILE form of the three S8_K matrices (262-byte superblocks): cards without packed copies (STRATA_Q4_D_S8F=1); w_inj may be null (the final mixer)
void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s);

// STRATA_HALO_Q4 (Strix Halo runs without the packed copies): the read of N = 1..64 tokens over the FILE form.  Per (row, token) the arithmetic of hc_read_fused over the packed copy
// (k_s8_split2 / k_s8_split2_nt and k_hc_up_mix_m: the same lane sequence, butterfly and fixed combine orders), so the results are bit-identical to it; w_inj may be null.
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N);
void hc_read_fused_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                      float* t, float* raw, float* x, cudaStream_t s);

}  // namespace strata::q4lite::gpu
