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

// N = 1..16 tokens over the FILE form of the three S8_K matrices (262-byte superblocks), no packed qp required (Blackwell 5090/5080/5070 Ti verify windows & batched decode)
void hc_read_fused_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot, float* t,
                      float* raw, float* x, cudaStream_t s);

// Stage 7: Bit-exact prefill fusions for arbitrary N >= 1 (D == 2048, rank == 256):
//   - hc_norm_rot_prefill: fused hc_norm + fwht128 (0.0 ULP bit-identical, eliminates 128 MB hn re-read)
//   - hc_down_act_rot_prefill: fused hc_down_act + fwht128 (0.0 ULP bit-identical; optionally outputs __half)
void hc_norm_rot_prefill(const float* h, const float* norm_w, int hc, int D, float eps, int N, float* hn, float* rot, cudaStream_t s);
void hc_down_act_rot_prefill(const float* t, int N, int rank, int hc, float* trot_f32, void* trot_f16, cudaStream_t s);

// Stage 7 FAST prefill HC4 (zero u[N][8192] & zero hn[N][8192] HBM round-trips, FP16/FP32 precision -> zero KL drift):
//   1. hc_prefill_norm_rot_inj_f16: reads h once, writes rstd [N][4] + rot_f16 [N][8192] (__half) + raw [N][4] (inject in-SMEM!)
//   2. (caller runs bw_dense_gemm_cublaslt_x16 on hw.down @ rot_f16 -> t [N][256], then hc_down_act_rot_prefill -> trot_f16)
//   3. hc_prefill_up_mix_tc_f16: sm_120 m16n8k16 FP16 TC up @ trot_f16 + fused sigmoid * h * rstd * (1+norm_w) -> x [N][2048]
void hc_prefill_norm_rot_inj_f16(const float* h, const float* norm_w, const int8_t* q_inj, const float* e_inj, const uint8_t* w_inj,
                                 int hc, int D, float eps, int N, float* rstd_out, void* rot_f16_out, float* raw_out, cudaStream_t s);
void hc_prefill_up_mix_tc_f16(const void* trot_f16, const int8_t* q_up, const float* e_up, const uint8_t* w_up,
                              const float* h, const float* norm_w, const float* rstd, int hc, int D, int N, float* x_out, cudaStream_t s);

// STRATA_RDNA23: N = 1..16 tokens over the FILE form of the three S8_K matrices (4 positions/block up-mix, multi-token weight reuse, 0 extra VRAM)
void hc_read_fused_f_rdna23(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                            float* t, float* raw, float* x, cudaStream_t s);

}  // namespace strata::q4lite::gpu
