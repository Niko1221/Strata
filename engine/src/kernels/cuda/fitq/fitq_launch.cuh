// Internal C++ host launch wrappers for the Apache-2.0 Morrowmake FITQ CUDA kernels.
// Keeps upstream fitq_*.cu files unmodified while avoiding CUDA -rdc=true.
#pragma once

#include "fitq_grouped.cuh"
#include "fitq_mix_plan.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::fitq_detail {

// fitq_tu_load.cu
void launch_repack(const uint32_t* src, int n, int k, int words, uint4* dst, cudaStream_t s);
void launch_repack_u8(const uint8_t* src, int n, int k, uint4* dst, cudaStream_t s);
void launch_qplane(int code, const uint4* w, int n, int k, uint8_t* q, cudaStream_t s);

// fitq_tu_rot.cu
void launch_rot_2048_16(int T, const uint16_t* in, int ldi, int d,
                        const uint32_t* isign, int8_t* xq, int ldq,
                        float* xamax, int* xsum, cudaStream_t s);

// fitq_tu_moe.cu
void launch_moe_u1_2phase_128(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                              float* y, int ldy, ::MoeMix gu_mx, ::MoeMix dn_mx,
                              const uint16_t* x_in, const uint32_t* gu_isign,
                              const uint32_t* dn_isign, int dn_sstride,
                              int topk, int gu_sc, int dn_sc, int dn_rot_in, cudaStream_t s);

int query_moe_u1f_max_ctas(int sms);

void launch_moe_u1f(int grid_ctas, tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                    ::MoeMix gu_mx, ::MoeMix dn_mx, const uint16_t* x_bf16, const float* x_f32,
                    const uint32_t* gu_isign, const uint32_t* dn_isign, int dn_sstride,
                    int topk, int gu_sc, int dn_sc, int dn_rot_in, int tpp,
                    float* y, int ldy, cudaStream_t s);

void launch_moe_planrot_t16_fast(int rows, tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                 ::MoeMix mx_gu, ::MoeMix mx_dn, int single_gu, int single_dn,
                                 uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                 const uint16_t* x_bf16, const float* x_f32,
                                 const uint32_t* gu_isign, cudaStream_t s);

void launch_moe_selfplan_t16_fast(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                  ::MoeMix mx_gu, ::MoeMix mx_dn,
                                  int single_gu, int single_dn,
                                  uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                  cudaStream_t s);

void launch_moe_pre4_t16_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                            const int* live, int per_u, cudaStream_t s);

void launch_moe_act_r256_fast(int routed_pairs, const __nv_bfloat16* H, int ldh,
                              const uint32_t* signs, const int* sidx, int sstride,
                              int8_t* xq, int ldx, float* amax_out, int* sum_out,
                              cudaStream_t s);

void launch_moe_act_r512_fast(int routed_pairs, const __nv_bfloat16* H, int ldh,
                              const uint32_t* signs, const int* sidx, int sstride,
                              int8_t* xq, int ldx, float* amax_out, int* sum_out,
                              cudaStream_t s);

void launch_moe_pre4_t16_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, float* y_f32, int ldy,
                             const int* members, const uint16_t* hdn_base, cudaStream_t s);


void launch_moe_selfplan_seg_fast(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                  ::MoeMix mx_gu, ::MoeMix mx_dn,
                                  int single_gu, int single_dn,
                                  uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                  int seg_tok, cudaStream_t s);

void launch_moe_pre4_t64_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                            const int* live, int per_u, cudaStream_t s);

void launch_moe_pre4_t64_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, float* y_f32, int ldy,
                             const int* members, const uint16_t* hdn_base, cudaStream_t s);

void launch_moe_pre8_t128_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, cudaStream_t s);

void launch_moe_pre8_t128_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                              const int* live, int per_u, float* y_f32, int ldy,
                              const int* members, const uint16_t* hdn_base, cudaStream_t s);

}  // namespace strata::kernels::fitq_detail

