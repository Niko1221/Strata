#pragma once
// engine/src/dsv41/sycl/ds4_sycl_w2_esimd.hpp
// Cleanroom Wave-2 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD XMX DPAS kernels (0 B spills)
// operating directly on raw GGUF weight bytes (IQ4_NL, MXFP4, Q8_0, Q4_K, Q5_K, BF16) + fast Q8_0 quantizer.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace strata::ds4::sycl_w2 {

// Single-pass ESIMD GRF128 FP32 -> Q8_0 quantizer (matches q8_quant_sycl / iq_act_quant_sycl).
bool w2_q8_quant_esimd(sycl::queue& q, int dev, const float* x, size_t ldx, int rows, int k,
                       int8_t* xq, float* xd);

// Raw-layout ESIMD XMX DPAS GEMV/Verify (R = 1, 4, 8) for:
//   type == 20 (IQ4_NL via Wave-2 bit-sliced RawPlanes), 39 (MXFP4), 8 (Q8_0), 12 (Q4_K), 13 (Q5_K).
bool w2_quant_mv_esimd(sycl::queue& q, int dev, int type,
                       const uint8_t* w, size_t ld,
                       const int8_t* xq, const float* xd,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol);

// Raw-layout MXFP4 ESIMD XMX DPAS MoE Gate+Up+SwiGLU and Down (accelerates DSpark-3 drafting!).
bool w2_mxfp4_moe_gu_esimd(sycl::queue& q, int dev,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr0, size_t tr1,
                           int groups, int ne_max, int n_embd, int n_ff, float limit,
                           const int8_t* xq, const float* xd, float* h);

bool w2_mxfp4_moe_dn_esimd(sycl::queue& q, int dev,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr2,
                           int groups, int ne_max, int n_embd, int n_ff,
                           const int8_t* hq, const float* hd, float* part);

// Fast 64-wide ESIMD GRF128 BF16 GEMV/Verify (R = 1, 4, 8; bit-exact across M=1 and verify!).
bool w2_bf16_mv_esimd(sycl::queue& q, int dev,
                      const uint16_t* w, size_t ld_elems,
                      const float* x, size_t xcs,
                      float* y, size_t ycs, const float* bias, float alpha,
                      int N, int K, int ncol);

}  // namespace strata::ds4::sycl_w2
