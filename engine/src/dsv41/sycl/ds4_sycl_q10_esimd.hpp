#pragma once
// engine/src/dsv41/sycl/ds4_sycl_q10_esimd.hpp
// Cleanroom Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD XMX DPAS (s2 x s8) Q1_0 kernels for strata-dsv41.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace strata::ds4::sycl_q10 {

// Raw-layout Q1_0 GEMV (M = ncol <= 4, K % 128 == 0, N >= 1):
// y[c * ycs + row] = alpha * (W[row] . x[c]) + (bias ? bias[row] : 0)
bool q10_mv_esimd(sycl::queue& q, int dev,
                  const uint8_t* w, size_t ld,
                  const int8_t* xq, const float* xd,
                  float* y, size_t ycs, const float* bias, float alpha,
                  int N, int K, int ncol);

// Raw-layout Q1_0 fused MoE Gate + Up + Clamped SwiGLU (ne_max <= 4, n_embd % 128 == 0):
// Mirrors ds4_sycl_gguf.dp.cpp launch_quant_gu<iq::kQ1_0> exact pointer & grouping ABI.
bool q10_moe_gu_esimd(sycl::queue& q, int dev,
                      const unsigned long long* plan_ptr,
                      const unsigned long long* grp_ptr,
                      const int* grp_start, const int* grp_ent, const int* n_groups,
                      size_t tr0, size_t tr1,
                      int groups, int ne_max, int n_embd, int n_ff, float limit,
                      const int8_t* xq, const float* xd, float* h);

// Raw-layout Q1_0 MoE Down projection (ne_max <= 4, n_ff % 128 == 0):
// Mirrors ds4_sycl_gguf.dp.cpp launch_quant_dn<iq::kQ1_0> exact pointer & grouping ABI.
bool q10_moe_dn_esimd(sycl::queue& q, int dev,
                      const unsigned long long* plan_ptr,
                      const unsigned long long* grp_ptr,
                      const int* grp_start, const int* grp_ent, const int* n_groups,
                      size_t tr2,
                      int groups, int ne_max, int n_embd, int n_ff,
                      const int8_t* hq, const float* hd, float* part);

// Direct single-expert fused Gate + Up + Clamped SwiGLU for SyclBackend::moe_gate_up_q8 (T <= 4):
bool q10_single_gu_esimd(sycl::queue& q, int dev,
                         const uint8_t* w1, const uint8_t* w3, size_t ld,
                         const int8_t* xq, const float* xd, float* hid,
                         int FF, int D, int T, float limit);

}  // namespace strata::ds4::sycl_q10
