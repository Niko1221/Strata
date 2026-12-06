// src/q4lite/q4_verify_bw.hpp - Blackwell sm_120 m16n8k32 INT8 Tensor-Core N=2..16 Verify Kernels
// for both dense trunk projections (S8_K packed/wire, S6_K, S5_K, S4_K) and expert-deduplicated
// routed MoE (S4_K 3-prmt LUT fast path + S5_K/S6_K/S8_K).
//
// 100% CUDA-Graph capturable (pre-allocated workspace, static SMEM, constant grids, 0 host syncs).
// Precision control: NS=2 exact in STRATA_BW_Q4_EXACT=1 (NS=3 override supported), NS=1 in FAST.
#pragma once

#include "ling32_model.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

using ling32::ExpertDesc;

// Pre-allocate graph-safe verify scratch on `device` (idempotent; must be called before graph capture).
bool bw_verify_init(int device);
void bw_verify_release();

// Dense trunk projection for N in [2, 16]: out[t][r] = W_row(r) . x[t]
// Supports packed S8_K (qp, ep) and wire S8_K / S6_K / S5_K / S4_K.
// Returns true if handled, false to fall back to caller's GEMV.
bool bw_verify_dense(const uint8_t* W, int code, int rows, int K,
                     const int8_t* qp, const float* ep,
                     const float* x, int N, float* out, int out_stride,
                     int device, cudaStream_t s);

// Expert-deduplicated routed MoE for N in [2, 16] (P = N * top_k <= 128 pairs across n_exp <= 256 experts).
// Runs: route_dedup -> gu (m16n8k32) -> moe_act (SwiGLU + FWHT-128) -> dn (m16n8k32).
// Returns true if handled (all codes in code_mask supported), false to fall back.
bool bw_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                   const uint8_t* const* slab_ptrs, const int* d_idx,
                   int N, int top_k, int n_exp, int D, int I_moe,
                   unsigned code_mask, const float* d_xr,
                   float* d_gu, float* d_act, float* d_ye,
                   int device, cudaStream_t s);

}  // namespace strata::q4lite::gpu
