// src/q4lite/q4_verify_bw.hpp - Blackwell sm_120 m16n8k32 INT8 Tensor-Core N=2..16 Verify Kernels
// for both dense trunk projections (S8_K packed/wire, S6_K, S5_K, S4_K, S3_K) and expert-deduplicated
// routed MoE (coalesced 16B cp.async.cg SMEM superblock staging + S4_K 3-prmt LUT + S3/S5/S6/S8_K).
//
// 100% CUDA-Graph capturable (pre-allocated workspace, static SMEM, constant grids, 0 host syncs).
// Stream isolation: bw_verify_dense uses ws.x* + ws.part; bw_verify_moe uses ws.mx* exclusively
// so shared expert (stream s2) and routed MoE (stream s) can execute concurrently inside a graph.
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

// Pre-quantize dense activation x [N][K] into ws.x1/x2/x3/xs once so multiple projections sharing x
// (e.g. sh_gate+sh_up, hc.down+hc.inject, gdn qkv+z+ba, attn q+k+v) avoid redundant quant launches.
bool bw_verify_dense_prequant(const float* x, int N, int K, int device, cudaStream_t s);

// Dense trunk projection using already-quantized ws.x* from bw_verify_dense_prequant.
bool bw_verify_dense_use_x(const uint8_t* W, int code, int rows, int K,
                           const int8_t* qp, const float* ep,
                           int N, float* out, int out_stride,
                           int device, cudaStream_t s);

// Dense trunk projection for N in [2, 16]: out[t][r] = W_row(r) . x[t]
// Supports packed S8_K (qp, ep) and wire S8_K / S6_K / S5_K / S4_K / S3_K (rows >= 1).
// Returns true if handled, false to fall back to caller's GEMV.
bool bw_verify_dense(const uint8_t* W, int code, int rows, int K,
                     const int8_t* qp, const float* ep,
                     const float* x, int N, float* out, int out_stride,
                     int device, cudaStream_t s);

// Expert-deduplicated routed MoE for N in [2, 16] (P = N * top_k <= 128 pairs across n_exp <= 256 experts).
// Runs: route_dedup -> gu (m16n8k32) -> moe_act (SwiGLU + FWHT-128) -> dn (m16n8k32).
// gu_code_mask / dn_code_mask are per-layer bitmasks of active S_K codes (if dn_code_mask==0, uses gu_code_mask).
// Uses ws.mx* exclusively (100% isolated from concurrent bw_verify_dense on stream s2).
bool bw_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                   const uint8_t* const* slab_ptrs, const int* d_idx,
                   int N, int top_k, int n_exp, int D, int I_moe,
                   unsigned gu_code_mask, const float* d_xr,
                   float* d_gu, float* d_act, float* d_ye,
                   int device, cudaStream_t s,
                   unsigned dn_code_mask = 0u);

}  // namespace strata::q4lite::gpu
