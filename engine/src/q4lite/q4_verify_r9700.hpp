// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_verify_r9700.hpp - Radeon AI PRO R9700 (gfx1201, RDNA4 Wave32 INT8 WMMA 16x16x16)
// N=2..16 Verify Kernels for dense trunk projections (packed S8_K & wire S8/S6/S5/S4/S3_K)
// and physical on-device expert-deduplicated routed MoE (S1.5..S8_K).
//
// 100% HIP-Graph capturable (pre-allocated workspace, static LDS, constant grids, 0 host syncs).
// Stream isolation: dense uses ws.x* + ws.part; MoE uses ws.mx* exclusively so shared expert (s2)
// and routed MoE (s) can overlap safely inside a graph.
#pragma once

#include "ling32_model.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

using ling32::ExpertDesc;

bool r9700_verify_init(int device);
void r9700_verify_release();

bool r9700_verify_dense_prequant(const float* x, int N, int K, int device, cudaStream_t s);

bool r9700_verify_dense_use_x(const uint8_t* W, int code, int rows, int K,
                              const int8_t* qp, const float* ep,
                              int N, float* out, int out_stride,
                              int device, cudaStream_t s);

bool r9700_verify_dense(const uint8_t* W, int code, int rows, int K,
                        const int8_t* qp, const float* ep,
                        const float* x, int N, float* out, int out_stride,
                        int device, cudaStream_t s);

bool r9700_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                      const uint8_t* const* slab_ptrs, const int* d_idx,
                      int N, int top_k, int n_exp, int D, int I_moe,
                      unsigned gu_code_mask, const float* d_xr,
                      float* d_gu, float* d_act, float* d_ye,
                      int device, cudaStream_t s,
                      unsigned dn_code_mask = 0u);

}  // namespace strata::q4lite::gpu
