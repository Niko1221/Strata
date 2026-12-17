// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_vhead_r9700.hpp - Lossless 2-Stage Cauchy-Schwarz Bit-Plane S8_K lm_head Verifie
// for Radeon AI PRO R9700 (gfx1201, RDNA4 Wave32 INT8 WMMA 16x16x16).
//
// 100.000% bit-exact greedy argmax vs gemv_s8_split / gemv_s8f at ~2x lower DRAM bandwidth
// (242.5 MiB 4-bit upper plane vs 520 MiB full S8_K) across N=1..16 verify tokens in ONE pass.
// Reuses BwVheadBitplane & BwVheadScratch structs from q4_vhead_bw.hpp.
#pragma once

#include "q4_vhead_bw.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::q4lite::gpu {

bool r9700_vhead_build(BwVheadBitplane& bp, const uint8_t* wire_s8k, const int8_t* qp, const float* ep,
                       int V, int K, uint64_t keep_free, int device, std::string& err);
void r9700_vhead_release(BwVheadBitplane& bp);

bool r9700_vhead_scratch_alloc(BwVheadScratch& sc, int max_n, int V, std::string& err);
void r9700_vhead_scratch_free(BwVheadScratch& sc);

void r9700_vhead_argmax(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N,
                        int* d_argmax, cudaStream_t s);

void r9700_vhead_draft_topk16(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x_rot, int ndraft,
                              float* out_val, int32_t* out_tok, cudaStream_t s);

}  // namespace strata::q4lite::gpu
