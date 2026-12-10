// src/q4lite/q4_batch_bw.hpp - Blackwell sm_120 Single-Stream Graph-Capturable Batched Serving (Defect B8 Fix).
//
// Eliminates the 14,340 ungraphed per-slot kernel launches + 8-thread fork/join in Q4Engine::forward_batch:
//   1. bw_gdn_batch_step: 2 launches for ALL B slots (1..64) reading static device pointer tables
//      d_S_tab[slot] / d_hist_tab[slot] (replacing 3*B launches + 8-thread fork/join per GDN layer!).
//   2. bw_ple_conv_batch: 1 launch for ALL B slots reading d_ple_hist_tab[slot] (replacing B launches!).
//   3. bw_attn_batch_step: single-stream batched QSA decode across ALL B slots (FP16 / INT8 / FP8 / SealKV),
//      using device pointer tables & d_slot_idx / d_slot_pos — 100% CUDA-Graph capturable for C1..C64!
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "q4_attn.hpp"
#include "q4_gdn.hpp"

namespace strata::q4lite::gpu {

// Device-side batched GDN step for B slots (1 <= B <= 64) on a single stream (100% graph-capturable!).
//   - d_S_tab[slot]:    float* GDN state [HV][128][128] for each slot 0..S_max-1
//   - d_hist_tab[slot]: float* conv history [C][3] for each slot 0..S_max-1
//   - d_slot_idx[0..B-1]: slot id of each row in the batch (uploaded async before graph launch)
void bw_gdn_batch_step(const GdnShape& gs, const GdnWeights& w,
                       float* const* d_S_tab, float* const* d_hist_tab,
                       const int32_t* d_slot_idx, int B,
                       const float* qkv, const float* z, const float* a, const float* b,
                       float* h_scratch, float* gate_scratch, float* beta_scratch,
                       float* y_out, cudaStream_t stream);

// Device-side batched PLE conv_add for B slots (1 <= B <= 64) on a single stream (100% graph-capturable!).
void bw_ple_conv_batch(float* h, const float* gv, const float* gvn, const float* conv,
                       float* const* d_hist_tab, const int32_t* d_slot_idx,
                       int B, int HD, int conv_k, int ngram, cudaStream_t stream);

// Device-side batched QSA attention decode for B slots (1 <= B <= 64) on a single stream (100% graph-capturable!).
// Supports kKvFp16, kKvInt8, kKvFp8, kKvSeal4, kKvSeal2. Returns false for kKvK8V4 / kKvQ4 (falls back to per-slot).
bool bw_attn_batch_step(const AttnShape& as, const AttnWeights& w,
                        const AttnState* d_st_tab, int kv_fmt, int max_ctx,
                        AttnScratch& sc, const int32_t* d_slot_idx, const int32_t* d_slot_pos, int B,
                        const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk,
                        float* out, cudaStream_t stream);

}  // namespace strata::q4lite::gpu
