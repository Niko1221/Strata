// include/strata/kernels/qsa_index.hpp - the indexer's part of a sparse attention layer in one launch (src/kernels/cuda/qsa_index.cu): key and query products,
// the copy of the tail, the append of 1..32 tokens, the queries' norm + rope.  The block scores follow as before.  Opt-in: STRATA_QSA_INDEX_FUSE=1.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int kQsaIndexCounters = 33;   ///< words of QsaIndexFuse::counters

struct QsaIndexFuse {
    const float* x = nullptr;                 ///< [T][2048], the layer's mixed input
    const uint16_t* w_key = nullptr;          ///< BF16 [128][2048]
    const uint16_t* w_query = nullptr;        ///< BF16 [512][2048]
    const float* gamma_key = nullptr;         ///< [128]
    const float* gamma_query = nullptr;       ///< [128]
    float epsilon = 0.0f;
    float* raw = nullptr;                     ///< out [T][128]: the raw keys (a commit appends them again)
    float* query = nullptr;                   ///< out [T][4][128]: the queries, normalized and rotated
    float* tail_snap = nullptr;               ///< out [3][128]: the tail before this step
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;   ///< the indexer's state, as QsaIndexerBuffers
    int32_t* block_pos = nullptr;
    int64_t max_cells = 0;
    const int32_t* steps = nullptr;           ///< [T][kStepCount]; the positions of the T tokens must follow each other
    const int32_t* positions = nullptr;       ///< [T][4]: the query rows' rotary positions
    uint32_t* counters = nullptr;             ///< kQsaIndexCounters words, zero before the first launch; every launch leaves them zero
};

bool qsa_index_fuse_on();   ///< STRATA_QSA_INDEX_FUSE
/// The state and outputs of bf16_gemv_fp32_mmvf_multi (keys), copy_from_mapped (tail), native_qsa_indexer_append_steps, bf16_gemv_fp32_mmvf_multi (queries)
/// and native_qsa_rms_norm_rope, bit for bit.  False: nothing launched (other shapes, context scaling, STRATA_ROPE_TABLE or STRATA_E12_DECODE).
bool qsa_index_fuse(const QsaIndexFuse& f, const QsaShapes& s, const RopeScaling& scaling, int n_tok, void* stream);

}  // namespace strata::kernels
