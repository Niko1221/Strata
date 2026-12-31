// include/strata/kernels/qsa_attn.hpp - the second half of a sparse attention layer of a one-conversation window in three launches (sm_80+).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_QSA_ATTN_FUSE=1 (off when unset): from the finished q / k / v products and the chosen cells to the q8_1 input of the output product, bit for bit
// what the engine's kernels give:
//   1. qsa_heads   norm + rope of the q and the k heads and the K/V append (qsa_attn_heads.cu)
//   2. qsa_chunks  the chunks of 64 cells, by blocks that stay and take one chunk after another; K and V of a chunk come at once (qsa_attn.cu)
//   3. qsa_finish  merge of the chunks, output gate, quantizer (qsa_attn_heads.cu)
// INT8 K/V in the card's memory, 1..32 tokens.  STRATA_QSA_ATTN_EARLY=n: the PDL trigger right after the wait instead of at the end (bits: 1 heads,
// 2 chunks, 4 finish; default 0).  STRATA_QSA_ATTN_CHECK=0 skips the comparison with the engine's kernels that qsa_attn_prepare makes once per card.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaHeads {
    const float *q_full = nullptr, *g_q = nullptr;            // [T][16][512] (q | gate); nullptr: the q heads are somebody else's
    float* q = nullptr;                                       // [T][16][256]
    const int32_t* pos_q = nullptr;                           // [T][16]
    const float *k = nullptr, *v = nullptr, *g_k = nullptr;   // [T][2][256], before norm and rope
    const int32_t *pos_k = nullptr, *step = nullptr;          // [T][2], [T][kStepCount]
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    const int32_t* page_table = nullptr;
    int page_size = 0, T = 0;
    float eps = 1e-6f;
};

/// Once per card, never inside a stream capture.  Nothing happens without the switch.
void qsa_attn_prepare(const QsaShapes& s, const RopeScaling& rope, void* stream);
/// The three kernels may run for these shapes and pools now.
bool qsa_attn_ready(const QsaShapes& s, const RopeScaling& rope, const QsaAttnPools& pools, int64_t cap, int T);

void qsa_heads(const QsaHeads& a, const RopeScaling& rope, void* stream);
/// Partials of chunks past the end of a token's list are left as they were (qsa_finish does not read them).  Arguments as qsa_decode_attn_batch.
void qsa_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, int T, void* stream);
void qsa_finish(const float* scratch, const int32_t* steps, int64_t cap, const QsaShapes& s, const float* q_full, void* xq_out, int T, void* stream);

bool qsa_heads_rope_ok(const RopeScaling& rope);   // (no float64 angle table)
int qsa_attn_early();
/// Tests: on = 0 / 1 replaces the switch, -1 the environment's; early likewise.
void qsa_attn_force(int on, int early);

}  // namespace strata::kernels