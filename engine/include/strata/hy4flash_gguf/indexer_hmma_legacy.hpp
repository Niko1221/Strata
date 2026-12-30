// Cleanroom Pre-Blackwell Phase B (46-6): Volta (sm_70) & Turing (sm_75) FP16 HMMA + 2-Stage
// Bounding-Envelope 128K Sparse Indexer with CUDA-Graph-Safe Per-Query `d_n_kv_q` Dispatch.
//
// Replaces the slow scalar FP32 `score_k` dot-product 128K sparse indexer on pre-Ampere Tensor-Core GPUs:
//   - Volta  (sm_70, Tesla V100 / Titan V): mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//   - Turing (sm_75, RTX 20xx / TITAN RTX / Quadro RTX / Tesla T4): mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//     (strictly excludes non-TC GTX 16xx / T1000; strictly single-stream preserving sm_75 ASYNC_SHARED_STREAM=OFF!).
//
// Two complementary 100%-exact paths (0 false negatives, bit-exact top-K match vs reference FP32 scorer):
//   1. Two-Stage Bounding-Envelope Pruning (decode/verify T = 1..16 at long context up to 128K+):
//      - Maintains per-64-pool [min, max] envelopes (512 KiB/layer at 128K = 32,768 pools).
//      - Stage 1: Warp-parallel FP64-accumulated provable upper bound UB(t, p) per 64-pool page.
//      - Stage 2A: Exact FP32 scoring of top-M_seed pages to establish an exact n_keep-th lower bound tau.
//      - Stage 2B/C: Prunes every page with UB(t, p) < tau (0 false negatives!), scores ONLY surviving pages
//        in exact FP32, and emits exact lowest-index tie-broken ascending slots via 2048-bin float4 radix Top-K!
//   2. FP16 HMMA Pool Scorer + Provable Borderline Exact FP32 Refinement (prefill & high-survivor batches):
//      - Runs sm_70 m8n8k4 / sm_75 m16n8k8 FP16 HMMA (32x64 prefill tile or 16x32/16x64 small-T tile).
//      - Uses precomputed pool L2 norms and query L2 sums to bound |score_hmma - score_exact| <= err(t, j),
//        refining ONLY borderline pools around tau_h in exact FP32 -> 100% exact top-2048 parity at HMMA speed!
//
// CUDA Graph Safety:
//   - Zero host reads / zero cudaStreamSynchronize.
//   - All block sizes <= 256 threads (respects volta-forever <= 512-thread CUDA Graph cap on sm_70).
//   - Supports device-resident `cnt[2]`, `q_pos[n_tok]`, AND per-query `d_n_kv_q[n_tok]` live KV lengths.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Page granularity for bounding-envelope pruning (16 pools = 64 tokens at kpool=4; 2,048 pages at 128K).
constexpr int kIdxLegacyPagePools = 16;
constexpr int kIdxLegacyHeads     = 16;
constexpr int kIdxLegacyDim       = 128;

/// Device-resident bounding-envelope cache for one sparse layer's pooled keys [max_pools, 128].
/// Stores both axis-aligned [min, max] box AND exact L2 sphere radius around midpoint for min(box, sphere) UB!
struct IndexerEnvelopeLegacy {
    float* page_min  = nullptr;   ///< [max_pages, 128] per-page elementwise minimum of pooled keys
    float* page_max  = nullptr;   ///< [max_pages, 128] per-page elementwise maximum of pooled keys
    float* page_rad  = nullptr;   ///< [max_pages] exact max_{j in page} ||pooled[j] - 0.5*(min+max)||_2
    float* pool_l2   = nullptr;   ///< [max_pools] exact ||pooled[j]||_2 per pool (for HMMA exact refinement)
    float* max_l2    = nullptr;   ///< [1] device scalar max_{j < n_live} pool_l2[j]
    int max_pools    = 0;
    int max_pages    = 0;
};

/// Unified argument descriptor for legacy HMMA + 2-stage bounding-envelope sparse indexing.
struct IndexerLegacyArgs {
    const float* iq      = nullptr;       ///< [n_tok, 16, 128] roped indexer queries (FP32)
    const float* wgt     = nullptr;       ///< [n_tok, 16] scaled head weights (FP32)
    const float* pooled  = nullptr;       ///< [max_pool, 128] pooled keys (FP32)
    const IndexerEnvelopeLegacy* env = nullptr;  ///< optional bounding-envelope + L2 norm cache

    int n_tok            = 1;
    int max_pool         = 0;             ///< graph-safe pool capacity / score row stride (>= visible pools)
    int pool_stride      = 0;             ///< stride of score buffer in floats (0 => max_pool)
    int kpool            = 4;             ///< tokens per pool (4 on Hy4.1-Flash)
    int n_keep           = 511;           ///< top pools to select (511 * 4 + 4 tail = 2048 tokens)
    int n_sel            = 2048;          ///< output slot count per token (>= n_keep * kpool + tail)
    bool select_tail     = true;          ///< append mandatory causal tail group

    // Graph-safe device geometry (any non-null subset constrains visible pools per query token t):
    const std::int32_t* cnt      = nullptr;  ///< optional device [2] = {carry, n_pool}
    const std::int32_t* q_pos    = nullptr;  ///< optional device [n_tok] query token positions
    const std::int32_t* d_n_kv_q = nullptr;  ///< optional device [n_tok] per-query live KV lengths (CUDA-Graph safe!)

    // Execution controls (all default-ON for zero-env exact speed):
    bool use_two_stage   = true;          ///< enable 2-stage bounding-envelope pruning for small T when env != nullptr
    bool exact_refine    = true;          ///< refine HMMA borderline band in exact FP32 for 100% exact top-K parity

    // Buffers:
    float* score         = nullptr;       ///< [n_tok, pool_stride] score buffer (written by scorer / 2-stage)
    std::int32_t* sel_out = nullptr;      ///< [n_tok, n_sel] selected token slots (ascending + tail)
    void* scratch        = nullptr;       ///< workspace sized by indexer_legacy_scratch_bytes()
    std::size_t scratch_bytes = 0;
};

/// Zero-env dispatch telemetry counters for QA sign-off.
struct IndexerHmmaLegacyStats {
    std::uint64_t sm70_hmma_calls      = 0;
    std::uint64_t sm75_hmma_calls      = 0;
    std::uint64_t two_stage_calls      = 0;
    std::uint64_t exact_refine_calls   = 0;
    std::uint64_t radix_topk_calls     = 0;
    std::uint64_t envelope_updates     = 0;
};

/// True iff device is Volta sm_70 or Turing Tensor-Core sm_75 (excludes non-TC GTX 16xx).
bool indexer_hmma_legacy_supported(int device = -1);
bool indexer_hmma_legacy_is_volta(int device = -1);
bool indexer_hmma_legacy_is_turing_tc(int device = -1);

/// Memory sizing helpers.
std::size_t indexer_envelope_legacy_bytes(int max_pools);
void indexer_envelope_legacy_bind(IndexerEnvelopeLegacy& env, void* buf, int max_pools);
std::size_t indexer_legacy_scratch_bytes(int n_tok, int max_pool);

/// Build or incrementally update the per-64-pool [min, max] bounding envelope + L2 norms on GPU.
/// Graph-safe: zero host syncs; `update` refreshes pages overlapping `[first_pool, first_pool + count)`.
bool indexer_envelope_build_legacy(const float* pooled, int n_pools,
                                   const IndexerEnvelopeLegacy& env, void* stream);
bool indexer_envelope_update_legacy(const float* pooled, int first_pool, int count,
                                    const IndexerEnvelopeLegacy& env, void* stream);

/// Graph-safe device-counter envelope update: reads `cnt = {carry, n_pool}` on GPU to update
/// pages touched by committing `n_tok` new tokens (zero host syncs!).
bool indexer_envelope_update_cnt_legacy(const float* pooled, int n_tok, int kpool,
                                        const std::int32_t* cnt, int max_pools,
                                        const IndexerEnvelopeLegacy& env, void* stream);

/// Direct FP16 HMMA pool scorer (auto-dispatches Volta m8n8k4 vs Turing m16n8k8).
/// Writes `score[t, j]` for `0 <= j < nv(t)` (CUDA-Graph safe with `cnt`, `q_pos`, and/or `d_n_kv_q`).
bool indexer_scores_hmma_legacy(const IndexerLegacyArgs& args, void* stream);

/// Standalone 2048-bin 11+11+10-bit float4 radix Top-K selector (0-ULP exact ascending + lowest-index tie-break,
/// CUDA-Graph safe with `q_pos` and/or `d_n_kv_q`, <= 256 threads/block).
bool indexer_topk_radix_legacy(const float* score, std::int32_t* sel_out,
                               int n_tok, int pool_stride, int n_sel, int kpool, int n_keep,
                               const std::int32_t* q_pos, const std::int32_t* d_n_kv_q,
                               bool select_tail, void* stream);

/// Full 100%-exact 128K sparse indexer (auto-selects 2-stage bounding-envelope pruning for decode/verify
/// T <= 16 when `env != nullptr` and `max_pool >= 4 * n_keep`, or FP16 HMMA + borderline exact refinement
/// for prefill / dense scoring). Zero host syncs, CUDA-Graph safe, single-stream!
bool indexer_select_hmma_legacy(const IndexerLegacyArgs& args, void* stream);

/// Diagnostic helper: read back per-query pruned/surviving page counts from the last 2-stage run
/// (ONLY for unit tests / benchmarks; never called in production inference!).
bool indexer_legacy_read_prune_stats(const IndexerLegacyArgs& args,
                                     std::int32_t* out_active_pages,
                                     std::int32_t* out_total_pages,
                                     void* stream);

/// Telemetry counters.
IndexerHmmaLegacyStats indexer_hmma_legacy_stats() noexcept;
void indexer_hmma_legacy_reset_stats() noexcept;

}  // namespace strata::hy4_flash::own
