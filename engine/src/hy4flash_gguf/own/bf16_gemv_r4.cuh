// Cleanroom R=4 multi-row BF16x2 GEMV (nt=1..8 single weight read!) + 2-tier shortlist DFly LM head helper.
//
// Solves Smoking Gun #3 (16A) & Item A7 (14A):
//   - Reads `output.weight` ([120,832 x 3,072] = 708 MiB BF16) STRICTLY ONCE for every `nt` in 1..8 (eliminating the
//     2x..4x HBM traffic bug of `sm120_bf16_gemv` `pad_cols=8` AND replacing 1-row/warp scalar `bf16_k` on Ada/Ampere/GB10!).
//   - R=4 rows per warp (16 rows/CTA) with 128-bit coalesced weight loads (`uint4` -> 4x bf16x2 fast unpack),
//     shared-memory activation broadcast for `nt >= 2`, and 0-ULP bit-exact FP32 accumulation matching `bf16_k`.
//   - Clean 2-tier shortlist DFly2.1 LM head (`bf16_gemv_r4_indexed` with 0 MiB extra VRAM, `bf16_shortlist_pack` for
//     contiguous Tier-0 cache, and `bf16_shortlist_top2` fused top-2 margin confidence check for lossless Tier-1 fallback).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Single-matrix R=4 BF16 GEMV: `y[c][row] = sum_i x[c][i] * bf16(w[row][i])` for `c in [0, ncols)`.
/// For `ncols in 1..8`, reads `w` STRICTLY ONCE (exact specialized templates for 1, 2, 3, 4, 5, 6, 7, 8 with zero
/// wasted padding columns!). For `ncols > 8`, tiles in chunks of 8.
/// Bit-exact (`0-ULP`) with `decode_misc.cu`'s `bf16_k` for all even `n_in`.
bool bf16_gemv_r4(const float* x, const std::uint16_t* w, float* y,
                  std::int64_t n_in, std::int64_t n_out, int ncols, void* stream);

/// Grouped R=4 BF16 GEMV across `n_group` independent matrices/heads (drop-in upgrade for `bf16_gemv_grouped`).
bool bf16_gemv_r4_grouped(const float* x, const void* w, std::size_t w_stride_bytes, float* y,
                          std::int64_t n_in, std::int64_t n_out, int n_group, int ncols, void* stream);

/// Zero-extra-VRAM indexed R=4 BF16 GEMV over a shortlist of `n_short` rows:
/// `y[c][r] = dot(x[c], w[row_ids[r]])` for `r in [0, n_short)`, `c in [0, ncols)`.
/// Reads ONLY `n_short / vocab` of `output.weight` (e.g. 24 MiB vs 708 MiB for `n_short=4096`) with 0 B extra VRAM!
bool bf16_gemv_r4_indexed(const float* x, const std::uint16_t* w_full, const std::int32_t* row_ids,
                          float* y_short, std::int64_t n_in, std::int64_t n_short, int ncols, void* stream);

/// Pack `n_short` rows selected by `row_ids[0..n_short-1]` from `w_full` (`[vocab, n_in]` BF16) into a contiguous
/// Tier-0 shortlist weight matrix `w_packed` (`[n_short, n_in]` BF16) for peak HBM/L2 streaming efficiency.
bool bf16_shortlist_pack(const std::uint16_t* w_full, const std::int32_t* row_ids,
                         std::uint16_t* w_packed, std::int64_t n_in, std::int64_t n_short, void* stream);

/// Per-column Tier-0 shortlist summary produced by `bf16_shortlist_top2`.
struct ShortlistTop2 {
    std::int32_t top1_id;   // mapped vocabulary ID (`row_ids[best_idx]`, or `best_idx` if `row_ids == nullptr`)
    std::int32_t top2_id;   // second-best vocabulary ID
    float top1_val;         // highest logit in shortlist
    float top2_val;         // second-highest logit in shortlist
};

/// Compute top-2 logits + mapped vocab IDs per column `c in [0, ncols)` over `logits[ncols][n_rows]`, and write
/// `*d_needs_fallback = 1` (else `0`) if ANY column has `(top1_val - top2_val) < margin_thresh` (optional, may be null).
/// Fully CUDA-Graph-capturable (zero host syncs, zero allocations).
bool bf16_shortlist_top2(const float* logits, const std::int32_t* row_ids,
                         std::int64_t n_rows, int ncols, float margin_thresh,
                         ShortlistTop2* d_out, std::int32_t* d_needs_fallback, void* stream);

/// Lightweight host-side coordinator for 2-tier DFly2.1 BF16 LM head (Tier-0 shortlist + lossless Tier-1 fallback).
/// Supports either packed contiguous Tier-0 (`w_packed != nullptr`) or 0-VRAM indirect Tier-0 (`w_packed == nullptr`).
struct Bf16TwoTierHead {
    const std::uint16_t* w_full = nullptr;      // [vocab, n_in] BF16 full LM head
    const std::uint16_t* w_packed = nullptr;    // optional [n_short, n_in] contiguous Tier-0 BF16 weights
    const std::int32_t* d_short_ids = nullptr;  // [n_short] vocab IDs in Tier-0
    std::int64_t n_in = 0;
    std::int64_t vocab = 0;
    std::int64_t n_short = 0;
    float margin_thresh = 1.5f;                 // Tier-0 accept margin (`top1 - top2 >= margin_thresh`)

    // Telemetry counters (updated when run via helper)
    std::uint64_t tier0_calls = 0;
    std::uint64_t tier1_fallbacks = 0;

    /// Execute Tier-0 shortlist GEMV + Top-2 confidence check on `stream`.
    /// `logits_short` has size `[ncols][n_short]`.
    bool run_tier0(const float* x, int ncols, float* logits_short,
                   ShortlistTop2* d_top2, std::int32_t* d_needs_fallback, void* stream);

    /// Execute Tier-1 full-vocab `bf16_gemv_r4` (`[ncols][vocab]`, single weight read!) + Top-2 extraction on `stream`.
    bool run_tier1_full(const float* x, int ncols, float* logits_full,
                        ShortlistTop2* d_top2, void* stream);
};

/// Zero-env dispatch telemetry counters for `bf16_gemv_r4`.
struct Bf16GemvR4Stats {
    std::uint64_t r4_calls = 0;
    std::uint64_t r4_wide_calls = 0;      // ncols in 2..8 single-read calls
    std::uint64_t indexed_calls = 0;
    std::uint64_t shortlist_top2_calls = 0;
};
Bf16GemvR4Stats bf16_gemv_r4_stats() noexcept;
void bf16_gemv_r4_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
