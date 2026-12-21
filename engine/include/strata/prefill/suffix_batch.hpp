// include/strata/prefill/suffix_batch.hpp - opt-in 0-ULP zero-extra-VRAM batched multi-slot suffix prefill
// contract & pure planning primitives (header-only, C++17).
//
// STRATA_SUFFIX_BATCH_PREFILL=1 (strictly default OFF; unset, "0", or invalid -> 100% byte-identical stock D==M):
//   Fixes four gaps that prevent stock BCO / Prefill::run_multi from accelerating agentic suffix bursts on RTX 5090:
//     1. Stock Prefill::run_multi (lm_prepare) rejects m.fused_bufs (prefill.cpp:9577) and NVFP4 (L9574), allocates
//        ~235 MiB extra VRAM, and uses non-0-ULP group-order moe_scatter_add.
//     2. Stock BCO co_run (generate.cpp:24835,24883) hardcodes pos0=0 and calls session_zero() on every follower slot,
//        destroying shared-prefix and multi-turn cached KV/GDN state.
//   When STRATA_SUFFIX_BATCH_PREFILL=1 is set:
//     - Cold shared-prefix bursts (e.g. B=8 sharing a 32K system prompt + 4K unique suffixes) cut at the optimal
//       page-aligned LCP > read_from, read [read_from, LCP) ONCE into main, clone main -> followers (zero-copy CoW
//       under STRATA_PREFIX_COW=1), and batch all unique suffixes in ONE chunk-major MoE pass.
//     - Multi-turn agent bursts preserve each idle follower slot's cached live/checkpoint prefix without session_zero.
//     - Prefill::run_suffix_batch packs suffix slices into existing m.T chunk buffers (0 MiB extra VRAM), runs
//       attention/PLE/HC/router/shared-expert per segment at exact M=S_i (0-ULP cuBLAS/GDN/QSA parity), and runs
//       routed MoE experts ONCE across all sum(S_i) tokens with exact k=0..K-1 moe_combine order (0-ULP!).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::prefill {

/// Strict opt-in parser for STRATA_SUFFIX_BATCH_PREFILL: only exact "1" enables; everything else -> false.
inline constexpr bool suffix_batch_parse(const char* env) noexcept {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// Process-wide STRATA_SUFFIX_BATCH_PREFILL toggle (strictly default OFF; disabled on Metal/SYCL).
inline bool suffix_batch_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SUFFIX_BATCH_PREFILL");
        return v != nullptr && v[0] == '1' && suffix_batch_parse(v);
    }();
    return on;
#endif
}

/// View over a token sequence (int64_t ids, matching generate.cpp's prompt representation).
struct SuffixTokenView {
    const int64_t* data = nullptr;
    int64_t size = 0;
};

/// Compute common prefix length between two int64_t token sequences, bounded by limit.
inline int64_t suffix_batch_common_prefix(const int64_t* a, int64_t na, const int64_t* b, int64_t nb,
                                          int64_t limit) noexcept {
    if (a == nullptr || b == nullptr || na <= 0 || nb <= 0 || limit <= 0) return 0;
    int64_t bound = na < nb ? na : nb;
    if (limit < bound) bound = limit;
    int64_t i = 0;
    while (i < bound && a[i] == b[i]) ++i;
    return i;
}

/// Compute common prefix length between an int64_t prompt and an int32_t cached slot/checkpoint token sequence.
inline int64_t suffix_batch_common_prefix_i32(const int64_t* a, int64_t na, const int32_t* b, int64_t nb,
                                              int64_t limit) noexcept {
    if (a == nullptr || b == nullptr || na <= 0 || nb <= 0 || limit <= 0) return 0;
    int64_t bound = na < nb ? na : nb;
    if (limit < bound) bound = limit;
    int64_t i = 0;
    while (i < bound && a[i] == static_cast<int64_t>(b[i])) ++i;
    return i;
}

/// Optimal page-aligned LCP cut > read_from for a cold shared-prefix burst (lead + followers).
/// Returns 0 when no shared-prefix cut saves at least `min_lcp` tokens beyond `read_from`.
/// Guarantees:
///   - lcp == 0 OR (lcp > read_from && lcp < lead_n - 1 && (lcp % page_align) == 0)
///   - Every matching follower retains at least 1 suffix token before its final window token (lcp < follower.size - 1).
/// Maximizes total saved prefix tokens: count(m_f >= lcp) * (lcp - read_from).
inline int64_t suffix_batch_lcp(const int64_t* lead_ids, int64_t lead_n,
                                const std::vector<SuffixTokenView>& followers,
                                int64_t read_from, int64_t min_lcp = 256,
                                int64_t page_align = 64) {
    if (lead_ids == nullptr || lead_n < 3 || followers.empty()) return 0;
    if (read_from < 0) read_from = 0;
    if (page_align < 1) page_align = 1;
    if (min_lcp < 1) min_lcp = 1;

    // Max valid cut leaves at least 1 token in [lcp, lead_n - 1) so lead still participates in the suffix batch.
    const int64_t lead_cap = lead_n - 2;
    if (lead_cap <= read_from) return 0;

    std::vector<int64_t> matches;
    matches.reserve(followers.size());
    for (const SuffixTokenView& fv : followers) {
        if (fv.data == nullptr || fv.size < 3) continue;
        const int64_t f_cap = fv.size - 2;
        const int64_t lim = f_cap < lead_cap ? f_cap : lead_cap;
        // Compare up to lim + 1 so aligned < raw guarantees ids[aligned] == fv.data[aligned]
        // (preserving next-token embedding parity at cell aligned - 1 for MTP draft KV!).
        const int64_t cmp_lim = lim + 1;
        const int64_t raw = suffix_batch_common_prefix(lead_ids, lead_n, fv.data, fv.size, cmp_lim);
        if (raw <= 1) continue;
        const int64_t aligned = ((raw - 1) / page_align) * page_align;
        if (aligned > read_from && aligned <= lim && aligned - read_from >= min_lcp) {
            matches.push_back(aligned);
        }
    }
    if (matches.empty()) return 0;
    std::sort(matches.begin(), matches.end());

    int64_t best_lcp = 0;
    int64_t best_saved = 0;
    for (size_t i = 0; i < matches.size(); ++i) {
        if (i > 0 && matches[i] == matches[i - 1]) continue;
        const int64_t cand = matches[i];
        const int64_t n_match = static_cast<int64_t>(matches.size() - i);
        const int64_t saved = n_match * (cand - read_from);
        if (saved > best_saved || (saved == best_saved && cand > best_lcp)) {
            best_saved = saved;
            best_lcp = cand;
        }
    }
    return best_lcp;
}

/// Source chosen to initialize a follower slot before batched suffix prefill.
enum class SuffixPrefixSource : int {
    ColdZero = 0,       ///< pos0 == 0: reset slot via session_zero
    SlotLive = 1,       ///< pos0 == slot.ids.size(): continue in-place with ZERO copy / ZERO session_zero
    SlotCheckpoint = 2, ///< pos0 == slot.checks[ckpt_idx].ids.size(): restore slot's own checkpoint in-place
    MainClone = 3,      ///< pos0 == main_pos: clone main's [0, main_pos) prefix into slot (zero-copy CoW under SWARM-KV)
};

/// Result of choosing the deepest valid prefix source for one follower request.
struct SuffixPrefixPlan {
    SuffixPrefixSource source = SuffixPrefixSource::ColdZero;
    int64_t pos0 = 0;
    int ckpt_index = -1;
};

/// Lightweight description of a follower slot's cached state for prefix selection.
struct SuffixSlotCandidate {
    bool usable = false;            ///< !active && cached && !partial && !tainted && cvec == want_cvec
    const int32_t* live_ids = nullptr;
    int64_t live_len = 0;
    std::vector<const int32_t*> ckpt_ids;
    std::vector<int64_t> ckpt_lens;
};

/// Select the deepest valid prefix source for a follower request `req_ids[0..req_n)` (reading `0..req_n-1`).
/// Strictly enforces `pos0 < req_n - 1` so at least 1 suffix token remains to prefill before the final token.
/// When `require_next_tok_match` is true (e.g. `batch_mtp`), `MainClone` also requires `main_ids[main_pos] == req_ids[main_pos]`
/// so MTP draft KV cell `main_pos - 1` (built with `cur[main_pos]`) is 0-ULP bit-identical!
/// Tie-break prefers zero-copy SlotLive > SlotCheckpoint > MainClone > ColdZero.
inline SuffixPrefixPlan suffix_batch_pick_prefix(const int64_t* req_ids, int64_t req_n,
                                                 const SuffixSlotCandidate& slot_state,
                                                 const int64_t* main_ids, int64_t main_len,
                                                 int64_t main_pos,
                                                 bool require_next_tok_match = false) noexcept {
    SuffixPrefixPlan best{};
    if (req_ids == nullptr || req_n < 3) return best;
    const int64_t max_pos0 = req_n - 2; // leaves >= 1 suffix token in [pos0, req_n - 1)

    if (slot_state.usable) {
        if (slot_state.live_ids != nullptr && slot_state.live_len >= 1 && slot_state.live_len <= max_pos0) {
            if (suffix_batch_common_prefix_i32(req_ids, req_n, slot_state.live_ids, slot_state.live_len,
                                               slot_state.live_len) == slot_state.live_len) {
                best.source = SuffixPrefixSource::SlotLive;
                best.pos0 = slot_state.live_len;
                best.ckpt_index = -1;
            }
        }
        const size_t n_ck = slot_state.ckpt_ids.size() < slot_state.ckpt_lens.size()
                                ? slot_state.ckpt_ids.size()
                                : slot_state.ckpt_lens.size();
        for (size_t i = 0; i < n_ck; ++i) {
            const int64_t clen = slot_state.ckpt_lens[i];
            if (slot_state.ckpt_ids[i] == nullptr || clen < 1 || clen > max_pos0 || clen <= best.pos0) continue;
            if (suffix_batch_common_prefix_i32(req_ids, req_n, slot_state.ckpt_ids[i], clen, clen) == clen) {
                best.source = SuffixPrefixSource::SlotCheckpoint;
                best.pos0 = clen;
                best.ckpt_index = static_cast<int>(i);
            }
        }
    }

    const int64_t need_main = require_next_tok_match ? (main_pos + 1) : main_pos;
    if (main_ids != nullptr && main_pos >= 1 && main_pos <= max_pos0 && main_pos > best.pos0 &&
        main_len >= need_main && req_n >= need_main) {
        if (suffix_batch_common_prefix(req_ids, req_n, main_ids, main_len, need_main) == need_main) {
            best.source = SuffixPrefixSource::MainClone;
            best.pos0 = main_pos;
            best.ckpt_index = -1;
        }
    }
    return best;
}

/// One contiguous slice of a segment packed into a chunk-major super-batch of <= m.T tokens.
struct SuffixSlice {
    size_t seg_idx = 0; ///< index into caller's `segs`
    int64_t seg_c0 = 0; ///< offset within segment's `tokens`
    int64_t pos0 = 0;   ///< absolute position `segs[seg_idx].pos0 + seg_c0`
    int64_t n = 0;      ///< tokens in this slice (1 <= n <= chunk_cap)
    int64_t off = 0;    ///< token offset inside super-batch buffers [0, total_tokens)
};

/// One super-batch of slices whose combined token count fits inside existing `m.T` buffers (0 MiB extra VRAM).
struct SuffixSuperBatch {
    std::vector<SuffixSlice> slices;
    int64_t total_tokens = 0;
};

/// Partition segments into chunk-capped super-batches (each `total_tokens <= chunk_cap`), preserving within-segment
/// chronological order across super-batches so GDN/QSA/PLE state advances monotonically for every segment.
inline std::vector<SuffixSuperBatch> suffix_batch_pack_groups(const std::vector<int64_t>& seg_lens,
                                                              const std::vector<int64_t>& seg_pos0,
                                                              int64_t chunk_cap) {
    std::vector<SuffixSuperBatch> batches;
    if (chunk_cap <= 0 || seg_lens.empty() || seg_lens.size() != seg_pos0.size()) return batches;

    // Emit slices in round-robin rounds across segments when any segment exceeds chunk_cap so short segments pack
    // with long segments' chunks while every segment's own chunks stay strictly in ascending order.
    std::vector<int64_t> cursor(seg_lens.size(), 0);
    bool any_left = true;
    SuffixSuperBatch cur;
    auto flush = [&]() {
        if (!cur.slices.empty()) {
            batches.push_back(std::move(cur));
            cur = SuffixSuperBatch{};
        }
    };

    while (any_left) {
        any_left = false;
        for (size_t i = 0; i < seg_lens.size(); ++i) {
            if (cursor[i] >= seg_lens[i]) continue;
            const int64_t rem = seg_lens[i] - cursor[i];
            const int64_t take = rem < chunk_cap ? rem : chunk_cap;
            if (!cur.slices.empty() && cur.total_tokens + take > chunk_cap) {
                flush();
            }
            SuffixSlice sl;
            sl.seg_idx = i;
            sl.seg_c0 = cursor[i];
            sl.pos0 = seg_pos0[i] + cursor[i];
            sl.n = take;
            sl.off = cur.total_tokens;
            cur.slices.push_back(sl);
            cur.total_tokens += take;
            cursor[i] += take;
            if (cursor[i] < seg_lens[i]) any_left = true;
        }
    }
    flush();
    return batches;
}

/// Pure eligibility contract for Prefill::run_suffix_batch (0-ULP chunk-major batched routed-MoE prefill).
struct SuffixBatchEligibility {
    bool enabled = false;           ///< STRATA_SUFFIX_BATCH_PREFILL=1
    bool single_stage = false;      ///< next_ == nullptr && stage_lb_ == 0 && stage_le_ == n_layers
    bool no_special_modes = false;  ///< !hand_in_, no loop/vision/taps/KVA/peer/r16/dm16/cvec/fuse_inject/dbg
    bool native_fused_all = false;  ///< every layer supported by fused::experts_native / fp4_tc / fp8_mxf_tc, !hadamard
    bool buffers_ready = false;     ///< m.T >= 1, m.group_cap == 0, m.GU/H/Xq/Dm/slot_dev/src_dev/cache present
    bool experts_accessible = false;///< all experts resident OR (m.src != nullptr && m.ring >= 2 && non-transient blobs)
    size_t seg_count = 0;           ///< >= 2 segments
};

inline constexpr bool suffix_batch_eligible(const SuffixBatchEligibility& e) noexcept {
    return e.enabled && e.single_stage && e.no_special_modes && e.native_fused_all &&
           e.buffers_ready && e.experts_accessible && e.seg_count >= 2;
}

/// One-time diagnostic banner ONLY when STRATA_SUFFIX_BATCH_PREFILL=1 activates.
inline void suffix_batch_log_once(int64_t chunk_cap, bool enabled) {
    if (!enabled || chunk_cap <= 0) return;
    static const bool logged = [chunk_cap] {
        std::fprintf(stderr,
                     "strata prefill: STRATA_SUFFIX_BATCH_PREFILL=1 active (0-ULP zero-extra-VRAM chunk-major suffix "
                     "MoE batching, chunk_cap=%lld, prefix-aware BCO LCP CoW clone)\n",
                     (long long) chunk_cap);
        return true;
    }();
    (void) logged;
}

}  // namespace strata::prefill
