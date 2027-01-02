// include/strata/core/batch_wide_groups.hpp - header-only opt-in policies for wide batch-MTP
// grouped GDN/QSA execution (`STRATA_BATCH_WIDE_GROUPS`) and multi-slot fused MTP drafting
// (`STRATA_BATCH_MTP_FUSED`).
//
// Strictly opt-in (default off = 100% byte-identical stock behavior):
//   * `STRATA_BATCH_WIDE_GROUPS`:
//       - unset / "" : keep stock `nv8211_batch_wide()` decision; stock per-slot commit loops.
//       - "0"        : force wide groups off (`false`) and keep stock commit loops.
//       - "1"        : enable wide S <= kVerifyMaxT grouping across GDN conv/step_norm/commit and
//                      QSA attn rows (with safe <=8 QsaScoreRows chunking), PLUS grouped
//                      `capture_commit_batch` (`copy_from_mapped_multi`, `gdn_conv_commit_groups`,
//                      and `native_qsa_indexer_append_groups` with fused `tail_src` + `pos_ptr`).
//       - "2"        : enable ONLY the 4 wide-group sites (`nv8211_batch_wide() == true`), keeping
//                      stock per-slot `gdn_conv_commit` / `native_qsa_indexer_append` for A/B ablation.
//   * `STRATA_BATCH_MTP_FUSED`:
//       - widens solo `mtp` workspace `max_t` up to `min(batch, kVerifyNarrowT)` so B=8 runs in 1 chunk
//         instead of 2 chunks of 4;
//       - unlocks `native_experts_` and `q4s_experts_` in `MtpDrafter::can_draft_slots` / `record_rest_slots`;
//       - collapses the up-to-2^8 catch-up subset graph explosion to <= 2 captured graphs per active slot set
//         via fixed-mask Pass 1 (keep==1 slots write cell `pos0` idempotently in both passes; keep==2 slots
//         write `pos0` then `pos0 + 1`).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Resolve `STRATA_BATCH_WIDE_GROUPS` for the 4 wide-group sites in `verify.cpp` (`nv8211_batch_wide()`).
/// Unset / empty / unrecognized values preserve `nv8211_wide` verbatim.
inline bool batch_wide_groups_env_resolve(const char* env_val, bool nv8211_wide) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return nv8211_wide;
    if (env_val[0] == '0' && env_val[1] == '\0') return false;
    if ((env_val[0] == '1' || env_val[0] == '2') && env_val[1] == '\0') return true;
    return nv8211_wide;
}

/// True ONLY on exact `STRATA_BATCH_WIDE_GROUPS=1`: enables grouped `capture_commit_batch`
/// (`copy_from_mapped_multi`, `gdn_conv_commit_groups`, and `native_qsa_indexer_append_groups` with
/// fused `tail_src` restore + `pos_ptr`).
inline bool batch_wide_commit_groups_on(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] == '1' && env_val[1] == '\0';
}

/// Matches existing `STRATA_BATCH_MTP_FUSED` parsing in `generate.cpp`: non-empty and not starting with '0'.
inline bool batch_mtp_fused_env_on(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] != '\0' && env_val[0] != '0';
}

/// Solo `mtp` workspace `max_t` sizing when `STRATA_BATCH_MTP_FUSED=1` is active for single-stage native
/// batch-MTP.  When off (or DFlash2 / multi-stage / non-batch-MTP), returns `base_mtp_t` unchanged.
inline int batch_mtp_fused_solo_max_t(int base_mtp_t, bool fused_on, bool batch_mtp, bool batch_df2_wanted,
                                      bool single_stage, int batch_slots, int verify_narrow_t) noexcept {
    if (!fused_on || !batch_mtp || batch_df2_wanted || !single_stage) return base_mtp_t;
    if (verify_narrow_t < 1) return base_mtp_t;
    const int capped_batch = std::min(batch_slots, verify_narrow_t);
    return capped_batch > base_mtp_t ? capped_batch : base_mtp_t;
}

/// Maximum slots per `MtpDrafter::draft_slots` chunk respecting `max_t`, `kFusedGrMaxT`, `kQsaAttnMaxSlots`,
/// the 8-row staging cap, and `moe_group_resident`'s `T * K <= 128` hard limit.
inline int batch_mtp_fused_chunk_cap(int max_t, int fused_gr_max_t, int attn_max_slots, int64_t top_k) noexcept {
    const int64_t k = top_k > 0 ? top_k : 1;
    const int resident_cap = (int) std::min<int64_t>(8, 128 / k);
    return std::min(std::min(max_t, fused_gr_max_t), std::min(attn_max_slots, resident_cap));
}

/// Fixed-mask Pass-1 catch-up decision for a `draft_slots` chunk of `chunk` canonicalized items:
/// returns `chunk` if ANY slot has `keep == 2` (so all 2^chunk - 1 non-empty acceptance patterns share
/// ONE captured graph; keep==1 slots write cell `pos0` idempotently in Pass 1 and Pass 2), else `0`
/// (Pass 1 skipped completely when every slot rejected its draft).
inline int batch_mtp_fused_catchup_count(const int* keeps, int chunk) noexcept {
    if (keeps == nullptr || chunk <= 0) return 0;
    for (int i = 0; i < chunk; ++i) {
        if (keeps[i] == 2) return chunk;
    }
    return 0;
}

/// Safe `QsaScoreRows` chunk width (`QsaScoreRows::pooled[8]` / `dead[8]`): always <= 8 even when
/// `rows_ok` runs wide windows (`9..kAttnRowsMax`).
inline int qsa_score_rows_chunk_width(int remaining, int max_chunk = 8) noexcept {
    if (remaining <= 0 || max_chunk <= 0) return 0;
    return remaining < max_chunk ? remaining : max_chunk;
}

}  // namespace strata::core
