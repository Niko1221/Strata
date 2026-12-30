// include/strata/core/mtp_slim.hpp - opt-in 0-ULP MTP drafter VRAM slimming (header-only, CPU).
//
// STRATA_MTP_SLIM=1 (opt-in; unset or 0: 100% byte-identical legacy allocation):
//   1. Drops 100%-dead `idx_pooled` rows from every MtpDrafter QsaState (dense attention never uses an indexer:
//      4/8/16 MiB per drafter at 32K/64K/128K -> 36/72/144 MiB across 9 drafters in --batch 8 --batch-mtp).
//   2. Unblocks the existing `kv_mode == 2` window GPU ring (`ring = window + 4*max_t + 64`) when
//      `window < max_cells` even with `g_kv_resident == 0` (non-streamed 16/24/32 GiB GPUs), saving
//      296 MiB (64K) / 890 MiB (128K) across 9 INT8 drafters (575 / 1,727 MiB FP16) while keeping 0-ULP
//      bit-exact attention over `[pos - window, pos]` and reusing the existing host-mirror / kv_restore /
//      Prefill::draft_kv / OOM-fallback infrastructure.
//   3. Shares the solo drafter's scratch `arena_`, `head_logits_`, and `slot_mtp_rows` across non-concurrent
//      batch slot drafters (`!piped_mtp && !STRATA_BATCH_CONCURRENT_READ`), and sizes `head_logits_` to
//      `n_dvocab_` when a draft-vocab subset is active, saving about 0.113 GiB (+32.5 MiB off auto-cache reserve).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// Sentinel `ring_cells` value passed by MtpDrafter to `qsa_state_bytes` / `qsa_state_init` when
/// `STRATA_MTP_SLIM=1` and the draft layer keeps its K/V fully resident (window disabled, window >= max_cells,
/// or pinned-RAM fallback): selects `kv_mode = 0` with `pooled_rows = 2` (no dead indexer table) without
/// changing `qsa_state_bytes` / `qsa_state_init` signatures.
inline constexpr int64_t kQsaRingNoIndexer = -2;

/// Strict opt-in parser for STRATA_MTP_SLIM (unset, empty, "0", or non-numeric -> false).
inline bool mtp_slim_parse(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

/// Process-wide STRATA_MTP_SLIM toggle (strictly default OFF).
inline bool mtp_slim_enabled() {
    static const bool on = mtp_slim_parse(std::getenv("STRATA_MTP_SLIM"));
    return on;
}

/// Process-wide STRATA_BATCH_CONCURRENT_READ toggle check (concurrent prompt reader shares solo mtp.arena_
/// if Prefill::draft_kv declines, so slim slot drafters keep private scratch when concurrent read is enabled).
inline bool mtp_slim_concurrent_read_parse(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

/// Pure representation of `layer.cpp`'s `KvPlan`.
struct QsaKvPlan {
    int mode = 0;
    int64_t pages = 0;
    int64_t slots = 0;
    int64_t pooled_rows = 0;
};

/// Resolves QsaState layout (`mode`, `pages`, `slots`, `pooled_rows`).
/// When `mtp_slim == false`, this is 100% identical to legacy `layer.cpp::kv_plan`.
inline QsaKvPlan resolve_qsa_kv_plan(int64_t max_cells, int64_t page_size, int64_t idx_block, int64_t kv_resident,
                                     int64_t kv_resident_min, int64_t ring_cells, bool ring_off, bool main_off,
                                     bool mtp_slim) {
    QsaKvPlan p;
    if (max_cells <= 0 || page_size <= 0 || idx_block <= 0) return p;
    p.pages = (max_cells + page_size - 1) / page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / idx_block + 2;

    if (mtp_slim) {
        if (ring_cells == kQsaRingNoIndexer) {
            p.pooled_rows = 2;   // drafter has no indexer; keep fully resident (mode 0)
            return p;
        }
        if (ring_cells > 0) {
            p.pooled_rows = 2;   // drafter has no indexer even if ring_off or r >= pages
            if (!ring_off) {
                const int64_t r = (ring_cells + page_size - 1) / page_size;
                if (r < p.pages) {
                    p.mode = 2;
                    p.slots = r;
                }
            }
            return p;
        }
    }

    if (kv_resident <= 0 || ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    if (ring_cells > 0 ? ring_off : main_off) return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + page_size - 1) / page_size;
        if (r < p.pages) {
            p.mode = 2;
            p.slots = r;
            p.pooled_rows = 2;   // the drafter has no indexer
        }
    } else {
        const int64_t r = (std::max(kv_resident, kv_resident_min) + page_size - 1) / page_size;
        if (r < p.pages) {
            p.mode = 1;
            p.slots = r;
        }
    }
    return p;
}

/// Computes `ring_cells` argument passed by MtpDrafter::load to `qsa_state_bytes` / `qsa_state_init`.
/// A7 (#10588): When `window >= max_cells` (e.g. <= 32,768 context), return `-1` (fully resident in VRAM) rather
/// than `0` so the draft layer never enters `kv_mode == 1` (main-layer paged KV streaming, which the drafter never
/// resolves and would otherwise attend blind over unmapped pages).
inline int64_t mtp_slim_ring_arg(bool slim, int64_t window, int64_t max_cells, int max_t) {
    if (window > 0 && window < max_cells) return window + 4 * (int64_t) max_t + 64;
    return slim ? kQsaRingNoIndexer : -1;
}

/// Computes fallback `ring_cells` argument when pinned host RAM for a ring is exhausted.
inline int64_t mtp_slim_ring_fallback_arg(bool slim) {
    return slim ? kQsaRingNoIndexer : -1;
}

/// Preconditions for a batch slot drafter to borrow `shared->arena_` (zero overlap: only when neither drafter
/// uses async piped chains, concurrent prompt read is off, CUDA conditional graph chain is off, and
/// geometry/window/cap/arena layout match exactly).
struct MtpArenaShareArgs {
    bool slim = false;
    bool has_shared = false;
    bool force_on = false;
    bool shared_force_on = false;
    bool floor_on = false;
    bool shared_floor_on = false;
    bool concurrent_read = false;
    bool cond_graph = false;
    bool same_geometry_and_k = false;
    bool shared_arena_nonnull = false;
    int device = -1;
    int shared_device = -1;
    int max_t = 0;
    int shared_max_t = 0;
    int64_t window = 0;
    int64_t shared_window = 0;
    int64_t cap = 0;
    int64_t shared_cap = 0;
    uint64_t arena_bytes = 0;
    uint64_t shared_arena_bytes = 0;
};

inline bool mtp_slim_can_share_arena(const MtpArenaShareArgs& a) {
    if (!a.slim || !a.has_shared || !a.shared_arena_nonnull) return false;
    if (a.force_on || a.shared_force_on || a.concurrent_read || a.cond_graph) return false;
    if (a.floor_on != a.shared_floor_on) return false;
    if (!a.same_geometry_and_k) return false;
    if (a.device != a.shared_device) return false;
    if (a.max_t <= 0 || a.max_t > a.shared_max_t) return false;
    if (a.window != a.shared_window) return false;
    if (a.cap <= 0 || a.cap != a.shared_cap) return false;
    if (a.arena_bytes == 0 || a.arena_bytes != a.shared_arena_bytes) return false;
    return true;
}

/// Width (columns) of `head_logits_` buffer: when slim is on and a draft-vocab subset is active (`0 < n_dvocab < n_vocab`),
/// sizes to `n_dvocab`; otherwise keeps full `n_vocab`.
inline int64_t mtp_slim_head_logits_cols(bool slim, int64_t n_vocab, int64_t n_dvocab) {
    if (n_vocab <= 0) return 0;
    if (slim && n_dvocab > 0 && n_dvocab < n_vocab) return n_dvocab;
    return n_vocab;
}

/// Preconditions for a batch slot drafter to borrow `shared->head_logits_`.
inline bool mtp_slim_can_share_head_logits(bool slim, bool has_shared, bool owns_arena, int device, int shared_device,
                                           int max_t, int shared_max_t, int64_t want_cols, int64_t shared_cols,
                                           bool shared_logits_nonnull) {
    if (!slim || !has_shared || owns_arena || !shared_logits_nonnull) return false;
    if (device != shared_device) return false;
    if (max_t <= 0 || max_t > shared_max_t) return false;
    if (want_cols <= 0 || want_cols > shared_cols) return false;
    return true;
}

/// Draft-logits byte reservation reported by `MtpDrafter::bind_bytes` (before `bind()` runs).
inline uint64_t mtp_slim_bind_logits_bytes(bool slim, bool owns_arena, int max_t, int64_t n_vocab, int64_t dvocab_n) {
    if (max_t <= 0 || n_vocab <= 0) return 0;
    if (!slim) return (uint64_t) max_t * (uint64_t) n_vocab * sizeof(float);
    if (!owns_arena) return 0;   // slim slot drafter borrows shared->head_logits_
    const int64_t cols = mtp_slim_head_logits_cols(true, n_vocab, dvocab_n);
    return (uint64_t) max_t * (uint64_t) cols * sizeof(float);
}

/// Preconditions for sharing a single `slot_mtp_rows` staging buffer across batch slots in `generate.cpp`.
inline bool mtp_slim_can_share_slot_rows(bool slim, bool piped_mtp, bool concurrent_read) {
    return slim && !piped_mtp && !concurrent_read;
}

}  // namespace strata::core
