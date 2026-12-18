// include/strata/core/swarm_mtp.hpp - SWARM-MTP: direct D2D/CoW MTP slot admission & cross-slot prefix cascade attention.
//
// Strictly default-OFF opt-in knobs (unset / 0 => 100% byte-identical stock behavior):
//   * STRATA_MTP_DIRECT_ADMIT=1    : copy slot_mtp[b] K/V directly D2D (or O(1) CoW when shared) via
//                                    conversation_kv_copy instead of round-tripping through pageable host RAM.
//   * STRATA_MTP_PREFIX_CASCADE=1  : back solo mtp + all slot_mtp[b] with a shared 1-layer SharedKvArena (CoW prefix
//                                    sharing) AND run cross-slot prefix cascade attention in MtpDrafter::draft_slots
//                                    so shared prefix K/V pages are read once across grouped batch slots (0-ULP Track A).
//   * STRATA_MTP_SHARED_KV_CELLS=N : optional pooled cell capacity for the 1-layer MTP SharedKvArena (0 = auto).
//
// Header-only standard C++17 (no CUDA/HIP/SYCL/Metal types, no <windows.h> min/max macro hazards).
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace swarm_mtp_detail {

inline int64_t min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
inline int64_t max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
inline int min_i32(int a, int b) { return a < b ? a : b; }

}  // namespace swarm_mtp_detail

inline bool mtp_direct_admit_env() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_DIRECT_ADMIT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
#endif
}

inline bool mtp_prefix_cascade_env() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_PREFIX_CASCADE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
#endif
}

inline int64_t mtp_shared_kv_cells_env() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return 0;
#else
    static const int64_t n = [] {
        const char* v = std::getenv("STRATA_MTP_SHARED_KV_CELLS");
        return (v != nullptr && v[0] != '\0') ? (int64_t) std::atoll(v) : (int64_t) 0;
    }();
    return n > 0 ? n : (int64_t) 0;
#endif
}

/// Compute pooled cell capacity for the 1-layer MTP SharedKvArena.
/// Matches `target_shared_cells` when SWARM-KV (STRATA_SHARED_KV_POOL=1) is active so MTP and target have 1:1
/// page-budget parity; honors explicit `mtp_env_cells` when > 0; otherwise 3x max_cells for <= 16K contexts (fits
/// independent short batches cleanly) and 2x max_cells for >= 32K contexts, always clamped to [max_cells, (batch+1)*max_cells].
inline int64_t mtp_shared_kv_pool_cells(int64_t max_cells, int batch,
                                        int64_t mtp_env_cells,
                                        int64_t target_shared_cells) {
    if (max_cells <= 0 || batch < 2) return 0;
    const int64_t upper = (int64_t) (batch + 1) * max_cells;
    int64_t cells = 0;
    if (mtp_env_cells > 0) {
        cells = swarm_mtp_detail::max_i64(mtp_env_cells, max_cells);
    } else if (target_shared_cells > 0) {
        cells = swarm_mtp_detail::max_i64(target_shared_cells, max_cells);
    } else {
        const int64_t mult = (max_cells <= 16384) ? 3 : 2;
        cells = max_cells * mult;
    }
    return swarm_mtp_detail::min_i64(cells, upper);
}

/// Format & bounds metadata extracted from two QsaState objects to check direct D2D/CoW MTP admission eligibility.
struct MtpAdmitStateMeta {
    int kv_mode = 0;
    bool kv_int8 = false;
    bool kv_q4 = false;
    bool kv_rot = false;
    bool kv_hybrid = false;
    int64_t max_cells = 0;
    const void* shared_arena = nullptr;
};

/// True when `conversation_kv_copy(from, to, ...)` is strictly layout- and format-compatible for direct MTP slot
/// admission / return. False triggers clean fallback to the stock host-image save/restore path.
inline bool mtp_direct_admit_eligible(const MtpAdmitStateMeta& from, const MtpAdmitStateMeta& to, int64_t upto) {
    if (upto < 0 || upto > from.max_cells || upto > to.max_cells) return false;
    if (from.kv_hybrid || to.kv_hybrid) return false;
    if (from.kv_mode < 0 || from.kv_mode > 2 || to.kv_mode < 0 || to.kv_mode > 2) return false;
    if (from.kv_int8 != to.kv_int8 || from.kv_q4 != to.kv_q4 || from.kv_rot != to.kv_rot) return false;
    // Shared CoW copy requires both sides on the same arena; private direct copy requires neither side shared.
    if ((from.shared_arena != nullptr) != (to.shared_arena != nullptr)) return false;
    if (from.shared_arena != nullptr && from.shared_arena != to.shared_arena) return false;
    return true;
}

/// Return the largest cell count `<= upto_cells` whose logical pages `[0, ceil(res / page_size))` are ALL mapped
/// (`host_page_table[p] >= 0`). Safely handles MTP's trailing-unwritten-token gap (e.g. `n % page_size == 1` at
/// admission before `draft_first`, or 1-2 trailing finish tokens not drafted) while detecting interior holes.
inline int64_t mtp_shared_kv_mapped_prefix_cells(const int32_t* host_page_table, int64_t max_pages,
                                                 int64_t page_size, int64_t upto_cells) {
    if (host_page_table == nullptr || max_pages <= 0 || page_size <= 0 || upto_cells <= 0) return 0;
    const int64_t want_pages = (upto_cells + page_size - 1) / page_size;
    const int64_t lim = swarm_mtp_detail::min_i64(want_pages, max_pages);
    int64_t mapped_pages = 0;
    while (mapped_pages < lim && host_page_table[mapped_pages] >= 0) ++mapped_pages;
    const int64_t mapped_cells = mapped_pages * page_size;
    return swarm_mtp_detail::min_i64(upto_cells, mapped_cells);
}

/// Number of scratch slots to use for cross-slot prefix cascade attention.
/// Reuses `bm_attn_scratch_` (`max_t` slots, 0 B extra VRAM) when already allocated; otherwise picks the largest
/// slot group in [2, min(max_t, 4)] fitting inside `max_scratch_bytes` (default 64 MiB -> 4 slots = 32.25 MiB at 32K).
inline int mtp_cascade_scratch_slots(int max_t, int64_t attn_scratch_floats, bool has_attn_slots,
                                     uint64_t max_scratch_bytes = 64ull * 1024ull * 1024ull) {
    if (max_t < 2 || attn_scratch_floats <= 0) return 0;
    const int capped_t = swarm_mtp_detail::min_i32(max_t, strata::kernels::kQsaCascadeMaxSlots);
    if (has_attn_slots) return capped_t;
    const uint64_t per_slot_bytes = (uint64_t) attn_scratch_floats * sizeof(float);
    if (per_slot_bytes == 0 || per_slot_bytes > max_scratch_bytes) return 0;
    const int fit = (int) (max_scratch_bytes / per_slot_bytes);
    const int target = swarm_mtp_detail::min_i32(capped_t, 4);
    const int chosen = swarm_mtp_detail::min_i32(target, fit);
    return chosen >= 2 ? chosen : 0;
}

/// Host-side view of one batch slot's shared KV page table and current write cell for cascade planning.
struct QsaCascadeSlotView {
    const void* arena = nullptr;
    const int32_t* host_page_table = nullptr;
    int64_t max_pages = 0;
    int64_t cell = -1;
};

/// Build a sound, CUDA-graph-ready `QsaCascadeDesc` for `n_slots` batch slots in `MtpDrafter::draft_slots`.
///
/// Guarantees:
///  * Returns false (`out.active == 0`) unless ALL `n_slots >= 2` slots share the same `SharedKvArena`, have valid
///    `host_page_table` pointers, have identical sliding-window starts (`win_start[t] == win_start[0]`), and share
///    at least `min_shared_chunks` (>= 4 -> >= 256 cells) contiguous aligned 64-cell chunks whose physical page IDs
///    `host_page_table[cell / page_size]` are non-negative and identical across all `n_slots` slots.
///  * Because `win_start[t] == shared_lo` for every slot (`left_len[t] == 0` unconditionally), every slot's window
///    `[shared_lo, cell_t]` is partitioned disjointly into `[shared_lo, shared_hi) U [shared_hi, cell_t + 1)` with
///    every 64-cell chunk covering the exact same 64 cells in the exact same order as stock `qsa_decode_attn_slots`
///    (strict Track-A 0-ULP bit-for-bit identical across all `window == 0`, `cell < window`, equal-pos `window > 0`,
///    and clean `active == 0` fallback when drifted `window > 0` shifts any slot's window start).
inline bool mtp_build_cascade_desc(const QsaCascadeSlotView* slots, int n_slots,
                                   int64_t window, int64_t page_size,
                                   int min_shared_chunks,
                                   strata::kernels::QsaCascadeDesc& out) {
    std::memset(&out, 0, sizeof(out));
    constexpr int64_t kChunk = 64;
    if (slots == nullptr || n_slots < 2 || n_slots > strata::kernels::kQsaCascadeMaxSlots ||
        page_size <= 0 || min_shared_chunks < 1) {
        return false;
    }
    const void* const arena0 = slots[0].arena;
    if (arena0 == nullptr) return false;

    int64_t shared_lo = 0;
    int64_t min_end = 0;
    int64_t min_max_pages = 0;
    int64_t win_starts[strata::kernels::kQsaCascadeMaxSlots] = {};

    for (int t = 0; t < n_slots; ++t) {
        if (slots[t].arena != arena0 || slots[t].host_page_table == nullptr ||
            slots[t].max_pages <= 0 || slots[t].cell < 0) {
            return false;
        }
        const int64_t end_c = slots[t].cell + 1;
        const int64_t ws = (window > 0 && end_c > window) ? (end_c - window) : 0;
        win_starts[t] = ws;
        if (t == 0) {
            shared_lo = ws;
            min_end = end_c;
            min_max_pages = slots[t].max_pages;
        } else {
            // Unconditional Track-A 0-ULP: require matching window starts (left_len[t] == 0).
            if (ws != shared_lo) return false;
            if (end_c < min_end) min_end = end_c;
            if (slots[t].max_pages < min_max_pages) min_max_pages = slots[t].max_pages;
        }
    }

    if (min_end - shared_lo < (int64_t) min_shared_chunks * kChunk) return false;

    const int64_t p_lo = shared_lo / page_size;
    const int64_t p_need_end = (min_end + page_size - 1) / page_size;
    const int64_t p_limit = swarm_mtp_detail::min_i64(p_need_end, min_max_pages);
    if (p_lo >= p_limit) return false;

    const int32_t* const pt0 = slots[0].host_page_table;
    int64_t p_end = p_lo;
    for (; p_end < p_limit; ++p_end) {
        const int32_t phys = pt0[p_end];
        if (phys < 0) break;
        bool all_eq = true;
        for (int t = 1; t < n_slots; ++t) {
            if (slots[t].host_page_table[p_end] != phys) {
                all_eq = false;
                break;
            }
        }
        if (!all_eq) break;
    }

    const int64_t common_hi = swarm_mtp_detail::min_i64(p_end * page_size, min_end);
    if (common_hi <= shared_lo) return false;
    const int64_t n_shared_chunks = (common_hi - shared_lo) / kChunk;
    if (n_shared_chunks < (int64_t) min_shared_chunks) return false;
    const int64_t shared_hi = shared_lo + n_shared_chunks * kChunk;
    if (shared_hi > INT32_MAX || shared_lo > INT32_MAX) return false;

    out.active = 1;
    out.shared_lo = (int32_t) shared_lo;
    out.shared_hi = (int32_t) shared_hi;
    out.n_shared_chunks = (int32_t) n_shared_chunks;
    out.window = window > 0 ? (int32_t) window : 0;
    for (int t = 0; t < n_slots; ++t) {
        out.win_start[t] = (int32_t) win_starts[t];
        out.left_len[t] = (int32_t) (shared_lo - win_starts[t]);
    }
    return true;
}

}  // namespace strata::core
