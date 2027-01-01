// engine/include/strata/program/batch_window_planner.hpp
// Opt-in decoupled batch-vs-window planner, canonical epoch window partitioner,
// and T=17..32 fused-verify controls (STRATA_BATCH_WINDOW_PLANNER, STRATA_BATCH_WINDOW_CAP).
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "strata/program/build_policy_defaults.hpp"
#include "strata/program/runtime_config.hpp"
#include "strata/scheduler/admission.hpp"
namespace strata::program::batch_window_planner {

inline constexpr int kMaxPlannerSlots = 64;
inline constexpr int kMinExplicitWindowCap = 8;

/// Strict fail-closed parser for STRATA_BATCH_WINDOW_PLANNER:
///   unset / "" / "0" -> 0 (default OFF, 100% byte-identical stock)
///   "1"              -> 1 (ON, 0-ULP, decoupled slots, canonical epoch
///                          partitioner, T=17..32 fused QSA/Q8_0 verify, declines auto
///                          reduced-precision w64 TC unless explicitly requested)
///   "2"              -> 2 (ON, same planner + T=17..32 fused verify while
///                          allowing stock sm_120 reduced-precision sh_w64_tc / moe_w64_tc_kq)
///   anything else    -> 0 (fail-closed reject)
inline constexpr int parse_planner_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return 0;
    if (raw[0] == '1' && raw[1] == '\0') return 1;
    if (raw[0] == '2' && raw[1] == '\0') return 2;
    return 0;
}

/// Strict fail-closed parser for STRATA_BATCH_WINDOW_CAP:
///   unset / "" / "0" -> 0 (auto: full verify_max_t)
///   positive integer -> clamped to [min(8, verify_max_t), verify_max_t]
///   negative / non-digit / trailing junk / overflow -> 0 (auto)
inline constexpr int parse_window_cap(const char* raw, int verify_max_t) noexcept {
    if (verify_max_t <= 0 || raw == nullptr || raw[0] == '\0') return 0;
    int64_t val = 0;
    for (int i = 0; raw[i] != '\0'; ++i) {
        const char ch = raw[i];
        if (ch < '0' || ch > '9') return 0;
        val = val * 10 + int64_t(ch - '0');
        if (val > 1000000) return 0;
    }
    if (val <= 0) return 0;
    const int lo = (verify_max_t < kMinExplicitWindowCap) ? verify_max_t : kMinExplicitWindowCap;
    const int clamped_hi = (val > int64_t(verify_max_t)) ? verify_max_t : int(val);
    return (clamped_hi < lo) ? lo : clamped_hi;
}

/// Stateless resolver for STRATA_BATCH_WINDOW_PLANNER with explicit caller default_mode
/// (0..2; invalid defaults fail closed to 0). Explicit env values always override default_mode.
inline constexpr int resolve_planner_mode(const char* raw, int default_mode = 0) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return (default_mode >= 0 && default_mode <= 2) ? default_mode : 0;
    }
    return parse_planner_mode(raw);
}

/// Stateless resolver for STRATA_BATCH_WINDOW_CAP given an already-resolved planner mode.
inline constexpr int resolve_window_cap(const char* raw, int verify_max_t, int mode) noexcept {
    if (mode <= 0) return 0;
    return parse_window_cap(raw, verify_max_t);
}

/// Reads STRATA_BATCH_WINDOW_PLANNER directly from a RuntimeConfig snapshot.
inline int planner_mode(const RuntimeConfig& cfg,
                        int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    return resolve_planner_mode(cfg.get("STRATA_BATCH_WINDOW_PLANNER"), default_mode);
}

/// Reads STRATA_BATCH_WINDOW_CAP directly from a RuntimeConfig snapshot.
inline int configured_window_cap(const RuntimeConfig& cfg, int verify_max_t,
                                 int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    return resolve_window_cap(cfg.get("STRATA_BATCH_WINDOW_CAP"), verify_max_t,
                              planner_mode(cfg, default_mode));
}

/// Lease-aware lookup of STRATA_BATCH_WINDOW_PLANNER with a lock-free atomic epoch
/// fast path (zero mutex or map lookup on per-layer GPU dispatch hot paths).
inline int planner_mode(int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    const std::uint64_t ep = RuntimeConfig::epoch();
    thread_local std::uint64_t cached_ep = 0;
    thread_local int cached_default = -1;
    thread_local int cached_mode = 0;
    if (cached_ep == ep && cached_default == default_mode) {
        return cached_mode;
    }
    cached_mode = resolve_planner_mode(RuntimeConfig::value("STRATA_BATCH_WINDOW_PLANNER"), default_mode);
    cached_default = default_mode;
    cached_ep = ep;
    return cached_mode;
}

inline bool planner_enabled(int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    return planner_mode(default_mode) > 0;
}

/// Mode 1 prevents automatic reduced-precision w64 TC dispatch at T=24..32.
inline bool planner_strict_0ulp(int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    return planner_mode(default_mode) == 1;
}

/// Lease-aware lookup of STRATA_BATCH_WINDOW_CAP with lock-free atomic epoch caching (0 when planner OFF).
inline int configured_window_cap(int verify_max_t,
                                 int default_mode = kBuildPolicyDefaults.default_planner_mode) noexcept {
    const int mode = planner_mode(default_mode);
    if (mode <= 0) return 0;
    const std::uint64_t ep = RuntimeConfig::epoch();
    thread_local std::uint64_t cached_ep = 0;
    thread_local int cached_max_t = -1;
    thread_local int cached_mode = -1;
    thread_local int cached_cap = 0;
    if (cached_ep == ep && cached_max_t == verify_max_t && cached_mode == mode) {
        return cached_cap;
    }
    cached_cap = resolve_window_cap(RuntimeConfig::value("STRATA_BATCH_WINDOW_CAP"), verify_max_t, mode);
    cached_max_t = verify_max_t;
    cached_mode = mode;
    cached_ep = ep;
    return cached_cap;
}

/// Effective per-window row ceiling in [min(8, verify_max_t), verify_max_t].
inline constexpr int effective_window_cap(int verify_max_t, int explicit_cap) noexcept {
    return scheduler::WindowBudget{verify_max_t,explicit_cap}.limit();
}

/// Decouples --batch slot count (up to max_batch_slots = 64) from verify_max_t on single-stage
/// runs when the planner is enabled; preserves stock verify_max_t clamping when OFF or pipelined.
inline constexpr int decoupled_max_slots(int requested_batch, int verify_max_t, int max_batch_slots,
                                         bool single_stage, bool planner_on) noexcept {
    if (requested_batch <= 0) return 0;
    if (planner_on && single_stage) {
        const int lim = (max_batch_slots < kMaxPlannerSlots) ? max_batch_slots : kMaxPlannerSlots;
        return (requested_batch < lim) ? requested_batch : lim;
    }
    return (requested_batch < verify_max_t) ? requested_batch : verify_max_t;
}

/// Right-sizes Verifier::init(max_t) & penalty-history allocation when planner is enabled:
///   - B=1 solo (batch_slots <= 0): returns spec (+0 B VRAM vs stock)
///   - B=8+MTP on MAX_T=32 build: returns 16 (+0 B extra arena vs MAX_T=16 build!)
///   - B=16+MTP on MAX_T=32 build with cap=32: returns 32 (single-window fused verify)
///   - B=16+MTP on MAX_T=32 build with cap=16: returns 16 (2x16 epoch-partitioned ablation)
inline constexpr int verifier_window_max_t(int spec, int batch_slots, bool batch_mtp, bool batch_df2,
                                           int verify_max_t, int explicit_cap) noexcept {
    const int safe_spec = (spec > 1) ? spec : 1;
    if (batch_slots <= 0 || verify_max_t <= 0) return safe_spec;
    const int win_cap = effective_window_cap(verify_max_t, explicit_cap);
    int need = win_cap;
    if (!batch_df2) {
        const int64_t rows = batch_mtp ? (int64_t(batch_slots) * 2) : int64_t(batch_slots);
        need = (rows > int64_t(win_cap)) ? win_cap : int(rows);
    }
    return (safe_spec > need) ? safe_spec : need;
}

/// Whether reduced-precision w64 TC kernels (sh_w64_tc at T>=24, moe_w64_tc_kq at T>=32)
/// may auto-dispatch when their own env var is unset (explicit_env_want < 0).
/// Explicit user overrides (explicit_env_want >= 0) always win.
inline constexpr bool allow_tier2_w64_tc(int explicit_env_want, int mode) noexcept {
    if (explicit_env_want > 0) return true;
    if (explicit_env_want == 0) return false;
    return mode != 1;
}

/// Whether non-0-ULP dense_i8_tc decode kernels (dense_i8_tc_mmvq / dense_i8_tc_q8_multi_mmvq,
/// default ON on sm_75+ at T>=9) may auto-dispatch when STRATA_DENSE_I8_TC is unset
/// (explicit_env_want < 0). In 0-ULP mode (mode == 1), auto dense_i8_tc is
/// declined so q8_tc_exact_w32 (T=17..32) and exact T<=16 paths are never shadowed; stock
/// (mode == 0), mode 2, and explicit STRATA_DENSE_I8_TC overrides stay unchanged.
inline constexpr bool allow_dense_i8_tc_decode(int explicit_env_want, int mode) noexcept {
    if (explicit_env_want > 0) return true;
    if (explicit_env_want == 0) return false;
    return mode != 1;
}

/// Maximum batch slot count eligible for fixed_graph dummy-row padding.
/// Stock (planner_on == false): verify_max_t (unchanged).
/// Planner ON: min(win_cap, ver_max_t), preventing fixed_graph from overwriting S = bs.size() > ver.max_t_
/// when STRATA_BATCH_WINDOW_CAP < kVerifyMaxT (e.g. CAP=16 on MAX_T=32 with plain --batch 32).
inline constexpr int fixed_graph_max_slots(bool planner_on, int verify_max_t,
                                           int win_cap, int ver_max_t) noexcept {
    if (!planner_on) return verify_max_t;
    const int eff = (win_cap < ver_max_t) ? win_cap : ver_max_t;
    return (eff > 0) ? eff : 0;
}

/// Whether QSA grouped append (QsaIndexerAppendGroups / KvAppendQ8Groups, 16 slot groups max)
/// may enter the slot-run loop for a window of n_rows rows.
/// Caller MUST still check groups.ng < max_groups inside the slot-run loop before indexing.
inline constexpr bool qsa_append_groups_allowed(int n_rows, int max_groups, bool planner_on) noexcept {
    if (n_rows <= 0 || max_groups <= 0) return false;
    return (n_rows <= max_groups) || planner_on;
}

/// Whether batch QSA should take the stream_opt (qsa_block_scores_slot_groups + qsa_decode_attn_slots)
/// path so T=17..32 avoids falling back to 4x8-row chunked launches.
inline constexpr bool qsa_stream_opt_wanted(bool env_stream_opt, int n_rows, int attn_rows_max,
                                            bool planner_on) noexcept {
    if (n_rows <= 0) return false;
    return env_stream_opt || (planner_on && n_rows > attn_rows_max);
}

/// Whether qsa_decode_attn_slots / verify fallback should widen slot-batch group size to 64
/// (QsaAttnSlotPtrs64) instead of chunking into 8-row legacy launches.
inline constexpr bool qsa_attn_batch64_wanted(bool env_batch64, bool planner_on) noexcept {
    return env_batch64 || planner_on;
}

/// Canonical Epoch-Aligned Non-Wrapping Window Plan.
struct EpochWindowPlan {
    int count = 0;                       ///< selected active slots (A)
    int total_rows = 0;                  ///< packed rows (S <= win_cap)
    int slots[kMaxPlannerSlots] = {};    ///< selected slot indices (strictly ascending)
    int rows[kMaxPlannerSlots] = {};     ///< rows per selected slot (1 + extra)
    std::size_t next_cursor = 0;         ///< epoch cursor for next window
    bool full_fit = false;               ///< true iff all active slots fit in one window
    bool epoch_done = false;             ///< true iff this window finished the current epoch
};

/// Packs active slots into a verify window of at most `win_cap` rows:
///   1. Full-fit (both writer and row budgets fit): always packs ALL active slots in canonical
///      ascending slot-ID order and resets next_cursor = 0 (1 unique CUDA graph per active set).
///   2. Multi-window (either budget exceeded): packs strictly ascending active slots from
///      `cursor` WITHOUT wrapping past n_slots-1 within a window. When the tail of the epoch is
///      reached, next_cursor resets to 0. Eliminates cyclic-rotation graph thrashing (e.g. 2
///      graphs instead of 15 for 15 active MTP slots on win_cap=16) with 100% fairness and 0-ULP.
inline EpochWindowPlan plan_epoch_window(const bool* active, const int* slot_rows, int n_slots,
                                         int win_cap, std::size_t cursor, int max_writers = kMaxPlannerSlots) noexcept {
    EpochWindowPlan plan{};
    if (active == nullptr || slot_rows == nullptr || n_slots <= 0 || win_cap <= 0 || max_writers <= 0) {
        plan.epoch_done = true;
        return plan;
    }
    const int n = (n_slots < kMaxPlannerSlots) ? n_slots : kMaxPlannerSlots;

    int active_count = 0;
    int64_t total_active_rows = 0;
    for (int b = 0; b < n; ++b) {
        if (!active[b]) continue;
        const int r = (slot_rows[b] > 0) ? slot_rows[b] : 1;
        total_active_rows += int64_t(r);
        ++active_count;
    }
    if (active_count == 0) {
        plan.full_fit = true;
        plan.epoch_done = true;
        plan.next_cursor = 0;
        return plan;
    }

    // Case 1: every active slot fits in one window -> canonical ascending slot order, 1 graph!
    if (active_count <= max_writers && total_active_rows <= int64_t(win_cap)) {
        for (int b = 0; b < n; ++b) {
            if (!active[b]) continue;
            const int r = (slot_rows[b] > 0) ? slot_rows[b] : 1;
            plan.slots[plan.count] = b;
            plan.rows[plan.count] = r;
            plan.total_rows += r;
            ++plan.count;
        }
        plan.full_fit = true;
        plan.epoch_done = true;
        plan.next_cursor = 0;
        return plan;
    }

    // Case 2: multi-window epoch partition -> walk strictly ascending from cursor, no wrap.
    int start = (cursor < std::size_t(n)) ? int(cursor) : 0;
    bool any_from_start = false;
    for (int b = start; b < n; ++b) {
        if (active[b]) {
            any_from_start = true;
            break;
        }
    }
    if (!any_from_start) start = 0;

    int next_unpacked = -1;
    for (int b = start; b < n; ++b) {
        if (!active[b]) continue;
        int r = (slot_rows[b] > 0) ? slot_rows[b] : 1;
        if (plan.count == 0 && r > win_cap) r = win_cap;
        if (plan.count >= max_writers || r > win_cap - plan.total_rows) {
            next_unpacked = b;
            break;
        }
        plan.slots[plan.count] = b;
        plan.rows[plan.count] = r;
        plan.total_rows += r;
        ++plan.count;
    }

    if (next_unpacked >= 0) {
        plan.next_cursor = std::size_t(next_unpacked);
        plan.epoch_done = false;
    } else {
        plan.next_cursor = 0;
        plan.epoch_done = true;
    }
    return plan;
}

}  // namespace strata::program::batch_window_planner

#pragma pop_macro("max")
#pragma pop_macro("min")
