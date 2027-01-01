// include/strata/program/kve3_auto.hpp - opt-in joint KV-vs-expert residency optimizer (STRATA_KV_EXPERT_BALANCE=1).
//
// Default OFF (0 / unset): 100% byte-identical stock behavior.
// When enabled (exact "1") on a single discrete GPU in --serve --batch >= 2 --expert-cache auto mode:
//   1. Enforces a batched stream_opt-safe minimum KV resident floor (>= max(8192, align_up(ntok * max_pages_per_q * page_size)))
//      so --batch-mtp / DFlash2 never silently falls out of batched QSA KV streaming at --kv-resident 4096 (1024 < 1028 slots).
//   2. When --kv-resident is unset (0) and full-KV residency would strand experts out of VRAM (< total_experts),
//      selects the largest resident KV window (>= floor, < max_context) that fits 100% of experts in VRAM (AR=1)
//      while verifying host pinned RAM holds the full UVA KV copy plus reserve margin. If no window reaches 100%
//      (e.g. 16/24 GB cards at 128K), selects the minimum safe window when it recovers a meaningful expert cliff.
// Header-only, no CUDA dependency: tests/core/kve3_auto_test.cpp.
#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/program/build_policy_defaults.hpp"
#include "strata/program/runtime_config.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>

namespace strata::program::kve3_auto {

/// Strict opt-in parser: activates only on exact "1".
inline bool parse_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool enabled() noexcept {
    return parse_env(RuntimeConfig::value("STRATA_KV_EXPERT_BALANCE"));
}

inline uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    const uint64_t hi = (std::numeric_limits<uint64_t>::max)();
    return a > hi - b ? hi : a + b;
}

inline uint64_t saturating_mul(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    const uint64_t hi = (std::numeric_limits<uint64_t>::max)();
    return a > hi / b ? hi : a * b;
}

inline int64_t signed_vram_avail(uint64_t free_b, uint64_t kv_b, uint64_t fixed_b) noexcept {
    const uint64_t used = saturating_add(kv_b, fixed_b);
    const uint64_t i64_max = (uint64_t) (std::numeric_limits<int64_t>::max)();
    if (free_b >= used) {
        const uint64_t diff = free_b - used;
        return (int64_t) (diff > i64_max ? i64_max : diff);
    }
    const uint64_t deficit = used - free_b;
    return -(int64_t) (deficit > i64_max ? i64_max : deficit);
}

/// Exact minimum resident KV cells per QSA layer required so Verifier's batched QSA stream_opt
/// (verify.cpp: min_slots = max(ntok * max_pages_per_q, 1024)) stays active without falling back
/// to serial per-slot launches, plus >= 8192 cells (2x CLOCK headroom) under --batch-mtp / multi-row slot drafts.
inline int64_t min_stream_opt_cells(bool batch_mtp, int ntok_per_slot,
                                    int64_t selection_cap, int64_t page_size) noexcept {
    const int64_t ps = page_size > 0 ? page_size : 4;
    const int64_t cap = selection_cap > 0 ? selection_cap : 2051;
    const uint64_t ps_u = (uint64_t) ps;
    const uint64_t cap_u = (uint64_t) cap;
    const uint64_t max_pages_per_q = saturating_add((cap_u / ps_u) + (cap_u % ps_u != 0 ? 1ull : 0ull), 1ull);
    const bool multi_tok = batch_mtp || ntok_per_slot >= 2;
    const int eff_ntok = multi_tok ? (std::max)(2, (std::min)(ntok_per_slot, 8)) : 1;
    const uint64_t prod_slots = saturating_mul((uint64_t) eff_ntok, max_pages_per_q);
    const uint64_t min_slots = prod_slots > 1024ull ? prod_slots : 1024ull;
    const uint64_t raw_cells_u = saturating_mul(min_slots, ps_u);
    const uint64_t i64_max = (uint64_t) (std::numeric_limits<int64_t>::max)();
    const int64_t raw_cells = (int64_t) (raw_cells_u > i64_max ? i64_max : raw_cells_u);
    const int64_t floor_cells = multi_tok ? 8192 : 4096;
    return (std::max)(floor_cells, raw_cells);
}

/// Lifts an explicit --kv-resident value that would silently break batched QSA stream_opt
/// (e.g. 4096 under --batch-mtp) when STRATA_KV_EXPERT_BALANCE=1. Returns asked_cells untouched when OFF.
inline int64_t clamp_explicit_kv_resident(bool balance_on, int64_t asked_cells, int64_t max_context,
                                          bool batch_mtp, int ntok_per_slot,
                                          int64_t selection_cap, int64_t page_size) noexcept {
    if (!balance_on || asked_cells <= 0 || max_context <= 0) return asked_cells;
    const int64_t floor_cells = min_stream_opt_cells(batch_mtp, ntok_per_slot, selection_cap, page_size);
    if (asked_cells < floor_cells && floor_cells < max_context) return floor_cells;
    return asked_cells;
}

/// Exact KV pool bytes per cell per QSA layer (matches layer.cpp kv_pool_bytes).
inline uint64_t kv_bytes_per_cell_per_layer(int64_t n_head_kv, int64_t head_dim,
                                            bool kv_q4, bool kv_hybrid, bool kv_int8) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0;
    const uint64_t nh = (uint64_t) n_head_kv;
    const uint64_t hd = (uint64_t) head_dim;
    if (kv_hybrid) {
        // K8V4: INT8 K (codes + group-64 fp16 scales) + Q4_0 V (18 B per 32 elems)
        return nh * hd + nh * (hd / 64ull) * 2ull + nh * (hd / 32ull) * 18ull;
    }
    if (kv_q4) {
        return nh * (hd / 32ull) * 18ull * 2ull;
    }
    if (kv_int8) {
        // INT8 K+V: 2 bytes codes + group-64 fp16 scales for both K and V
        return nh * hd * 2ull + nh * (hd / 64ull) * 4ull;
    }
    // FP16 K+V
    return nh * hd * 4ull;
}

/// Exact host pinned RAM needed per session for a full kv_mode=1 UVA KV copy across n_qsa_layers.
inline uint64_t host_kv_bytes_per_session(int64_t n_qsa_layers, int64_t max_context,
                                          int64_t page_size, uint64_t bytes_per_cell_per_layer) noexcept {
    if (n_qsa_layers <= 0 || max_context <= 0 || bytes_per_cell_per_layer == 0) return 0;
    const int64_t ps = page_size > 0 ? page_size : 4;
    const uint64_t ps_u = (uint64_t) ps;
    const uint64_t ctx_u = (uint64_t) max_context;
    const uint64_t pages = (ctx_u / ps_u) + (ctx_u % ps_u != 0 ? 1ull : 0ull);
    const uint64_t cells = saturating_mul(pages, ps_u);
    const uint64_t per_layer = saturating_add(saturating_mul(cells, bytes_per_cell_per_layer), 64ull);
    return saturating_mul((uint64_t) n_qsa_layers, per_layer);
}

struct Kve3PlanInput {
    bool balance_on = false;
    bool is_metal = false;
    bool single_gpu = false;
    bool serve = false;
    bool split_same = false;
    bool auto_cache = false;
    bool kv_grow_on = false;
    bool vram_elastic = false;
    bool allow_vram_elastic_balance = kBuildPolicyDefaults.allow_vram_elastic_balance; ///< Typed opt-in allowing balance alongside --vram-elastic
    int batch = 0;
    int n_kv_sessions = 0;       ///< Number of full-KV sessions allocated (1 + batch stock; batch with direct-slot)
    bool batch_mtp = false;
    int ntok_per_slot = 1;       ///< Max rows per slot per batched verify window (2 for --batch-mtp; up to 8 for DFlash2/wide)
    int64_t asked_kv_resident = 0;
    int64_t max_context = 0;
    int64_t selection_cap = 2051;
    int64_t page_size = 4;
    int64_t n_qsa_layers = 0;
    uint64_t free_vram_before_sessions = 0;
    uint64_t non_session_fixed_vram = 0;
    uint64_t experts_all_bytes = 0;
    uint64_t avg_expert_blob = 0;
    int64_t total_experts = 0;
    bool host_mem_known = false;
    uint64_t avail_host_ram = 0;
    uint64_t kv_host_bytes_per_session = 0;
    uint64_t later_host_bytes = 0;
    uint64_t host_ram_reserve_bytes = 8ull << 30;
    int64_t min_partial_gain_slots = 256;
};

struct Kve3PlanResult {
    int64_t chosen_kv_resident = 0;
    bool lifted_explicit = false;
    bool auto_enabled = false;
    bool hits_all_resident = false;
    int64_t full_kv_expert_slots = 0;
    int64_t chosen_expert_slots = 0;
    uint64_t vram_saved_bytes = 0;
    uint64_t host_kv_needed_bytes = 0;
    const char* reason = "off";
};

inline int64_t estimate_expert_slots(int64_t avail_vram_bytes, uint64_t avg_blob, int64_t total_experts) noexcept {
    if (avail_vram_bytes <= 0 || avg_blob == 0 || total_experts <= 0) return 0;
    const uint64_t s = (uint64_t) avail_vram_bytes / avg_blob;
    return s >= (uint64_t) total_experts ? total_experts : (int64_t) s;
}

/// Evaluates the joint KV-vs-expert residency tradeoff over descending candidate windows.
/// `session_bytes_fn(int64_t kv_res_cells)` returns exact single-session VRAM bytes for candidate `kv_res_cells`
/// (0 = fully resident). Pure and side-effect-free on CPU.
template <typename SessionBytesFn>
inline Kve3PlanResult plan_kv_expert_balance(const Kve3PlanInput& in, SessionBytesFn&& session_bytes_fn) {
    Kve3PlanResult r{};
    r.chosen_kv_resident = in.asked_kv_resident;
    if (!in.balance_on) {
        r.reason = "off";
        return r;
    }
    // Single-GPU --serve --batch >= 2 guard applies BEFORE explicit --kv-resident lift so
    // multi-GPU layer_split spill-walks (4096), non-serve runs, split_same, Metal, and solo runs
    // are never mutated.
    if (in.is_metal || !in.single_gpu || !in.serve || in.split_same || in.batch < 2) {
        r.reason = "ineligible";
        return r;
    }
    if (in.asked_kv_resident > 0) {
        const int64_t lifted = clamp_explicit_kv_resident(
            true, in.asked_kv_resident, in.max_context,
            in.batch_mtp, in.ntok_per_slot, in.selection_cap, in.page_size);
        r.chosen_kv_resident = lifted;
        r.lifted_explicit = (lifted != in.asked_kv_resident);
        r.reason = r.lifted_explicit ? "explicit_lifted" : "explicit_kept";
        return r;
    }
    if (in.n_kv_sessions < 1 || !in.auto_cache ||
        in.kv_grow_on ||
        (in.vram_elastic && !in.allow_vram_elastic_balance) ||
        in.n_qsa_layers <= 0 || in.total_experts <= 0 || in.avg_expert_blob == 0) {
        r.reason = "ineligible";
        return r;
    }
    const int64_t min_cells = min_stream_opt_cells(in.batch_mtp, in.ntok_per_slot, in.selection_cap, in.page_size);
    if (in.max_context <= min_cells) {
        r.reason = "ineligible";
        return r;
    }

    const uint64_t full_sess = session_bytes_fn(0);
    const uint64_t full_kv_total = saturating_mul((uint64_t) in.n_kv_sessions, full_sess);
    const int64_t full_avail = signed_vram_avail(in.free_vram_before_sessions, full_kv_total, in.non_session_fixed_vram);
    const int64_t full_slots = estimate_expert_slots(full_avail, in.avg_expert_blob, in.total_experts);
    r.full_kv_expert_slots = full_slots;
    r.chosen_expert_slots = full_slots;
    if (full_avail > 0 && (uint64_t) full_avail >= in.experts_all_bytes && full_slots >= in.total_experts) {
        r.hits_all_resident = true;
        r.reason = "already_all_resident";
        return r;
    }

    // Host pinned RAM safety gate (fail-closed: never risk OS OOM killer or host swap thrashing).
    const uint64_t host_kv_need = saturating_mul((uint64_t) in.n_kv_sessions, in.kv_host_bytes_per_session);
    r.host_kv_needed_bytes = host_kv_need;
    const uint64_t host_total_need = saturating_add(saturating_add(host_kv_need, in.later_host_bytes), in.host_ram_reserve_bytes);
    if (!in.host_mem_known || in.avail_host_ram < host_total_need) {
        r.reason = "host_ram_insufficient";
        return r;
    }

    // Build descending deduplicated candidate ladder strictly in [min_cells, max_context).
    const int64_t raw_cands[5] = {65536, 32768, 16384, 8192, min_cells};
    int64_t cands[5] = {};
    int ncands = 0;
    for (int i = 0; i < 5; ++i) {
        const int64_t w = raw_cands[i];
        if (w < min_cells || w >= in.max_context) continue;
        bool dup = false;
        for (int j = 0; j < ncands; ++j)
            if (cands[j] == w) { dup = true; break; }
        if (!dup) cands[ncands++] = w;
    }
    if (ncands == 0) {
        r.reason = "ineligible";
        return r;
    }
    // Sort strictly descending so the largest AR=1 window is always chosen first.
    for (int i = 0; i < ncands; ++i)
        for (int j = i + 1; j < ncands; ++j)
            if (cands[j] > cands[i]) std::swap(cands[i], cands[j]);

    // Pass 1: pick the LARGEST resident KV window that achieves 100% expert residency (AR=1).
    for (int i = 0; i < ncands; ++i) {
        const int64_t w = cands[i];
        const uint64_t cand_sess = session_bytes_fn(w);
        if (cand_sess >= full_sess) continue;
        const uint64_t cand_total = saturating_mul((uint64_t) in.n_kv_sessions, cand_sess);
        const int64_t cand_avail = signed_vram_avail(in.free_vram_before_sessions, cand_total, in.non_session_fixed_vram);
        const int64_t cand_slots = estimate_expert_slots(cand_avail, in.avg_expert_blob, in.total_experts);
        if (cand_avail > 0 && (uint64_t) cand_avail >= in.experts_all_bytes && cand_slots >= in.total_experts) {
            r.chosen_kv_resident = w;
            r.auto_enabled = true;
            r.hits_all_resident = true;
            r.chosen_expert_slots = cand_slots;
            r.vram_saved_bytes = full_kv_total - cand_total;
            r.reason = "ar1_target";
            return r;
        }
    }

    // Pass 2: if no window reaches 100% (e.g. 16/24 GB card at 128K), pick the smallest safe window
    // if it recovers a substantial expert cliff or rescues full-KV OOM.
    const int64_t w_min = cands[ncands - 1];
    const uint64_t min_sess = session_bytes_fn(w_min);
    if (min_sess < full_sess) {
        const uint64_t min_total = saturating_mul((uint64_t) in.n_kv_sessions, min_sess);
        const int64_t min_avail = signed_vram_avail(in.free_vram_before_sessions, min_total, in.non_session_fixed_vram);
        const int64_t min_slots = estimate_expert_slots(min_avail, in.avg_expert_blob, in.total_experts);
        const bool rescues_oom = full_avail < 0 && min_avail > full_avail && min_slots > 0;
        const bool big_gain = (min_slots - full_slots) >= in.min_partial_gain_slots;
        if (rescues_oom || big_gain) {
            r.chosen_kv_resident = w_min;
            r.auto_enabled = true;
            r.hits_all_resident = false;
            r.chosen_expert_slots = min_slots;
            r.vram_saved_bytes = full_kv_total - min_total;
            r.reason = "partial_cliff_recovery";
            return r;
        }
    }

    r.reason = "gain_too_small";
    return r;
}

}  // namespace strata::program::kve3_auto

#pragma pop_macro("max")
#pragma pop_macro("min")
