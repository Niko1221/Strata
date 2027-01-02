// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/program/kv_auto_spill.hpp - Universal automatic VRAM->RAM KV spill & hot-MoE-expert
// protection planner (header-only, pure C++17, zero GPU dependencies; shared across CUDA, HIP, and SYCL).
//
// Solves two universal failure modes out of the box (zero env vars required):
//   1. Single-slot long context (8-12 GB cards at C1 128K-256K; 16-32 GB cards at C1 256K-1M):
//      KV cache silently evicts hot MoE experts or OOMs when full KV exceeds the safe VRAM KV budget.
//   2. High-concurrency multi-slot serving (C8 / C16 / C32 on 16-32 GB cards like RTX 5090 / 4090 /
//      3090 / A4000 / R9700 / Arc Pro B70): (1 + batch) full KV sessions consume 14-51 GiB of VRAM,
//      crushing decode speed by starving the hot MoE expert cache or OOMing before startup completes.
//
// Whenever total_kv_demand exceeds free_vram_after_trunk_and_min_hot_experts (or prevents full AR=1
// expert residency when streaming recovers it safely), automatically selects a fast VRAM hot ring
// (--kv-resident W) and spills older KV pages smoothly to pinned host RAM while enforcing:
//   - Unified-memory (UMA / Metal / integrated APU) exclusion (never copy RAM -> RAM)
//   - Batched QSA stream_opt minimum resident floor (protects --batch-mtp & DFlash2 multi-row windows)
//   - Host RAM safety gate respecting Linux cgroup v1/v2 memory.stat, Windows WDDM shared-memory pin
//     ceiling + commit limit, Linux AMDGPU ttm.pages_limit, and 4-tier spill (VRAM -> Pinned -> Pageable -> SSD)
//   - Linux lazy host KV pinning (MAP_NORESERVE + incremental 16K-cell registration) when total host KV
//     is large (e.g. C16/C32 or >= 256K), preventing startup host-RAM spikes.
#pragma once

#include "strata/program/kve3_auto.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>

namespace strata::program::kv_auto_spill {

/// Default ON (zero env vars). Explicit STRATA_KV_AUTO_RESIDENT=0 opts out cleanly.
inline bool auto_resident_enabled(const char* env) noexcept {
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

/// Computes the effective host pinned-memory ceiling available for KV spill copies,
/// combining OS available RAM (cgroup v1/v2-aware on Linux, ullAvailPhys on Windows),
/// Windows commit & WDDM non-local shared-memory budget, and Linux AMDGPU ttm.pages_limit.
struct HostKvCeilingInput {
    bool host_mem_known = false;
    uint64_t avail_host_ram = 0;        ///< OS/cgroup available RAM bytes
    uint64_t commit_avail = 0;          ///< Windows commit available bytes (0 = not applicable / unknown)
    uint64_t wddm_shared_budget = 0;    ///< Windows DXGI non-local budget bytes (0 = unknown / non-Windows)
    uint64_t wddm_shared_usage = 0;     ///< Windows DXGI non-local current usage bytes
    uint64_t total_phys_ram = 0;        ///< Total physical RAM (fallback for Windows WDDM ~RAM/2 ceiling)
    bool is_windows = false;
    bool is_sycl = false;
    uint64_t ttm_pages_limit = 0;       ///< Linux AMDGPU /sys/module/ttm/parameters/pages_limit (0 = N/A)
    uint64_t later_host_bytes = 0;      ///< Full expert arena + explicit conversation cache bytes
#if defined(STRATA_Q4_LITE)
    uint64_t pin_reserve_bytes = 0;     ///< Windows pinned-memory soft+hard reserve held during arena pinning
#endif
    uint64_t os_reserve_bytes = 0;      ///< Minimum OS RAM reserve (0 = auto: 4 GiB on <=32 GiB RAM, 6 GiB otherwise)
    uint64_t wddm_headroom_bytes = 3ull << 30; ///< Headroom kept inside WDDM shared budget for staging/runtime
};

/// Safe bytes available for pinned host KV copies without triggering OOM killer, WDDM starvation,
/// or AMDGPU TTM stalls. Respects 4-tier spill: when `later_host_bytes` does not fit in RAM anyway
/// (e.g. 16-32 GB host running Ultra 28 GB or UD-Q8_K_XL 40 GB -> expert arena spills to pageable/SSD),
/// reserves a modest bounce floor (4 GiB) instead of falsely blocking a small 1-2 GiB KV host copy.
inline uint64_t compute_host_kv_pin_ceiling(const HostKvCeilingInput& h) noexcept {
    if (!h.host_mem_known || h.avail_host_ram == 0) return 0;
    constexpr uint64_t kGiB = 1ull << 30;
    const uint64_t os_res = h.os_reserve_bytes > 0
        ? h.os_reserve_bytes
        : ((h.total_phys_ram > 0 && h.total_phys_ram <= 34ull * kGiB) ? 4ull * kGiB : 6ull * kGiB);

    // Unified expert-arena vs KV-spill RAM rule (#10908 + #11275 / Q4-74):
    // - When full experts (+ explicit conversation cache) fit in available RAM alone (within ±1 GiB
    //   measurement tolerance), KV gets only what remains beside them minus 2 GiB (or explicit OS reserve).
    //   This guarantees KV spill never evicts a full expert arena on 48 GB PCs (#11275 -30% decode
    //   regression) while still allowing 0.70 GiB KV on 32 GB laptops (#10908: 15 GiB experts, 18.4-19.0
    //   GiB free -> 1.4-2.0 GiB KV room) with zero discontinuity across the full_arena_need boundary.
    // - When full experts do NOT fit in RAM alone (4-tier spill to pageable/SSD), apply the bounded
    //   40% share cap (`min(avail - (os_res + 2 GiB), 40% * (avail - os_res))`).
    uint64_t ram_cap = 0;
    if (h.later_host_bytes == 0) {
        ram_cap = h.avail_host_ram > os_res ? (h.avail_host_ram - os_res) : 0;
    } else if (kve3_auto::saturating_add(h.avail_host_ram, 1ull * kGiB) >= h.later_host_bytes) {
        const uint64_t fit_reserve = h.os_reserve_bytes > 0 ? h.os_reserve_bytes : (2ull * kGiB);
        const uint64_t need_with_res = kve3_auto::saturating_add(h.later_host_bytes, fit_reserve);
        ram_cap = h.avail_host_ram > need_with_res ? (h.avail_host_ram - need_with_res) : 0;
    } else {
        const uint64_t spill_floor = kve3_auto::saturating_add(os_res, 2ull * kGiB);
        if (h.avail_host_ram > spill_floor) {
            ram_cap = h.avail_host_ram - spill_floor;
            const uint64_t share_cap = (h.avail_host_ram - os_res) * 2ull / 5ull;
            if (ram_cap > share_cap) ram_cap = share_cap;
        }
    }

    // Windows commit limit guard (#1607): never exceed available RAM + pagefile minus OS reserve.
    if (h.is_windows && h.commit_avail > 0 && h.commit_avail != ~uint64_t{0}) {
        const uint64_t commit_cap = h.commit_avail > os_res ? (h.commit_avail - os_res) : 0;
        if (commit_cap < ram_cap) ram_cap = commit_cap;
    }

    // Windows WDDM shared-memory pin ceiling (~50% RAM; DXGI non-local segment when queried).
    if (h.is_windows) {
#if defined(STRATA_Q4_LITE)
        // Deduct both `pin_reserve_bytes` and `later_host_bytes` (expert arena + explicit conversation cache) so
        // auto KV-spill does not consume WDDM pinned budget reserved for the arena/staging and provoke driver refusals.
        uint64_t wddm_total = (std::numeric_limits<uint64_t>::max)();
        uint64_t wddm_used_plus_head = 0;
        if (h.wddm_shared_budget > 0) {
            wddm_total = h.wddm_shared_budget;
            wddm_used_plus_head = kve3_auto::saturating_add(h.wddm_shared_usage, h.wddm_headroom_bytes);
        } else if (h.total_phys_ram > 0) {
            wddm_total = h.total_phys_ram / 2ull;
            wddm_used_plus_head = h.is_sycl ? (4ull * kGiB) : h.wddm_headroom_bytes;
        }
        if (wddm_total != (std::numeric_limits<uint64_t>::max)()) {
            const uint64_t reserved = kve3_auto::saturating_add(
                kve3_auto::saturating_add(wddm_used_plus_head, h.pin_reserve_bytes), h.later_host_bytes);
            const uint64_t wddm_cap = wddm_total > reserved ? (wddm_total - reserved) : 0;
            if (wddm_cap < ram_cap) ram_cap = wddm_cap;
        }
#else
        uint64_t wddm_cap = (std::numeric_limits<uint64_t>::max)();
        if (h.wddm_shared_budget > 0) {
            const uint64_t used_plus_head = kve3_auto::saturating_add(h.wddm_shared_usage, h.wddm_headroom_bytes);
            wddm_cap = h.wddm_shared_budget > used_plus_head ? (h.wddm_shared_budget - used_plus_head) : 0;
        } else if (h.total_phys_ram > 0) {
            const uint64_t half = h.total_phys_ram / 2ull;
            const uint64_t head = h.is_sycl ? (4ull * kGiB) : h.wddm_headroom_bytes;
            wddm_cap = half > head ? (half - head) : 0;
        }
        if (wddm_cap < ram_cap) ram_cap = wddm_cap;
#endif
    }

    // Linux AMDGPU TTM pinned GTT pages_limit (4 KiB pages): cap KV pinning to 75% of TTM limit
    // (leaving room for expert arena pin slices and driver GTT overhead).
    if (h.ttm_pages_limit > 0 && h.ttm_pages_limit < (1ull << 48)) {
        const uint64_t ttm_bytes = h.ttm_pages_limit * 4096ull;
        const uint64_t ttm_cap = (ttm_bytes / 4ull) * 3ull;
        if (ttm_cap < ram_cap) ram_cap = ttm_cap;
    }

    return ram_cap;
}

struct AutoKvSpillInput {
    bool auto_enabled = true;           ///< False only when STRATA_KV_AUTO_RESIDENT=0
    bool is_unified_or_metal = false;   ///< True on Metal / Strix Halo / DGX Spark / iGPU UMA
    bool single_gpu = true;             ///< False for multi-GPU layer split / peer device / remote caches
    bool split_same = false;
    bool auto_cache = true;             ///< --expert-cache auto (or != 0)
    bool kv_grow_effective = false;     ///< True ONLY if --kv-grow will ACTUALLY activate (never true when batch > 0!)
    bool shared_kv_pool_active = false; ///< True if STRATA_SHARED_KV_POOL is active
    bool slot_kv_elastic_active = false;///< True if STRATA_SLOT_KV_ELASTIC is active
    bool vram_elastic = false;
    bool lazy_host_supported = false;   ///< True on Linux CUDA/HIP when STRATA_KV_HOST_LAZY != 0
    bool lazy_host_explicit_on = false; ///< True when user set STRATA_KV_HOST_LAZY=1

    int batch = 0;                      ///< 0 for C1 solo; >= 2 for --serve --batch N
    int n_kv_sessions = 1;              ///< 1 for C1; 1 + batch (or batch with direct-slot)
    bool batch_mtp = false;             ///< True when per-slot MTP or DFlash2 batch drafting is active
    int ntok_per_slot = 1;              ///< Max rows per slot per verify window (1 plain, 2 MTP, up to 8 DFlash2)

    int64_t asked_kv_resident = 0;      ///< Explicit --kv-resident N (> 0 = user-specified window)
    bool kv_resident_given = false;     ///< True when user explicitly passed --kv-resident (0 = explicit disable)
    int64_t kv_resident_min = 4096;     ///< Engine kernel minimum (4096 on CUDA/HIP/SYCL)
    int64_t max_context = 0;
    int64_t selection_cap = 2051;
    int64_t page_size = 4;
    int64_t n_qsa_layers = 0;
    uint64_t kv_bytes_per_cell_per_layer = 1056;

    uint64_t free_vram_before_sessions = 0;
    uint64_t non_session_fixed_vram = 0;
    uint64_t experts_all_bytes = 0;
    uint64_t avg_expert_blob = 0;
    int64_t total_experts = 0;

    HostKvCeilingInput host_ceiling{};
    int64_t min_partial_gain_slots = 256;
#ifdef STRATA_Q4_LITE
    // E12: active cold-KV SSD spill tier when host RAM is tight (<=16-24 GB RAM hosts).
    bool ssd_kv_spill_supported = false;   ///< True when file-backed cold-KV SSD spill is available
    bool ssd_kv_spill_force = false;       ///< Explicit STRATA_KV_SSD_SPILL=1 test/override flag
    uint64_t ssd_spill_free_bytes = 0;     ///< Free disk bytes on the spill directory filesystem
#endif
};

struct AutoKvSpillResult {
    int64_t chosen_kv_resident = 0;     ///< 0 = keep full KV in VRAM; > 0 = enable KV streaming with W cells
    bool auto_enabled = false;          ///< True when planner enabled streaming automatically
    bool lifted_explicit = false;       ///< True when explicit --kv-resident was lifted for batch stream_opt safety
    bool disable_kv_grow = false;       ///< True when C1 extreme-context spill overrides --kv-grow to protect hot experts
    bool enable_lazy_host = false;      ///< True when Linux lazy host KV pinning should be enabled automatically
#ifdef STRATA_Q4_LITE
    bool enable_ssd_kv_spill = false;   ///< E12: True when cold KV host store should be SSD file-backed
#endif
    bool hits_all_resident = false;     ///< True when chosen plan achieves 100% VRAM expert residency (AR=1)
    int64_t full_kv_expert_slots = 0;
    int64_t chosen_expert_slots = 0;
    uint64_t vram_saved_bytes = 0;
    uint64_t host_kv_full_bytes = 0;    ///< Worst-case total host KV bytes across all sessions
    uint64_t host_kv_startup_bytes = 0; ///< Actual pinned host KV bytes at startup (smaller when lazy_host is on)
    uint64_t host_pin_ceiling_bytes = 0;
    const char* reason = "off";
};

/// Evaluates universal auto VRAM->RAM KV spill & hot-MoE-expert protection.
/// `total_sessions_bytes_fn(int64_t kv_res_cells)` returns total VRAM bytes across ALL sessions
/// (main session + `batch` slot sessions, accounting for `slot_slim` if active) for a candidate
/// `--kv-resident` window (`0` = fully resident).
template <typename TotalSessionsBytesFn>
inline AutoKvSpillResult plan_auto_kv_spill(const AutoKvSpillInput& in,
                                            TotalSessionsBytesFn&& total_sessions_bytes_fn) {
    AutoKvSpillResult r{};
    r.chosen_kv_resident = in.asked_kv_resident;

    if (in.is_unified_or_metal || !in.single_gpu || in.split_same) {
        r.reason = in.is_unified_or_metal ? "uma_skip" : "ineligible";
        return r;
    }

    // Explicit --kv-resident 0: user explicitly disabled KV streaming (keep full KV in VRAM).
    if (in.kv_resident_given && in.asked_kv_resident <= 0) {
        r.chosen_kv_resident = 0;
        r.reason = "explicit_off";
        return r;
    }

    // Explicit --kv-resident > 0: respect user's window, lifting only if batched QSA stream_opt would
    // silently break (e.g. 4096 under --batch-mtp / DFlash2).
    if (in.asked_kv_resident > 0) {
        if (in.batch >= 2 && in.auto_enabled) {
            const int64_t lifted = kve3_auto::clamp_explicit_kv_resident(
                true, in.asked_kv_resident, in.max_context,
                in.batch_mtp, in.ntok_per_slot, in.selection_cap, in.page_size);
            r.chosen_kv_resident = lifted;
            r.lifted_explicit = (lifted != in.asked_kv_resident);
            r.reason = r.lifted_explicit ? "explicit_lifted" : "explicit_kept";
        } else {
            r.reason = "explicit_kept";
        }
        return r;
    }

    if (!in.auto_enabled) {
        r.reason = "disabled";
        return r;
    }
#ifdef STRATA_Q4_LITE
    // F5: allow universal auto KV-spill alongside --vram-elastic so trunk + chosen drafter stay pinned
    // first, remaining VRAM fills 100% with hot experts, and elastic vision/KV resize cleanly.
    if (in.n_kv_sessions < 1 || !in.auto_cache || in.shared_kv_pool_active ||
        in.slot_kv_elastic_active ||
        in.n_qsa_layers <= 0 || in.total_experts <= 0 || in.avg_expert_blob == 0) {
#else
    if (in.n_kv_sessions < 1 || !in.auto_cache || in.shared_kv_pool_active ||
        in.slot_kv_elastic_active || in.vram_elastic ||
        in.n_qsa_layers <= 0 || in.total_experts <= 0 || in.avg_expert_blob == 0) {
#endif
        r.reason = "ineligible";
        return r;
    }

    // Minimum safe resident KV window:
    // - Batch (>= 2 slots): enforce batched QSA stream_opt floor (4096 plain, 8192 --batch-mtp, up to 16384 DFlash2).
    // - Solo (C1): at least max(kv_resident_min, 8192) normally, falling back to kv_resident_min (4096) on OOM rescue.
    const int64_t batch_floor = in.batch >= 2
        ? kve3_auto::min_stream_opt_cells(in.batch_mtp, in.ntok_per_slot, in.selection_cap, in.page_size)
        : (std::max)(in.kv_resident_min, int64_t{4096});
    const int64_t min_cells = (std::max)(in.kv_resident_min, batch_floor);
    if (in.max_context <= min_cells) {
        r.reason = "context_small";
        return r;
    }

    const uint64_t full_kv_total = total_sessions_bytes_fn(0);
    const int64_t full_avail = kve3_auto::signed_vram_avail(
        in.free_vram_before_sessions, full_kv_total, in.non_session_fixed_vram);
    const int64_t full_slots = kve3_auto::estimate_expert_slots(full_avail, in.avg_expert_blob, in.total_experts);
    r.full_kv_expert_slots = full_slots;
    r.chosen_expert_slots = full_slots;

    // If full KV ALREADY keeps 100% of MoE experts resident in VRAM with zero starvation, keep full KV in VRAM!
    if (full_avail > 0 && (uint64_t) full_avail >= in.experts_all_bytes && full_slots >= in.total_experts) {
        r.hits_all_resident = true;
        r.reason = "already_all_resident";
        return r;
    }

    // Healthy hot MoE expert floor: never let KV starve the hot expert pool below a fast working tier.
    // On C1 with --kv-grow ACTUALLY active, short prompts only map 16K cells anyway; only override --kv-grow
    // when full max_context KV would OOM or consume > 35% of post-trunk free VRAM (e.g. 256K-1M on 8-12 GB
    // or 512K-1M on 16-32 GB).
    const int64_t min_hot_floor_slots = (std::min)(in.total_experts / 4, int64_t{2048});
    const uint64_t min_hot_floor_bytes = kve3_auto::saturating_mul((uint64_t) min_hot_floor_slots, in.avg_expert_blob);
    const bool full_oom_or_starved = full_avail < (int64_t) min_hot_floor_bytes;
    if (in.batch < 2 && in.kv_grow_effective) {
        const uint64_t post_fixed_vram = in.free_vram_before_sessions > in.non_session_fixed_vram
            ? (in.free_vram_before_sessions - in.non_session_fixed_vram) : 0;
        const bool kv_dominates_vram = post_fixed_vram == 0 || (full_kv_total * 100ull >= post_fixed_vram * 35ull);
        if (!full_oom_or_starved && !kv_dominates_vram) {
            r.reason = "kv_grow_preferred";
            return r;
        }
    }

    // Compute host pinned RAM demand & safe ceiling (cgroup v1/v2, WDDM, TTM, 4-tier spill).
    const uint64_t per_sess_host_full = kve3_auto::host_kv_bytes_per_session(
        in.n_qsa_layers, in.max_context, in.page_size, in.kv_bytes_per_cell_per_layer);
    const uint64_t host_kv_full = kve3_auto::saturating_mul((uint64_t) in.n_kv_sessions, per_sess_host_full);
    const int64_t lazy_init_cells = (std::min)(in.max_context, int64_t{16384});
    const uint64_t per_sess_host_lazy = kve3_auto::host_kv_bytes_per_session(
        in.n_qsa_layers, lazy_init_cells, in.page_size, in.kv_bytes_per_cell_per_layer);
    const uint64_t host_kv_lazy_startup = kve3_auto::saturating_mul((uint64_t) in.n_kv_sessions, per_sess_host_lazy);

    const uint64_t pin_ceiling = compute_host_kv_pin_ceiling(in.host_ceiling);
    r.host_kv_full_bytes = host_kv_full;
    r.host_pin_ceiling_bytes = pin_ceiling;

    // On Linux, automatically turn on lazy host KV pinning when eager host KV is large (> 4 GiB, or > half the
    // pin ceiling, or exceeds pin ceiling while lazy startup fits safely!).
    bool use_lazy = in.lazy_host_explicit_on && in.lazy_host_supported;
    if (in.lazy_host_supported && !use_lazy) {
        if (host_kv_full > (4ull << 30) || (pin_ceiling > 0 && host_kv_full > pin_ceiling / 2ull)) {
            use_lazy = true;
        }
    }
    const uint64_t effective_host_need = use_lazy ? host_kv_lazy_startup : host_kv_full;
    r.host_kv_startup_bytes = effective_host_need;

#ifdef STRATA_Q4_LITE
    bool use_ssd_kv = false;
    const uint64_t ssd_need_with_headroom = kve3_auto::saturating_add(host_kv_full, 4ull << 30);
    const bool ssd_has_room = in.ssd_kv_spill_supported && in.ssd_spill_free_bytes >= ssd_need_with_headroom;
    const bool host_ram_short = !in.host_ceiling.host_mem_known || pin_ceiling < effective_host_need;
    if (host_ram_short || in.ssd_kv_spill_force) {
        // E12: when host RAM cannot safely hold the cold KV store (e.g. <=16-24 GB RAM hosts at long context),
        // back the lazy host KV store with a sparse unlinked SSD spill file as long as >= host_kv_full + 4 GiB
        // of free disk space is available and at least 2 GiB of available host RAM exists for the OS/hot slice.
        const bool os_headroom_ok = !in.host_ceiling.host_mem_known ||
                                    in.host_ceiling.avail_host_ram >= (2ull << 30);
        if (ssd_has_room && os_headroom_ok) {
            use_ssd_kv = true;
            if (in.lazy_host_supported) use_lazy = true;
        } else if (host_ram_short) {
            r.reason = "host_ram_insufficient";
            return r;
        }
    }
#else
    if (!in.host_ceiling.host_mem_known || pin_ceiling < effective_host_need) {
        // Fail-closed if host RAM cannot safely hold even startup KV copies.
        r.reason = "host_ram_insufficient";
        return r;
    }
#endif

    // Build strictly descending deduplicated candidate ladder in [min_cells, max_context).
    const int64_t raw_cands[6] = {65536, 32768, 16384, 8192, min_cells, in.kv_resident_min};
    int64_t cands[6] = {};
    int ncands = 0;
    for (int i = 0; i < 6; ++i) {
        const int64_t w = raw_cands[i];
        if (w < min_cells || w >= in.max_context) continue;
        bool dup = false;
        for (int j = 0; j < ncands; ++j)
            if (cands[j] == w) { dup = true; break; }
        if (!dup) cands[ncands++] = w;
    }
    if (ncands == 0) {
        r.reason = "context_small";
        return r;
    }
    for (int i = 0; i < ncands; ++i)
        for (int j = i + 1; j < ncands; ++j)
            if (cands[j] > cands[i]) std::swap(cands[i], cands[j]);

    // Pass 1: pick the LARGEST resident KV window that achieves 100% expert residency (AR=1).
    for (int i = 0; i < ncands; ++i) {
        const int64_t w = cands[i];
        const uint64_t cand_total = total_sessions_bytes_fn(w);
        if (cand_total >= full_kv_total) continue;
        const int64_t cand_avail = kve3_auto::signed_vram_avail(
            in.free_vram_before_sessions, cand_total, in.non_session_fixed_vram);
        const int64_t cand_slots = kve3_auto::estimate_expert_slots(cand_avail, in.avg_expert_blob, in.total_experts);
        if (cand_avail > 0 && (uint64_t) cand_avail >= in.experts_all_bytes && cand_slots >= in.total_experts) {
            r.chosen_kv_resident = w;
            r.auto_enabled = true;
            r.disable_kv_grow = in.kv_grow_effective;
            r.enable_lazy_host = use_lazy;
#ifdef STRATA_Q4_LITE
            r.enable_ssd_kv_spill = use_ssd_kv;
#endif
            r.hits_all_resident = true;
            r.chosen_expert_slots = cand_slots;
            r.vram_saved_bytes = full_kv_total - cand_total;
            r.reason = "ar1_target";
            return r;
        }
    }

    // Pass 2: no window fits 100% experts (e.g. 8-16 GB card, or 24-32 GB card at C16/C32 or Ultra 512K).
    // Evaluate the smallest safe window first to see maximum recoverable hot expert slots, then pick the
    // largest window that stays within 128-256 expert slots of peak recovery (preserving KV hit rate on
    // spacious cards while protecting hot experts on tight cards / high-concurrency C8-C32).
    const int64_t w_min = cands[ncands - 1];
    const uint64_t min_total = total_sessions_bytes_fn(w_min);
    if (min_total < full_kv_total) {
        const int64_t min_avail = kve3_auto::signed_vram_avail(
            in.free_vram_before_sessions, min_total, in.non_session_fixed_vram);
        const int64_t min_slots = kve3_auto::estimate_expert_slots(min_avail, in.avg_expert_blob, in.total_experts);
        const bool rescues_oom = full_avail < 0 && min_avail > full_avail && min_slots > 0;
        const bool rescues_floor = full_oom_or_starved && min_slots > full_slots;
        // A7: below 64K solo context, automatic KV streaming costs more in prefill than the small slot gain pays;
        // only activate below 64K when rescuing OOM or cache-floor starvation.
        const bool big_gain = (in.max_context >= 65536 || in.batch >= 2) &&
                              (min_slots - full_slots) >= in.min_partial_gain_slots;
        if (rescues_oom || rescues_floor || big_gain) {
            // For C1 (solo), prefer 16384 (<=12 GiB free) or 32768 (>12 GiB free) when it still stays
            // within 128 experts of max recovery and avoids OOM/starvation; for batch (>=2), pick the
            // largest window within 256 experts of max recovery (e.g. 8192/16384 at C8/C16/C32).
            const int64_t slack_slots = in.batch >= 2 ? 256 : 192;
            const int64_t solo_pref_cap = (in.free_vram_before_sessions >= (12ull << 30)) ? 32768 : 16384;
            int64_t pick_w = w_min;
            uint64_t pick_total = min_total;
            int64_t pick_slots = min_slots;
            for (int i = 0; i < ncands; ++i) {
                const int64_t w = cands[i];
                if (in.batch < 2 && w > solo_pref_cap) continue;
                const uint64_t ct = total_sessions_bytes_fn(w);
                if (ct >= full_kv_total) continue;
                const int64_t ca = kve3_auto::signed_vram_avail(
                    in.free_vram_before_sessions, ct, in.non_session_fixed_vram);
                const int64_t cs = kve3_auto::estimate_expert_slots(ca, in.avg_expert_blob, in.total_experts);
                if (ca > 0 && cs >= (std::max)(int64_t{1}, min_slots - slack_slots)) {
                    pick_w = w;
                    pick_total = ct;
                    pick_slots = cs;
                    break;
                }
            }
            r.chosen_kv_resident = pick_w;
            r.auto_enabled = true;
            r.disable_kv_grow = in.kv_grow_effective;
            r.enable_lazy_host = use_lazy;
#ifdef STRATA_Q4_LITE
            r.enable_ssd_kv_spill = use_ssd_kv;
#endif
            r.hits_all_resident = false;
            r.chosen_expert_slots = pick_slots;
            r.vram_saved_bytes = full_kv_total - pick_total;
            r.reason = rescues_oom ? "oom_rescue" : (rescues_floor ? "hot_expert_floor" : "partial_cliff_recovery");
            return r;
        }
    }

    r.reason = "gain_too_small";
    return r;
}

}  // namespace strata::program::kv_auto_spill
