// ncx_ram_policy.hpp - Pure host RAM, Windows commit-limit (#12023), and Windows CUDA WDDM pinned-tier (#12479) sizing rules.
// Header-only, zero GPU dependencies so unit tests cover every Windows/Linux edge case directly.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ncx {

// Windows commit safety margin (GiB) kept free so runtime allocations (conversation cache, serve vectors, tool chats)
// never exhaust the Windows pagefile commit limit and throw uncaught std::bad_alloc / 0xE06D7363 (#12023, mirroring DSv4.1 70d8bb85a3).
inline double win_commit_margin_gib(double total_commit_gib, bool vision_cpu) {
    const double base = vision_cpu ? 8.0 : 6.0;
    const double frac = (total_commit_gib > 0.0 && std::isfinite(total_commit_gib)) ? (total_commit_gib * 0.08) : 0.0;
    return std::max(base, frac);
}

// Usable Windows commit headroom (GiB) after keeping the safety margin free.
inline double win_commit_usable_gib(double avail_commit_gib, double total_commit_gib, bool vision_cpu) {
    if (!(avail_commit_gib > 0.0) || !std::isfinite(avail_commit_gib)) return 0.0;
    return std::max(0.0, avail_commit_gib - win_commit_margin_gib(total_commit_gib, vision_cpu));
}

// Windows discrete CUDA WDDM safe auto-pinning cap (GiB): stays cleanly below WDDM's 50%-of-RAM shared GPU memory cliff
// so auto pinned allocation never triggers CUDA 13.3+'s CUDA_ERROR_ALREADY_MAPPED (208) context-poisoning bug (#12479),
// while scaling above 28 GiB on >64 GB workstations (e.g. 128 GB RAM + 12 GB GPU #12873) so large IQ3_S/IQ4_XS models
// keep 100% of non-resident experts in fast pinned RAM instead of spilling to pageable RAM.
inline double win_cuda_wddm_pin_cap_gib(double total_phys_gib, double avail_phys_gib, double kv_headroom_gib, bool vision_cpu) {
    const double base_cap = avail_phys_gib >= 32.0 ? 28.0 : 22.0;
    if (!(total_phys_gib > 0.0) || !std::isfinite(total_phys_gib)) return base_cap;
    const double wddm_shared_cap = total_phys_gib * 0.50;
    const double reserve = 1.5 + std::max(0.0, kv_headroom_gib) + (vision_cpu ? 1.5 : 0.0);
    const double safe_wddm = std::max(0.0, wddm_shared_cap - reserve);
    const double slice_cap = (total_phys_gib > 68.0) ? std::max(base_cap, total_phys_gib * 0.45) : base_cap;
    return std::min(slice_cap, safe_wddm);
}

// Windows WDDM dedicated-VRAM reserve ceiling during elastic KV growth (#12148, #12873):
// On >16 GiB GPUs (e.g. 24-32 GB), keep kv_headroom + 1.25 GiB unused to absorb mid-prefill DXGI budget drops (#11895).
// On <=16 GiB GPUs (e.g. RTX 3060 / 5070 12 GB), kv_headroom already holds the 1.15 GiB WDDM reserve; adding another
// 1.25 GiB on top (2.40 GiB total) immediately evicts ~35% of the hot expert pool on the first prompt, halving decode.
// Keeping max(kv_headroom, 1.25 GiB) alongside live (dxgi_budget - 256 MiB) avoids both WDDM paging and premature eviction.
inline size_t win_wddm_kv_reserve_bytes(size_t total_vram_bytes, size_t kv_headroom_bytes) {
    constexpr size_t kExtra = 1280ull << 20;
    if (total_vram_bytes <= (16ull << 30)) return std::max(kv_headroom_bytes, kExtra);
    return kv_headroom_bytes + kExtra;
}

// True when a Windows CUDA pinned allocation error indicates WDDM ceiling/poison (2=OOM, 208=CUDA_ERROR_ALREADY_MAPPED,
// 712=cudaErrorHostMemoryAlreadyRegistered) where retrying cudaMallocHost / half-slice risks poisoning later allocations (#12479).
inline bool is_wddm_pin_stop_error(int rc) {
    return rc == 2 || rc == 208 || rc == 712;
}

// Compute effective pinned RAM budget (GiB), enforcing Windows commit headroom (#12023) on both auto and explicit --ram-gib.
// Pass commit_usable_gib < 0 on non-commit-limited OSes (Linux/macOS) or when NCX_NO_COMMIT_CAP=1.
inline double compute_pinned_budget_gib(double ram_gib_arg, double avail_phys_gib, double keep_gib,
                                        double total_phys_gib, double kv_headroom_gib,
                                        bool is_windows, bool is_hip, bool integrated, bool uma_ram_tier_env,
                                        bool vision_cpu, double commit_usable_gib, bool* clamped_by_commit = nullptr) {
    if (clamped_by_commit) *clamped_by_commit = false;
    double budget = ram_gib_arg;
    if (budget < 0.0) {
        budget = std::max(0.0, avail_phys_gib - keep_gib);
        if (is_windows) {
            if (integrated && !uma_ram_tier_env) {
                budget = 0.0;
            } else if (!is_hip) {
                const double cap = win_cuda_wddm_pin_cap_gib(total_phys_gib, avail_phys_gib, kv_headroom_gib, vision_cpu);
                if (budget > cap) budget = cap;
            } else {
                const double base_cap = avail_phys_gib >= 32.0 ? 28.0 : 22.0;
                const double cap = (total_phys_gib > 68.0 && std::isfinite(total_phys_gib))
                    ? std::min(std::max(base_cap, total_phys_gib * 0.45),
                               std::max(0.0, total_phys_gib * 0.50 - 1.5 - std::max(0.0, kv_headroom_gib) - (vision_cpu ? 1.5 : 0.0)))
                    : base_cap;
                if (budget > cap) budget = cap;
            }
        }
    }
    if (budget > 0.0 && commit_usable_gib >= 0.0 && std::isfinite(commit_usable_gib) && budget > commit_usable_gib) {
        if (clamped_by_commit) *clamped_by_commit = true;
        budget = commit_usable_gib;
    }
    return std::max(0.0, budget);
}

// Compute effective auto pageable RAM overflow budget (GiB):
// - Always respects physical RAM headroom (`avail_phys_gib - pg_keep_gib`) AND Windows commit headroom (`commit_usable_gib >= 0`).
// - When `ram_total_env_gib >= 0` (`NCX_RAM_TOTAL_GIB`), caps total `pinned + pageable <= ram_total_env_gib`.
// - Otherwise when explicit `--ram-gib` (`ram_gib_arg > 0`) was given, caps total `pinned + pageable <= ram_gib_arg` (#12023)
//   so `--ram-gib` bounds BOTH pinned and pageable tiers instead of silently overflowing unbounded pageable memory.
inline double compute_pageable_budget_gib(double ram_gib_arg, double pinned_gib, double avail_phys_gib, double pg_keep_gib,
                                          double commit_usable_gib, double ram_total_env_gib,
                                          bool* clamped_by_commit = nullptr) {
    if (clamped_by_commit) *clamped_by_commit = false;
    double pg = std::max(0.0, avail_phys_gib - pg_keep_gib);
    if (commit_usable_gib >= 0.0 && std::isfinite(commit_usable_gib) && pg > commit_usable_gib) {
        if (clamped_by_commit) *clamped_by_commit = true;
        pg = commit_usable_gib;
    }
    if (ram_total_env_gib >= 0.0 && std::isfinite(ram_total_env_gib)) {
        pg = std::min(pg, std::max(0.0, ram_total_env_gib - pinned_gib));
    } else if (ram_gib_arg > 0.0 && std::isfinite(ram_gib_arg)) {
        pg = std::min(pg, std::max(0.0, ram_gib_arg - pinned_gib));
    }
    return std::max(0.0, pg);
}

// Compute safe target mapped bytes when restoring an elastic hot-expert pool after partial KV trim or reset (#12868):
// - When requested_target == 0 (default), subtracts all currently mapped KV bytes across active slots from pool_reserved
//   so partial trims (e.g. checkpoint rewind leaving 1.25 GiB KV mapped) never overshoot --vram-reserve-mib.
// - Always respects budget-free VRAM (`eff_free_vram - headroom`, aligned down to `granule`) for BOTH single-slot and
//   multi-slot (`batch_slots > 1`) modes so pool growth never breaches `--vram-gib` / `--vram-reserve-mib`.
inline size_t compute_elastic_pool_restore_target(size_t requested_target,
                                                  size_t pool_reserved,
                                                  size_t pool_mapped,
                                                  size_t total_kv_mapped,
                                                  size_t eff_free_vram,
                                                  size_t headroom,
                                                  size_t granule) {
    if (pool_reserved <= pool_mapped) return pool_mapped;
    size_t target = 0;
    if (requested_target > 0) {
        target = std::min(requested_target, pool_reserved);
    } else {
        target = (pool_reserved > total_kv_mapped) ? (pool_reserved - total_kv_mapped) : pool_mapped;
    }
    if (target <= pool_mapped) return pool_mapped;
    if (eff_free_vram <= headroom) return pool_mapped;
    size_t max_grow = eff_free_vram - headroom;
    if (granule > 0) {
        max_grow = (max_grow / granule) * granule;
        if (requested_target == 0) {
            const size_t delta = target - pool_mapped;
            target = pool_mapped + (delta / granule) * granule;
        }
    }
    const size_t vram_cap_target = pool_mapped + max_grow;
    return std::max(pool_mapped, std::min(target, vram_cap_target));
}

// Cap effective free VRAM for restore_hot_pool_after_kv() on empty-KV resets so restoring the hot pool never
// crosses back into ensure_kv_for()'s kv_headroom + initial-KV hysteresis band (which would otherwise trigger
// a VMM shrink/restore cycle on every short request on tight-VRAM GPUs).
inline size_t clamp_elastic_pool_restore_free(size_t eff_free_vram,
                                              size_t raw_free_vram,
                                              size_t kv_headroom,
                                              size_t restore_headroom,
                                              size_t total_kv_mapped,
                                              bool kv_elastic) {
    if (!kv_elastic || total_kv_mapped > 0 || kv_headroom == 0) return eff_free_vram;
    // Leave kv_headroom + 64 MiB of raw free VRAM so the next short prompt (~48 MiB initial elastic KV)
    // does not immediately re-trigger shrink_hot_pool_for_kv() in ensure_kv_for().
    constexpr size_t kInitialKvHysteresis = 64ull << 20;
    const size_t min_free = kv_headroom + kInitialKvHysteresis;
    const size_t raw_avail = (raw_free_vram > min_free) ? (raw_free_vram - min_free) : 0;
    return std::min(eff_free_vram, raw_avail + restore_headroom);
}

}  // namespace ncx
