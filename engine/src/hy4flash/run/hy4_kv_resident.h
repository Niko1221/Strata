// SPDX-License-Identifier: MIT
// hy4_kv_resident.h - Explicit & auto-engaged --kv-resident <cells> dual-tier sparse KV cache
// for Hy4.1-Flash AMD HIP (and portable CUDA):
//   - Authoritative full-context sparse KV + IndexPool live in pinned, device-mapped host RAM
//     (respecting Windows WDDM commit ceilings, Linux cgroup v1/v2 memory.stat, and Linux AMDGPU
//     /sys/module/ttm/parameters/pages_limit, with graceful non-fatal fallback).
//   - A hot VRAM window of `cells` tokens serves short/medium chats (<= cells) at 100% VRAM
//     bandwidth while keeping the authoritative host copy mirrored asynchronously (HIP-Graph safe!).
//   - Works cleanly alongside L3 elastic growing KV (bypassed when --kv-resident is active) and
//     L2 ConvCache (park reads directly from authoritative host RAM; restore repopulates both host
//     and the hot VRAM prefix window).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "hy4_gpu.h"

namespace hy4 {

inline constexpr int kKvResidentMinExplicit = 256;
inline constexpr int kKvResidentAutoSmallCells = 8192;
inline constexpr int kKvResidentAutoMedCells = 16384;

/// Safe host pinned-memory ceiling in bytes respecting:
///   - Windows GlobalMemoryStatusEx (55% of available physical RAM for WDDM/commit headroom)
///   - Linux /proc/meminfo MemAvailable + cgroup v1/v2 memory.stat (crediting reclaimable file cache, 75%)
///   - Linux AMDGPU /sys/module/ttm/parameters/pages_limit (70% of TTM pinned-pages cap on HIP)
inline uint64_t kv_host_pin_ceiling_bytes() {
    uint64_t avail = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        avail = static_cast<uint64_t>(static_cast<double>(ms.ullAvailPhys) * 0.55);
    }
#else
    {
        std::ifstream mi("/proc/meminfo");
        std::string k, unit;
        uint64_t v = 0;
        while (mi >> k >> v >> unit) {
            if (k == "MemAvailable:") {
                avail = v * 1024ull;
                break;
            }
        }
    }
    auto read_u64 = [](const char* path, uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    };
    uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) &&
                       read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 &&
                       read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
                       read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
    if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
        uint64_t reclaimable = 0;
        std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
        std::string k;
        uint64_t v = 0;
        while (st >> k >> v) {
            if (cg_v2) {
                if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
            } else {
                if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file")
                    reclaimable = std::max(reclaimable, v);
            }
        }
        const uint64_t eff_used = cur > reclaimable ? (cur - reclaimable) : 0;
        const uint64_t cg_avail = lim > eff_used ? (lim - eff_used) : 0;
        if (avail == 0 || cg_avail < avail) avail = cg_avail;
    }
    avail = static_cast<uint64_t>(static_cast<double>(avail) * 0.75);
#if !defined(HY4_CUDA) || !HY4_CUDA
    uint64_t ttm_pages = 0;
    if (read_u64("/sys/module/ttm/parameters/pages_limit", ttm_pages) && ttm_pages > 0) {
        const uint64_t ttm_cap = static_cast<uint64_t>(static_cast<double>(ttm_pages * 4096ull) * 0.70);
        if (ttm_cap > 0 && (avail == 0 || ttm_cap < avail)) avail = ttm_cap;
    }
#endif
#endif
    return avail;
}

struct KvResidentDecision {
    bool enabled = false;
    int resident_cells = 0;
    uint64_t full_host_bytes = 0;
    uint64_t vram_res_bytes = 0;
    const char* reason = "off";
};

/// Compute total sparse-layer KV + IndexPool bytes for `positions` slots across `n_sparse_layers` (12 for Hy4.1).
inline uint64_t hy4_sparse_kv_bytes(int positions, bool kv_q8, int n_sparse_layers = 12) {
    if (positions <= 0 || n_sparse_layers <= 0) return 0;
    const uint64_t kv_slots = static_cast<uint64_t>(((positions + 8 + 15) / 16) * 16);
    const uint64_t kv_rb = kv_q8 ? 656ull : 1152ull;
    const uint64_t ivg_b = static_cast<uint64_t>(positions + 8) * 512ull;
    const uint64_t pool_b = static_cast<uint64_t>(positions / 4 + 8) * 256ull;
    return static_cast<uint64_t>(n_sparse_layers) * (kv_slots * kv_rb + ivg_b + pool_b);
}

/// Pure planner deciding whether --kv-resident dual-tier sparse KV activates (explicit or OOTB auto).
/// cli_kv_resident: -1 = auto, 0 = force off, >0 = requested VRAM resident window (cells).
inline KvResidentDecision plan_kv_resident(double eff_vram_gib, int max_ctx, bool kv_q8, int n_sparse_layers,
                                           bool integrated_uma, uint64_t host_pin_cap, int cli_kv_resident,
                                           bool explicit_kv_host_env = false) {
    KvResidentDecision d;
    if (max_ctx <= kKvResidentMinExplicit || n_sparse_layers <= 0) return d;
    d.full_host_bytes = hy4_sparse_kv_bytes(max_ctx, kv_q8, n_sparse_layers);

    if (cli_kv_resident == 0) {
        d.reason = "disabled (--kv-resident 0)";
        return d;
    }
    if (cli_kv_resident > 0) {
        const int aligned = (cli_kv_resident + 255) & ~255;
        const int cells = std::min(max_ctx, std::max(kKvResidentMinExplicit, aligned));
        if (cells >= max_ctx) {
            d.reason = "resident >= ctx (using full VRAM KV)";
            return d;
        }
        if (host_pin_cap > 0 && d.full_host_bytes > host_pin_cap) {
            d.reason = "host pin ceiling too tight";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.vram_res_bytes = hy4_sparse_kv_bytes(cells, kv_q8, n_sparse_layers);
        d.reason = "explicit (--kv-resident)";
        return d;
    }

    // Auto OOTB mode (cli_kv_resident < 0): never override UMA/integrated GPUs or explicit HY4_KV_HOST.
    if (integrated_uma) {
        d.reason = "integrated/UMA";
        return d;
    }
    if (explicit_kv_host_env) {
        d.reason = "explicit HY4_KV_HOST";
        return d;
    }
    if (max_ctx < 131072 || eff_vram_gib <= 0.0) return d;

    const double full_kv_gib = static_cast<double>(d.full_host_bytes) / 1073741824.0;
    // Engage OOTB on tight VRAM discrete cards at >= 128K context:
    //   - full sparse KV+idx >= 18% of effective VRAM (e.g. 8 GB @ 128K even with Q8 KV, 12-16 GB @ 256K, 32 GB @ 512K+)
    //   - or FP16 KV on <= 16.5 GiB discrete card at >= 128K (Q8_0 KV = 1.81 GiB fits in 12-16 GB VRAM via L3 elastic KV!)
    const bool vram_tight = (full_kv_gib >= 0.18 * eff_vram_gib) ||
                            (!kv_q8 && eff_vram_gib <= 16.5 && full_kv_gib >= 1.25);
    if (!vram_tight) {
        d.reason = "vram sufficient (using L3 elastic KV)";
        return d;
    }
    // Require comfortable host pinned headroom (full KV + 2 GiB safety margin) respecting WDDM / TTM / cgroup.
    if (host_pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    const int cells = (eff_vram_gib <= 9.0) ? 4096
                    : (eff_vram_gib <= 13.5 ? kKvResidentAutoSmallCells : kKvResidentAutoMedCells);
    if (cells >= max_ctx) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = hy4_sparse_kv_bytes(cells, kv_q8, n_sparse_layers);
    d.reason = "auto (tight VRAM >=128K ctx)";
    return d;
}

/// Subtract already-pinned host allocations (e.g. --kv-resident full-context KV, host-mapped
/// embed_tokens, tier-1 host experts) from a host-pinning budget so subsequent hipHostRegister
/// chunks stay within Windows WDDM's 50% shared-memory cap and Linux TTM/cgroup ceilings.
inline size_t hy4_remaining_pin_budget(size_t raw_budget, size_t prior_pinned) {
    return (raw_budget > prior_pinned) ? (raw_budget - prior_pinned) : 0;
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// HIP/CUDA-graph-safe coalesced row mirror between VRAM resident cache and device-mapped pinned host cache.
// Copies T rows of `row_u32` uint32 words starting at row `p0_use = p0_dev ? *p0_dev : p0`.
// If `max_pos_clip > 0`, skips any row with `pos >= max_pos_clip` (for chunks straddling the resident boundary).
__global__ void __launch_bounds__(256) k_kv_mirror_rows(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
                                                        int p0, const int* __restrict__ p0_dev, int row_u32,
                                                        int max_pos_clip) {
    const int t = static_cast<int>(blockIdx.x);
    const int p0_u = p0_dev ? *p0_dev : p0;
    const int pos = p0_u + t;
    if (pos < 0 || (max_pos_clip > 0 && pos >= max_pos_clip)) return;
    uint32_t* drow = dst + static_cast<size_t>(pos) * row_u32;
    const uint32_t* srow = src + static_cast<size_t>(pos) * row_u32;
    for (int i = static_cast<int>(threadIdx.x); i < row_u32; i += static_cast<int>(blockDim.x)) {
        drow[i] = srow[i];
    }
}

// Graph-safe mirror for IndexPool `pooled` groups completed by chunk [p0, p0 + T) (exact match to idx::k_idx_pool!).
// Each pooled row is 128 halves = 64 uint32 words.
__global__ void __launch_bounds__(64) k_kv_mirror_pooled(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
                                                         int g_lo, const int* __restrict__ p0_dev, int T_pool,
                                                         int max_grp_clip) {
    int g;
    if (p0_dev) {
        const int p0_u = *p0_dev;
        const int glo = p0_u / 4;
        const int ghi = (p0_u + T_pool) / 4 - 1;
        g = glo + static_cast<int>(blockIdx.x);
        if (g > ghi) return;
    } else {
        g = g_lo + static_cast<int>(blockIdx.x);
    }
    if (g < 0 || (max_grp_clip > 0 && g >= max_grp_clip)) return;
    const int i = static_cast<int>(threadIdx.x);
    dst[static_cast<size_t>(g) * 64 + i] = src[static_cast<size_t>(g) * 64 + i];
}

#endif  // __HIPCC__ || __CUDACC__

}  // namespace hy4
