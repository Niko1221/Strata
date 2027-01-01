// SPDX-License-Identifier: MIT
// sy_kv_resident.h - Explicit & auto-engaged --kv-resident <cells> dual-tier sparse KV cache
// for Hy4.1-Flash Intel Arc SYCL (Xe2 bmg-g31/bmg-g21 & Alchemist/spir64):
//   - Authoritative full-context sparse KV lives in Host USM (`sycl::malloc_host`, directly GPU-readable).
//   - A hot VRAM window (`kcache_res`) of `cells` tokens serves short/medium chats (<= cells) at 100% VRAM
//     bandwidth while asynchronously mirroring newly written rows to Host USM (SYCL command_graph safe!).
//   - Uses a tiny flat uint32_t `REQD_SG32` mirror kernel for T <= 8 / command_graph capture (0 B register spills
//     on Xe2 GRF128!) and a single `Q().memcpy` for bulk prefill chunks T > 8.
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

#include "sy_common.h"
#include "sy_xe2_mla.hpp"

namespace hy4s {

inline constexpr int kSyKvResidentMinExplicit = 256;
inline constexpr int kSyKvResidentB580Cells = 8192;
inline constexpr int kSyKvResidentMedCells = 16384;

/// Safe Host USM pinned-memory ceiling respecting Windows GlobalMemoryStatusEx (55%) and
/// Linux MemAvailable + cgroup v1/v2 memory.stat (crediting reclaimable file cache, 75%).
inline uint64_t sy_host_pin_ceiling_bytes() {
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
#endif
    return avail;
}

struct SyKvResidentDecision {
    bool enabled = false;
    int resident_cells = 0;
    uint64_t full_host_bytes = 0;
    uint64_t vram_res_bytes = 0;
    const char* reason = "off";
};

inline uint64_t sy_sparse_kv_bytes(int positions, int kv_fmt, int n_sparse_layers = 12) {
    if (positions <= 0 || n_sparse_layers <= 0) return 0;
    const int slots = ((positions + 8 + 15) / 16) * 16;
    return static_cast<uint64_t>(n_sparse_layers) * mla_cache_bytes_fmt(slots, kv_fmt);
}

/// Pure planner deciding whether --kv-resident dual-tier Host USM + hot VRAM window activates on SYCL.
///   cli_kv_resident: -1 = auto, 0 = force off, >0 = explicit VRAM window cells.
///   cli_kv_host_above: >= 0 if user explicitly passed --kv-host-above (defers auto unless --kv-resident explicit).
inline SyKvResidentDecision plan_sy_kv_resident(size_t global_mem, int max_ctx, int kv_fmt, int n_sparse_layers,
                                                uint64_t host_pin_cap, int cli_kv_resident, int cli_kv_host_above = -1) {
    SyKvResidentDecision d;
    if (max_ctx <= kSyKvResidentMinExplicit || n_sparse_layers <= 0) return d;
    d.full_host_bytes = sy_sparse_kv_bytes(max_ctx, kv_fmt, n_sparse_layers);

    if (cli_kv_resident == 0) {
        d.reason = "disabled (--kv-resident 0)";
        return d;
    }
    if (cli_kv_resident > 0) {
        const int aligned = (cli_kv_resident + 255) & ~255;
        const int cells = std::min(max_ctx, std::max(kSyKvResidentMinExplicit, aligned));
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
        d.vram_res_bytes = sy_sparse_kv_bytes(cells, kv_fmt, n_sparse_layers);
        d.reason = "explicit (--kv-resident)";
        return d;
    }

    // Auto OOTB mode: respect explicit --kv-host-above if user set it
    if (cli_kv_host_above >= 0) {
        d.reason = "explicit --kv-host-above";
        return d;
    }
    if (max_ctx < 131072 || global_mem == 0) return d;

    const double vram_gib = static_cast<double>(global_mem) / 1073741824.0;
    const double full_kv_gib = static_cast<double>(d.full_host_bytes) / 1073741824.0;
    // M3 alignment:
    //   - 24 GB B60 (>= 21 GiB) and 32 GB B70 keep full VRAM KV at <= 128K; auto-engage at >= 256K or >= 18% VRAM.
    //   - 12 GB B580 (~11.6 GiB) and 16 GB A770 (~15.2 GiB) auto-engage at >= 128K!
    const bool tight_card = (global_mem < (21ull << 30)) || (full_kv_gib >= 0.18 * vram_gib);
    if (!tight_card) {
        d.reason = "vram sufficient (full VRAM KV)";
        return d;
    }
    if (host_pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    const int cells = (global_mem < (15ull << 30)) ? kSyKvResidentB580Cells : kSyKvResidentMedCells;
    if (cells >= max_ctx) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = sy_sparse_kv_bytes(cells, kv_fmt, n_sparse_layers);
    d.reason = (global_mem < (15ull << 30)) ? "auto (12GB B580 >=128K ctx)" : "auto (tight VRAM >=128K ctx)";
    return d;
}

/// Ultra-low-register `REQD_SG32` row mirror (0 B GRF spill on Xe2 GRF128!).
/// Mirrors `T` rows of `row_bytes` (multiple of 4: 1152 FP16, 672 Q8_0, 416 Q4_0) from `src` to `dst`.
/// Uses `d_step` when capturing a SYCL command_graph, or host `p0_host` in eager mode.
/// For eager bulk chunks `T > 8` without clip ambiguity, uses a single stream-ordered `Q().memcpy`.
inline void kv_mirror_rows_sycl(void* dst_base, const void* src_base, int p0_host, const StepParams* d_step,
                                int T, size_t row_bytes, int max_pos_clip = 0) {
    if (!dst_base || !src_base || T <= 0 || row_bytes == 0) return;
    if (!d_step && T > 8) {
        int count = T;
        if (max_pos_clip > 0) {
            if (p0_host >= max_pos_clip) return;
            count = std::min(T, max_pos_clip - p0_host);
        }
        const size_t off = static_cast<size_t>(p0_host) * row_bytes;
        const size_t nbytes = static_cast<size_t>(count) * row_bytes;
        Q().memcpy(static_cast<uint8_t*>(dst_base) + off, static_cast<const uint8_t*>(src_base) + off, nbytes);
        return;
    }
    const int row_u32 = static_cast<int>(row_bytes >> 2);
    uint32_t* dst = static_cast<uint32_t*>(dst_base);
    const uint32_t* src = static_cast<const uint32_t*>(src_base);
    Q().parallel_for(NR(static_cast<size_t>(T), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int t = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int p0 = d_step ? d_step->p0 : p0_host;
        const int pos = p0 + t;
        if (pos < 0 || (max_pos_clip > 0 && pos >= max_pos_clip)) return;
        uint32_t* drow = dst + static_cast<size_t>(pos) * row_u32;
        const uint32_t* srow = src + static_cast<size_t>(pos) * row_u32;
        for (int i = tid; i < row_u32; i += 256) {
            drow[i] = srow[i];
        }
    });
}

}  // namespace hy4s
