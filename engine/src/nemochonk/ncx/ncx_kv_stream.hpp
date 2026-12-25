// ncx_kv_stream.hpp - Flash-Next-style --kv-resident streamed host-pinned DSA KV + bulk prompt DMA unstage for NemoChonk.
//
// Because NemoChonk has only 8 sparse DSA attention layers (32 GDP layers are constant-size 15 MiB total) and each
// decode/verify query attends to at most top-k = 2048 selected positions, keeping 128K-1M tokens of KV pinned in VRAM
// consumes 1.25-10 GiB of precious hot-expert VRAM on 8-24 GB GPUs.
//
// With --kv-resident <cells> (auto-engaged OOTB on tight cards at >= 128K context):
//   1. Authoritative full-context K, V, and indexer keys live in pinned, device-mapped host RAM (respecting Windows
//      pin ceilings, Linux cgroup v1/v2 memory.stat, and AMDGPU ttm.pages_limit, with graceful non-fatal fallback).
//   2. A compact VRAM resident cache (floored at kKvResidentMin = 4096 cells = 2x top-k=2048 verify window) serves
//      all short chats (<= resident_cells) at 100% VRAM bandwidth with zero PCIe traffic.
//   3. Prompt append (T > 1) writes into a tiny one-layer VRAM staging pool and flushes to pinned host RAM via a
//      single stream-ordered bulk DMA per array (kv_unstage_to_host, CUDA ON by default, HIP opt-in via NCX_KV_HOST_DMA=1).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

namespace ncx {

inline constexpr int kKvResidentMinCells = 4096;  // 2x DSA_TOPK (2048) verify window floor

/// Switch for bulk stream-ordered prompt DMA unstage (NCX_KV_HOST_DMA=1|0; default ON on CUDA, OFF on HIP).
inline bool kv_host_dma_on(const char* env, bool backend_default) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return backend_default;
}

/// Safe host pinned-memory ceiling in bytes respecting Windows GlobalMemoryStatusEx, Linux cgroup v1/v2 memory.stat,
/// and AMDGPU ttm.pages_limit (on HIP builds).
inline uint64_t kv_host_pin_ceiling_bytes() {
    uint64_t avail = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        // Leave headroom for Windows WDDM / desktop / page-file commit ceilings (55% of available physical RAM)
        avail = (uint64_t)((double)ms.ullAvailPhys * 0.55);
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
        out = (uint64_t)v;
        return true;
    };
    uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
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
        const uint64_t eff_used = cur > reclaimable ? cur - reclaimable : 0;
        const uint64_t cg_avail = lim > eff_used ? (lim - eff_used) : 0;
        if (avail == 0 || cg_avail < avail) avail = cg_avail;
    }
    // Leave 25% host headroom on Linux
    avail = (uint64_t)((double)avail * 0.75);
#if defined(STRATA_USE_HIP)
    // Respect AMDGPU TTM pinned-pages ceiling (/sys/module/ttm/parameters/pages_limit, 4 KiB pages)
    uint64_t ttm_pages = 0;
    if (read_u64("/sys/module/ttm/parameters/pages_limit", ttm_pages) && ttm_pages > 0) {
        const uint64_t ttm_cap = (uint64_t)((double)(ttm_pages * 4096ull) * 0.70);
        if (ttm_cap > 0 && (avail == 0 || ttm_cap < avail)) avail = ttm_cap;
    }
#endif
#endif
    return avail;
}

struct KvStreamDecision {
    bool enabled = false;
    int resident_cells = 0;
    uint64_t full_host_bytes = 0;
    uint64_t vram_res_bytes = 0;
    const char* reason = "off";
};

/// Pure planner deciding whether --kv-resident streamed host-pinned DSA KV activates (explicit or OOTB auto).
/// cli_kv_resident: -1 = auto, 0 = force off, >0 = requested VRAM resident cells.
/// cli_kv_grow: -1 = auto, 0 = force off, 1 = force elastic VMM KV (disables auto kv-resident unless explicit).
inline KvStreamDecision kv_stream_plan(double budget_gib, int max_ctx, size_t kv_row_bytes, int n_dsa_layers,
                                       bool integrated, uint64_t host_pin_cap, int cli_kv_resident, int cli_kv_grow) {
    KvStreamDecision d;
    if (max_ctx <= kKvResidentMinCells || n_dsa_layers <= 0 || kv_row_bytes == 0) return d;
    const uint64_t row_tot = (uint64_t)kv_row_bytes * 2ull + 256ull;  // K + V + indexer key (128 bf16 = 256 B)
    d.full_host_bytes = (uint64_t)n_dsa_layers * (uint64_t)max_ctx * row_tot;

    if (cli_kv_resident == 0) {
        d.reason = "disabled (--kv-resident 0)";
        return d;
    }
    if (cli_kv_resident > 0) {
        const int cells = std::min(max_ctx, std::max(kKvResidentMinCells, (cli_kv_resident + 255) & ~255));
        if (cells >= max_ctx) {
            d.reason = "resident >= ctx (using VRAM KV)";
            return d;
        }
        if (host_pin_cap > 0 && d.full_host_bytes > host_pin_cap) {
            d.reason = "host pin ceiling too tight";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.vram_res_bytes = (uint64_t)n_dsa_layers * (uint64_t)cells * row_tot;
        d.reason = "explicit (--kv-resident)";
        return d;
    }
    // Auto OOTB mode (cli_kv_resident < 0): never override explicit --kv-grow or UMA/integrated GPUs
    if (cli_kv_grow > 0 || integrated) {
        d.reason = integrated ? "integrated/UMA" : "explicit --kv-grow";
        return d;
    }
    if (max_ctx < 131072 || budget_gib <= 0.0) return d;
    const double full_kv_gib = (double)d.full_host_bytes / 1073741824.0;
    // Engage OOTB when full KV would consume >= 18% of VRAM (or >= 1.25 GiB on <= 24.5 GiB cards)
    const bool vram_tight = (full_kv_gib >= 0.18 * budget_gib) || (budget_gib <= 24.5 && full_kv_gib >= 1.25);
    if (!vram_tight) return d;
    // Require comfortable host pinned headroom (full KV + 2 GiB safety margin)
    if (host_pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    const int cells = (budget_gib <= 12.5) ? 8192 : 16384;
    if (cells >= max_ctx) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = (uint64_t)n_dsa_layers * (uint64_t)cells * row_tot;
    d.reason = "auto (tight VRAM long-ctx)";
    return d;
}

/// Per-DSA-layer streamed KV buffers: full authoritative arrays in pinned device-mapped host RAM
/// plus compact VRAM resident prefix cache for [0, resident_cells).
struct KvStreamLayer {
    void* h_kc = nullptr;
    void* h_vc = nullptr;
    void* h_ikc = nullptr;
    void* d_kc_host = nullptr;
    void* d_vc_host = nullptr;
    void* d_ikc_host = nullptr;
    void* d_res_kc = nullptr;
    void* d_res_vc = nullptr;
    void* d_res_ikc = nullptr;
    size_t kv_rb = 0;
    int max_ctx = 0;
    int res_cells = 0;

    bool init(int ctx, int resident_cells, size_t kv_row_bytes, size_t* vram_acct, size_t* host_acct) {
        release();
        max_ctx = ctx;
        res_cells = resident_cells;
        kv_rb = kv_row_bytes;
        const size_t kc_b = (size_t)ctx * kv_rb;
        const size_t ikc_b = (size_t)ctx * 256u;
        const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc(&h_kc, kc_b, flags) != cudaSuccess ||
            cudaHostAlloc(&h_vc, kc_b, flags) != cudaSuccess ||
            cudaHostAlloc(&h_ikc, ikc_b, flags) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_kc_host, h_kc, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_vc_host, h_vc, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_ikc_host, h_ikc, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            release();
            return false;
        }
        const size_t r_kc_b = (size_t)res_cells * kv_rb;
        const size_t r_ikc_b = (size_t)res_cells * 256u;
        if (cudaMalloc(&d_res_kc, r_kc_b) != cudaSuccess ||
            cudaMalloc(&d_res_vc, r_kc_b) != cudaSuccess ||
            cudaMalloc(&d_res_ikc, r_ikc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            release();
            return false;
        }
        if (vram_acct) *vram_acct += 2 * r_kc_b + r_ikc_b;
        if (host_acct) *host_acct += 2 * kc_b + ikc_b;
        return true;
    }

    void release() {
        if (d_res_kc) { cudaFree(d_res_kc); d_res_kc = nullptr; }
        if (d_res_vc) { cudaFree(d_res_vc); d_res_vc = nullptr; }
        if (d_res_ikc) { cudaFree(d_res_ikc); d_res_ikc = nullptr; }
        if (h_kc) { cudaFreeHost(h_kc); h_kc = nullptr; }
        if (h_vc) { cudaFreeHost(h_vc); h_vc = nullptr; }
        if (h_ikc) { cudaFreeHost(h_ikc); h_ikc = nullptr; }
        d_kc_host = d_vc_host = d_ikc_host = nullptr;
        max_ctx = res_cells = 0;
        kv_rb = 0;
    }
};

/// Shared one-layer VRAM staging pool for bulk stream-ordered prompt DMA unstage (kv_unstage_to_host).
struct KvStreamStage {
    void* d_kc = nullptr;
    void* d_vc = nullptr;
    void* d_ikc = nullptr;
    size_t kv_rb = 0;
    int cap_rows = 0;

    bool init(int rows, size_t kv_row_bytes, size_t* vram_acct) {
        release();
        if (rows <= 0 || kv_row_bytes == 0) return false;
        kv_rb = kv_row_bytes;
        cap_rows = rows;
        const size_t kb = (size_t)rows * kv_rb;
        const size_t ikb = (size_t)rows * 256u;
        if (cudaMalloc(&d_kc, kb) != cudaSuccess ||
            cudaMalloc(&d_vc, kb) != cudaSuccess ||
            cudaMalloc(&d_ikc, ikb) != cudaSuccess) {
            (void)cudaGetLastError();
            release();
            return false;
        }
        if (vram_acct) *vram_acct += 2 * kb + ikb;
        return true;
    }

    bool valid() const { return d_kc != nullptr && d_vc != nullptr && d_ikc != nullptr && cap_rows > 0; }

    /// Stream-ordered bulk DMA unstage from one-layer VRAM stage [0, T) to authoritative pinned host [p0, p0 + T),
    /// plus D2D mirror of any rows within [0, resident_cells) into the compact VRAM resident cache.
    void unstage_to_host(const KvStreamLayer& dst, int p0, int T, cudaStream_t st) const {
        const size_t kb = (size_t)T * kv_rb;
        const size_t ikb = (size_t)T * 256u;
        const size_t off_k = (size_t)p0 * kv_rb;
        const size_t off_ik = (size_t)p0 * 256u;
        cudaMemcpyAsync(static_cast<uint8_t*>(dst.h_kc) + off_k, d_kc, kb, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(static_cast<uint8_t*>(dst.h_vc) + off_k, d_vc, kb, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(static_cast<uint8_t*>(dst.h_ikc) + off_ik, d_ikc, ikb, cudaMemcpyDeviceToHost, st);
        if (p0 < dst.res_cells) {
            const int rT = std::min(T, dst.res_cells - p0);
            const size_t rkb = (size_t)rT * kv_rb;
            const size_t rikb = (size_t)rT * 256u;
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_kc) + off_k, d_kc, rkb, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_vc) + off_k, d_vc, rkb, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_ikc) + off_ik, d_ikc, rikb, cudaMemcpyDeviceToDevice, st);
        }
    }

    void release() {
        if (d_kc) { cudaFree(d_kc); d_kc = nullptr; }
        if (d_vc) { cudaFree(d_vc); d_vc = nullptr; }
        if (d_ikc) { cudaFree(d_ikc); d_ikc = nullptr; }
        cap_rows = 0;
        kv_rb = 0;
    }
};

}  // namespace ncx
