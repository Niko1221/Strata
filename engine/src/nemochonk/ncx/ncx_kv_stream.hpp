// ncx_kv_stream.hpp - Flash-Next-style --kv-resident streamed host-pinned DSA KV + lazy host pinning + hot-selected-page
// VRAM cache/ring + bulk prompt DMA unstage for NemoChonk.
//
// Because NemoChonk has only 8 sparse DSA attention layers (32 GDP layers are constant-size 15 MiB total) and each
// decode/verify query attends to at most top-k = 2048 selected positions, keeping 128K-1M tokens of KV pinned in VRAM
// consumes 1.25-10 GiB of precious hot-expert VRAM on 8-24 GB GPUs.
//
// With --kv-resident <cells> (auto-engaged OOTB on tight cards at >= 128K context):
//   1. Authoritative full-context K, V, and indexer keys live in pinned, device-mapped host RAM (respecting Windows
//      pin ceilings, Linux cgroup v1/v2 memory.stat, and AMDGPU ttm.pages_limit, with graceful non-fatal fallback).
//      With STRATA_KV_HOST_LAZY=1 (default ON), only a contiguous host VA range is reserved upfront; physical host RAM
//      is committed & pinned lazily in 8192-cell chunks as context grows, and tail chunks are unpinned on reset().
//   2. A compact VRAM resident buffer (floored at kKvResidentMinCells = 4096 cells = 2x top-k=2048) serves:
//        - Prefix mode (p0 + T <= resident_cells): 100% VRAM bandwidth with zero extra launches or PCIe traffic.
//        - Hot-selected-page VRAM cache/ring (p0 + T > resident_cells): pins sink [0, 64) + clock/ring [64, resident_cells)
//          on-GPU with zero host syncs; only missed pages among DSA top-2048 cross PCIe into d_res_kc/d_res_vc, and
//          attention reads 100% from VRAM with bit-exact parity.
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
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ncx {

inline constexpr int kKvResidentMinCells = 4096;  // 2x DSA_TOPK (2048) verify window floor
inline constexpr int kKvHotSinkSlots = 64;        // attention sink positions [0, 64) pinned in hot cache
inline constexpr int kKvLazyChunkCells = 8192;    // lazy host pin growth granule (exact 4 KiB multiple for all kv_rb)

/// Switch for bulk stream-ordered prompt DMA unstage (NCX_KV_HOST_DMA=1|0; default ON on CUDA, OFF on HIP).
inline bool kv_host_dma_on(const char* env, bool backend_default) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return backend_default;
}

/// Switch for lazy host pinning (STRATA_KV_HOST_LAZY=1|0; default ON).
inline bool kv_host_lazy_on() {
    const char* v = std::getenv("STRATA_KV_HOST_LAZY");
    if (v != nullptr && v[0] == '0') return false;
    return true;
}

/// Linux AMDKFD GPU UTCL2 TLB flush after lazy host-KV chunk registration / post-reset re-registration (#12264):
/// forces a compute-VM TLB invalidation via a >2 MiB device alloc+free (bypasses ROCr SimpleHeap's 2 MiB block cache).
inline bool kv_hip_flush_tlb() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    for (size_t sz : {(size_t)(4u << 20), (size_t)((2u << 20) + (64u << 10))}) {
        void* p = nullptr;
        if (cudaMalloc(&p, sz) == cudaSuccess && p != nullptr) {
            (void)cudaFree(p);
            return true;
        }
        (void)cudaGetLastError();
    }
    static int warned = 0;
    if (warned++ < 4) {
        std::fprintf(stderr, "[kv] warning: GPU TLB flush allocation failed after lazy host KV remap (free VRAM < 2.1 MiB)\n");
    }
    return false;
#else
    return true;
#endif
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
    // Engage OOTB when full KV would consume >= 18% of VRAM (or >= 1.25 GiB on <= 8.5 GiB cards).
    // On 12-24 GB cards at 128K, full BF16 DSA KV is only 1.25 GiB (5-10% of VRAM) and runs at full VRAM
    // speed via --kv-grow elastic VMM; 512K-1M on 24 GB (21-42%) and 256K-1M on 12 GB (21-85%) still auto-engage.
    const bool vram_tight = (full_kv_gib >= 0.18 * budget_gib) || (budget_gib <= 8.5 && full_kv_gib >= 1.25);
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

/// GPU-side metadata for the hot-selected-page VRAM cache/ring (zero host sync during decode/verify).
struct KvHotCacheMeta {
    int32_t cursor;        // clock hand in [kKvHotSinkSlots, res_cells)
    uint32_t epoch;        // monotonically increasing epoch
    int32_t n_misses;      // miss count of the current plan launch
    int32_t pad;
    uint64_t total_hits;   // cumulative VRAM cache hits
    uint64_t total_misses; // cumulative PCIe cache misses
};

/// Per-DSA-layer streamed KV buffers: full authoritative arrays in pinned device-mapped host RAM (lazily pinned by
/// default via STRATA_KV_HOST_LAZY=1) plus compact VRAM hot-selected-page cache/ring of `res_cells` slots.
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

    // Hot-selected-page VRAM cache/ring GPU tables
    int32_t* d_tok_to_slot = nullptr;   // [max_ctx]: token -> VRAM slot in [0, res_cells), or -1
    int32_t* d_slot_tok = nullptr;      // [res_cells]: VRAM slot -> token, or -1
    uint32_t* d_slot_epoch = nullptr;   // [res_cells]: epoch when slot was last pinned
    int32_t* d_remapped_topk = nullptr; // [8 * 2048]: remapped VRAM slot indices for attention
    int32_t* d_miss_tok = nullptr;      // [8 * 2048]: missed host token indices to fetch
    int32_t* d_miss_slot = nullptr;     // [8 * 2048]: destination VRAM slot indices
    KvHotCacheMeta* d_hot_meta = nullptr;

    size_t kv_rb = 0;
    size_t va_kc_bytes = 0;
    size_t va_ikc_bytes = 0;
    int max_ctx = 0;
    int res_cells = 0;
    int idx_cells = 0;  // rows of d_res_ikc: res_cells, or the whole context when idx_vram_on()
    int pinned_cells = 0;
    int base_pinned_cells = 0;
    int prefix_written = 0;
    bool lazy_host = false;
    bool hot_cache_ready = false;
    bool hot_cache_engaged = false;
    size_t unreg_hi_chunks_ = 0;
    bool flush_pending_ = false;

    void mark_flushed() {
        flush_pending_ = false;
        if (lazy_chunks.size() >= unreg_hi_chunks_) unreg_hi_chunks_ = 0;
    }

    struct LazyChunk {
        size_t kc_off, kc_len;
        size_t ikc_off, ikc_len;
        int cells_end;
    };
    std::vector<LazyChunk> lazy_chunks;

    /// The DSA indexer reads every index row at each step, so past res_cells a host index is read whole over PCIe.
    /// Keeping all indexer keys (256 B/cell/layer) in VRAM eliminates host PCIe indexer scans while K/V rows stay streamed.
    /// Default ON unless NCX_KV_IDX_VRAM=0 (zero-env promotion of #12312).
    static bool idx_vram_on() {
        static const bool on = !std::getenv("NCX_KV_IDX_VRAM") || std::atoi(std::getenv("NCX_KV_IDX_VRAM")) != 0;
        return on;
    }
    /// How many of the index rows [p0, p0 + T) also go to d_res_ikc.
    int idx_rows_to_vram(int p0, int T) const {
        if (idx_cells <= res_cells && hot_cache_engaged) return 0;
        return std::max(0, std::min(T, idx_cells - p0));
    }

    static size_t page_align(size_t n) {
        const size_t pg = 4096u;
        return (n + pg - 1u) & ~(pg - 1u);
    }

    static void* va_reserve(size_t bytes) {
        const size_t sz = page_align(bytes);
#if defined(_WIN32)
        return VirtualAlloc(nullptr, sz, MEM_RESERVE, PAGE_NOACCESS);
#else
        void* p = mmap(nullptr, sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
#if defined(MADV_NOHUGEPAGE)
        // Prevent THP promotion/splitting across lazy 8192-cell mprotect/MADV_DONTNEED/hipHostRegister boundaries (#12264).
        (void)madvise(p, sz, MADV_NOHUGEPAGE);
#endif
        return p;
#endif
    }

    static bool va_commit(void* base, size_t off, size_t len) {
        void* p = static_cast<uint8_t*>(base) + off;
#if defined(_WIN32)
        return VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
        if (mprotect(p, len, PROT_READ | PROT_WRITE) != 0) return false;
        // Fault every 4 KiB page into CPU page tables before cudaHostRegister/hipHostRegister so AMDKFD userptr /
        // hmm_range_fault never binds unfaulted pte_none / zero-page entries after mprotect(RW) or MADV_DONTNEED (#12264).
        volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
        for (size_t i = 0; i < len; i += 4096u) vp[i] = 0;
        return true;
#endif
    }

    static void va_decommit(void* base, size_t off, size_t len) {
        void* p = static_cast<uint8_t*>(base) + off;
#if defined(_WIN32)
        (void)VirtualFree(p, len, MEM_DECOMMIT);
#else
        (void)madvise(p, len, MADV_DONTNEED);
        (void)mprotect(p, len, PROT_NONE);
#endif
    }

    static void va_free(void* base, size_t bytes) {
        if (!base) return;
#if defined(_WIN32)
        (void)VirtualFree(base, 0, MEM_RELEASE);
#else
        (void)munmap(base, page_align(bytes));
#endif
    }

    bool init_lazy_host(int ctx, size_t kv_row_bytes) {
        va_kc_bytes = page_align((size_t)ctx * kv_row_bytes);
        va_ikc_bytes = page_align((size_t)ctx * 256u);
        h_kc = va_reserve(va_kc_bytes);
        h_vc = va_reserve(va_kc_bytes);
        h_ikc = va_reserve(va_ikc_bytes);
        if (!h_kc || !h_vc || !h_ikc) {
            va_free(h_kc, va_kc_bytes);
            va_free(h_vc, va_kc_bytes);
            va_free(h_ikc, va_ikc_bytes);
            h_kc = h_vc = h_ikc = nullptr;
            return false;
        }
        lazy_host = true;
        d_kc_host = h_kc;
        d_vc_host = h_vc;
        d_ikc_host = h_ikc;
        pinned_cells = 0;
        unreg_hi_chunks_ = 0;
        flush_pending_ = false;
        // Start with one 8192-cell chunk (80 MiB total across 8 DSA layers) so startup Engine::reset()
        // never churns chunks 1..N through hipHostRegister -> hipHostUnregister -> MADV_DONTNEED (#12264).
        const int init_cells = std::min(ctx, kKvLazyChunkCells);
        if (!ensure_host_pinned(init_cells, /*verify_uva=*/true)) {
            release_host_only();
            return false;
        }
        base_pinned_cells = pinned_cells;
        return true;
    }

    bool ensure_host_pinned(int cells, bool verify_uva = false, bool* defer_flush = nullptr) {
        if (!lazy_host) return true;
        if (cells > max_ctx) cells = max_ctx;
        const size_t prev_chunks = lazy_chunks.size();
        const int target = (cells <= pinned_cells)
            ? pinned_cells
            : std::min(max_ctx, ((cells + kKvLazyChunkCells - 1) / kKvLazyChunkCells) * kKvLazyChunkCells);
        const unsigned rflags = cudaHostRegisterMapped | cudaHostRegisterPortable;
        bool ok = true;
        while (pinned_cells < target) {
            const int c0 = pinned_cells;
            const int c1 = std::min(max_ctx, c0 + kKvLazyChunkCells);
            const size_t kc_off = (size_t)c0 * kv_rb;
            const size_t kc_len = page_align((size_t)(c1 - c0) * kv_rb);
            const size_t ikc_off = (size_t)c0 * 256u;
            const size_t ikc_len = page_align((size_t)(c1 - c0) * 256u);
            if ((kc_off & 4095u) != 0u || (ikc_off & 4095u) != 0u ||
                kc_off + kc_len > va_kc_bytes || ikc_off + ikc_len > va_ikc_bytes) {
                ok = false;
                break;
            }
            if (!va_commit(h_kc, kc_off, kc_len) ||
                !va_commit(h_vc, kc_off, kc_len) ||
                !va_commit(h_ikc, ikc_off, ikc_len)) {
                ok = false;
                break;
            }
            uint8_t* pk = static_cast<uint8_t*>(h_kc) + kc_off;
            uint8_t* pv = static_cast<uint8_t*>(h_vc) + kc_off;
            uint8_t* pik = static_cast<uint8_t*>(h_ikc) + ikc_off;
            if (cudaHostRegister(pk, kc_len, rflags) != cudaSuccess) {
                (void)cudaGetLastError();
                va_decommit(h_kc, kc_off, kc_len);
                va_decommit(h_vc, kc_off, kc_len);
                va_decommit(h_ikc, ikc_off, ikc_len);
                ok = false;
                break;
            }
            if (cudaHostRegister(pv, kc_len, rflags) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaHostUnregister(pk);
                va_decommit(h_kc, kc_off, kc_len);
                va_decommit(h_vc, kc_off, kc_len);
                va_decommit(h_ikc, ikc_off, ikc_len);
                ok = false;
                break;
            }
            if (cudaHostRegister(pik, ikc_len, rflags) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaHostUnregister(pk);
                (void)cudaHostUnregister(pv);
                va_decommit(h_kc, kc_off, kc_len);
                va_decommit(h_vc, kc_off, kc_len);
                va_decommit(h_ikc, ikc_off, ikc_len);
                ok = false;
                break;
            }
            void *dk = nullptr, *dv = nullptr, *dik = nullptr;
            if (cudaHostGetDevicePointer(&dk, pk, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&dv, pv, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&dik, pik, 0) != cudaSuccess ||
                (verify_uva && (dk != pk || dv != pv || dik != pik)) ||
                dk != static_cast<uint8_t*>(d_kc_host) + kc_off ||
                dv != static_cast<uint8_t*>(d_vc_host) + kc_off ||
                dik != static_cast<uint8_t*>(d_ikc_host) + ikc_off) {
                (void)cudaGetLastError();
                (void)cudaHostUnregister(pk);
                (void)cudaHostUnregister(pv);
                (void)cudaHostUnregister(pik);
                va_decommit(h_kc, kc_off, kc_len);
                va_decommit(h_vc, kc_off, kc_len);
                va_decommit(h_ikc, ikc_off, ikc_len);
                ok = false;
                break;
            }
            lazy_chunks.push_back({kc_off, kc_len, ikc_off, ikc_len, c1});
            pinned_cells = c1;
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (lazy_chunks.size() > prev_chunks && (prev_chunks > 0 || prev_chunks < unreg_hi_chunks_)) {
            flush_pending_ = true;
        }
        if (!ok) return false;
        if (flush_pending_) {
            if (defer_flush) {
                *defer_flush = true;
            } else {
                if (!kv_hip_flush_tlb()) return false;
                mark_flushed();
            }
        }
#else
        (void)prev_chunks;
        (void)defer_flush;
        if (!ok) return false;
#endif
        return true;
    }

    size_t reset_host_tail() {
        if (!lazy_host) return 0;
        if (lazy_chunks.size() > 1 && lazy_chunks.size() > unreg_hi_chunks_) {
            unreg_hi_chunks_ = lazy_chunks.size();
        }
        size_t freed = 0;
        while (lazy_chunks.size() > 1) {
            const LazyChunk c = lazy_chunks.back();
            lazy_chunks.pop_back();
            (void)cudaHostUnregister(static_cast<uint8_t*>(h_kc) + c.kc_off);
            (void)cudaHostUnregister(static_cast<uint8_t*>(h_vc) + c.kc_off);
            (void)cudaHostUnregister(static_cast<uint8_t*>(h_ikc) + c.ikc_off);
            va_decommit(h_kc, c.kc_off, c.kc_len);
            va_decommit(h_vc, c.kc_off, c.kc_len);
            va_decommit(h_ikc, c.ikc_off, c.ikc_len);
            freed += 2 * c.kc_len + c.ikc_len;
        }
        pinned_cells = lazy_chunks.empty() ? 0 : lazy_chunks.back().cells_end;
        if (lazy_chunks.size() <= 1) flush_pending_ = false;
        return freed;
    }

    size_t pinned_host_bytes() const {
        return (size_t)pinned_cells * (2u * kv_rb + 256u);
    }

    /// Chunk-boundary-safe async H2D copy from authoritative pinned host [cell0, cell0 + count) to contiguous device buffers.
    /// Splits at kKvLazyChunkCells boundaries when lazy_host is active so every DMA stays within one registered region.
    void copy_host_to_dev(int cell0, int count, void* d_k, void* d_v, void* d_ik, cudaStream_t st) const {
        if (count <= 0 || cell0 < 0 || cell0 >= max_ctx) return;
        const int end = std::min(max_ctx, cell0 + count);
        int cur = cell0;
        while (cur < end) {
            const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : end;
            const int n = std::min(end, chunk_end) - cur;
            const size_t h_koff = (size_t)cur * kv_rb;
            const size_t h_ikoff = (size_t)cur * 256u;
            const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
            const size_t d_ikoff = (size_t)(cur - cell0) * 256u;
            if (d_k) {
                cudaMemcpyAsync(static_cast<uint8_t*>(d_k) + d_koff,
                                static_cast<const uint8_t*>(h_kc) + h_koff,
                                (size_t)n * kv_rb, cudaMemcpyHostToDevice, st);
            }
            if (d_v) {
                cudaMemcpyAsync(static_cast<uint8_t*>(d_v) + d_koff,
                                static_cast<const uint8_t*>(h_vc) + h_koff,
                                (size_t)n * kv_rb, cudaMemcpyHostToDevice, st);
            }
            if (d_ik) {
                cudaMemcpyAsync(static_cast<uint8_t*>(d_ik) + d_ikoff,
                                static_cast<const uint8_t*>(h_ikc) + h_ikoff,
                                (size_t)n * 256u, cudaMemcpyHostToDevice, st);
            }
            cur += n;
        }
    }

    /// Chunk-boundary-safe async D2H copy from contiguous device buffers to authoritative pinned host [cell0, cell0 + count).
    void copy_dev_to_host(int cell0, int count, const void* d_k, const void* d_v, const void* d_ik, cudaStream_t st) const {
        if (count <= 0 || cell0 < 0 || cell0 >= max_ctx) return;
        const int end = std::min(max_ctx, cell0 + count);
        int cur = cell0;
        while (cur < end) {
            const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : end;
            const int n = std::min(end, chunk_end) - cur;
            const size_t h_koff = (size_t)cur * kv_rb;
            const size_t h_ikoff = (size_t)cur * 256u;
            const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
            const size_t d_ikoff = (size_t)(cur - cell0) * 256u;
            if (d_k) {
                cudaMemcpyAsync(static_cast<uint8_t*>(h_kc) + h_koff,
                                static_cast<const uint8_t*>(d_k) + d_koff,
                                (size_t)n * kv_rb, cudaMemcpyDeviceToHost, st);
            }
            if (d_v) {
                cudaMemcpyAsync(static_cast<uint8_t*>(h_vc) + h_koff,
                                static_cast<const uint8_t*>(d_v) + d_koff,
                                (size_t)n * kv_rb, cudaMemcpyDeviceToHost, st);
            }
            if (d_ik) {
                cudaMemcpyAsync(static_cast<uint8_t*>(h_ikc) + h_ikoff,
                                static_cast<const uint8_t*>(d_ik) + d_ikoff,
                                (size_t)n * 256u, cudaMemcpyDeviceToHost, st);
            }
            cur += n;
        }
    }

    bool init(int ctx, int resident_cells, size_t kv_row_bytes, size_t* vram_acct, size_t* host_acct) {
        release();
        max_ctx = ctx;
        res_cells = resident_cells;
        idx_cells = idx_vram_on() ? ctx : resident_cells;
        kv_rb = kv_row_bytes;
        const size_t kc_b = (size_t)ctx * kv_rb;
        const size_t ikc_b = (size_t)ctx * 256u;

        bool host_ok = false;
        if (kv_host_lazy_on() && ctx > kKvLazyChunkCells) {
            host_ok = init_lazy_host(ctx, kv_row_bytes);
        }
        if (!host_ok) {
            lazy_host = false;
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
            pinned_cells = ctx;
            base_pinned_cells = ctx;
        }

        const size_t r_kc_b = (size_t)res_cells * kv_rb;
        size_t r_ikc_b = (size_t)idx_cells * 256u;
        if (cudaMalloc(&d_res_kc, r_kc_b) != cudaSuccess ||
            cudaMalloc(&d_res_vc, r_kc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            release();
            return false;
        }
        if (cudaMalloc(&d_res_ikc, r_ikc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            if (idx_cells > res_cells) {
                idx_cells = res_cells;
                r_ikc_b = (size_t)idx_cells * 256u;
                if (cudaMalloc(&d_res_ikc, r_ikc_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    release();
                    return false;
                }
            } else {
                release();
                return false;
            }
        }
        size_t hot_meta_bytes = 0;
        const size_t tts_b = (size_t)ctx * sizeof(int32_t);
        const size_t st_b = (size_t)res_cells * sizeof(int32_t);
        const size_t se_b = (size_t)res_cells * sizeof(uint32_t);
        const size_t rm_b = (size_t)8 * 2048u * sizeof(int32_t);
        if (cudaMalloc(&d_tok_to_slot, tts_b) == cudaSuccess &&
            cudaMalloc(&d_slot_tok, st_b) == cudaSuccess &&
            cudaMalloc(&d_slot_epoch, se_b) == cudaSuccess &&
            cudaMalloc(&d_remapped_topk, rm_b) == cudaSuccess &&
            cudaMalloc(&d_miss_tok, rm_b) == cudaSuccess &&
            cudaMalloc(&d_miss_slot, rm_b) == cudaSuccess &&
            cudaMalloc(&d_hot_meta, sizeof(KvHotCacheMeta)) == cudaSuccess) {
            hot_cache_ready = true;
            hot_meta_bytes = tts_b + st_b + se_b + 3u * rm_b + sizeof(KvHotCacheMeta);
            (void)cudaMemset(d_tok_to_slot, 0xFF, tts_b);
            (void)cudaMemset(d_slot_tok, 0xFF, st_b);
            (void)cudaMemset(d_slot_epoch, 0, se_b);
            KvHotCacheMeta z{};
            z.cursor = kKvHotSinkSlots < res_cells ? kKvHotSinkSlots : 0;
            (void)cudaMemcpy(d_hot_meta, &z, sizeof(z), cudaMemcpyHostToDevice);
        } else {
            (void)cudaGetLastError();
            free_hot_meta();
        }
        if (vram_acct) *vram_acct += 2 * r_kc_b + r_ikc_b + hot_meta_bytes;
        if (host_acct) *host_acct += pinned_host_bytes();
        return true;
    }

    void reset_hot_cache(cudaStream_t st) {
        prefix_written = 0;
        hot_cache_engaged = false;
        if (!hot_cache_ready) return;
        (void)cudaMemsetAsync(d_tok_to_slot, 0xFF, (size_t)max_ctx * sizeof(int32_t), st);
        (void)cudaMemsetAsync(d_slot_tok, 0xFF, (size_t)res_cells * sizeof(int32_t), st);
        (void)cudaMemsetAsync(d_slot_epoch, 0, (size_t)res_cells * sizeof(uint32_t), st);
        KvHotCacheMeta z{};
        z.cursor = kKvHotSinkSlots < res_cells ? kKvHotSinkSlots : 0;
        (void)cudaMemcpyAsync(d_hot_meta, &z, sizeof(z), cudaMemcpyHostToDevice, st);
    }

    void read_hot_stats(uint64_t& hits, uint64_t& misses) const {
        hits = misses = 0;
        if (!hot_cache_ready || !d_hot_meta) return;
        KvHotCacheMeta m{};
        if (cudaMemcpy(&m, d_hot_meta, sizeof(m), cudaMemcpyDeviceToHost) == cudaSuccess) {
            hits = m.total_hits;
            misses = m.total_misses;
        }
    }

    void free_hot_meta() {
        if (d_tok_to_slot) { cudaFree(d_tok_to_slot); d_tok_to_slot = nullptr; }
        if (d_slot_tok) { cudaFree(d_slot_tok); d_slot_tok = nullptr; }
        if (d_slot_epoch) { cudaFree(d_slot_epoch); d_slot_epoch = nullptr; }
        if (d_remapped_topk) { cudaFree(d_remapped_topk); d_remapped_topk = nullptr; }
        if (d_miss_tok) { cudaFree(d_miss_tok); d_miss_tok = nullptr; }
        if (d_miss_slot) { cudaFree(d_miss_slot); d_miss_slot = nullptr; }
        if (d_hot_meta) { cudaFree(d_hot_meta); d_hot_meta = nullptr; }
        hot_cache_ready = false;
        hot_cache_engaged = false;
    }

    void release_host_only() {
        if (lazy_host) {
            for (const auto& c : lazy_chunks) {
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_kc) + c.kc_off);
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_vc) + c.kc_off);
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_ikc) + c.ikc_off);
            }
            lazy_chunks.clear();
            va_free(h_kc, va_kc_bytes);
            va_free(h_vc, va_kc_bytes);
            va_free(h_ikc, va_ikc_bytes);
            h_kc = h_vc = h_ikc = nullptr;
            va_kc_bytes = va_ikc_bytes = 0;
            lazy_host = false;
        } else {
            if (h_kc) { cudaFreeHost(h_kc); h_kc = nullptr; }
            if (h_vc) { cudaFreeHost(h_vc); h_vc = nullptr; }
            if (h_ikc) { cudaFreeHost(h_ikc); h_ikc = nullptr; }
        }
        d_kc_host = d_vc_host = d_ikc_host = nullptr;
        pinned_cells = base_pinned_cells = 0;
        unreg_hi_chunks_ = 0;
        flush_pending_ = false;
    }

    void release() {
        free_hot_meta();
        if (d_res_kc) { cudaFree(d_res_kc); d_res_kc = nullptr; }
        if (d_res_vc) { cudaFree(d_res_vc); d_res_vc = nullptr; }
        if (d_res_ikc) { cudaFree(d_res_ikc); d_res_ikc = nullptr; }
        release_host_only();
        max_ctx = res_cells = idx_cells = prefix_written = 0;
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
    /// plus D2D mirror of any rows within [0, resident_cells) while in prefix mode (!hot_cache_engaged).
    void unstage_to_host(const KvStreamLayer& dst, int p0, int T, cudaStream_t st) const {
        dst.copy_dev_to_host(p0, T, d_kc, d_vc, d_ikc, st);
        if (!dst.hot_cache_engaged && p0 < dst.res_cells) {
            const int rT = std::min(T, dst.res_cells - p0);
            const size_t off_k = (size_t)p0 * kv_rb;
            const size_t rkb = (size_t)rT * kv_rb;
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_kc) + off_k, d_kc, rkb, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_vc) + off_k, d_vc, rkb, cudaMemcpyDeviceToDevice, st);
        }
        if (const int iT = dst.idx_rows_to_vram(p0, T); iT > 0)
            cudaMemcpyAsync(static_cast<uint8_t*>(dst.d_res_ikc) + (size_t)p0 * 256u, d_ikc, (size_t)iT * 256u, cudaMemcpyDeviceToDevice, st);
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
