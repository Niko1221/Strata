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
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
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
#include <cerrno>
#include <cstring>
#include <fcntl.h>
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

/// Switch for E12 DSA-indexed cold-KV SSD spill tier (NCX_KV_SSD_SPILL=1|0; default ON).
inline bool kv_ssd_spill_enabled_env() {
    const char* v = std::getenv("NCX_KV_SSD_SPILL");
    if (v != nullptr && v[0] == '0') return false;
    return true;
}

/// Optional host-RAM cap override in MiB for deterministic E12 SSD spill testing (NCX_KV_SSD_SPILL_CAP_MIB).
inline uint64_t kv_ssd_spill_cap_override_bytes() {
    const char* v = std::getenv("NCX_KV_SSD_SPILL_CAP_MIB");
    if (!v || !v[0]) return 0;
    const long long mib = std::atoll(v);
    return (mib > 0) ? (uint64_t)mib * 1048576ull : 0;
}

/// Cross-platform auto-cleaned temporary file backing E12 cold KV rows [ram_cells, max_ctx) on SSD.
/// Layout: cold K rows at [0, cold_cells * kv_rb), cold V rows at [cold_cells * kv_rb, 2 * cold_cells * kv_rb).
/// Sparse on disk (zero blocks allocated until cold rows are actually written); unlinked/DELETE_ON_CLOSE immediately.
struct KvSsdSpillFile {
#if defined(_WIN32)
    HANDLE fh = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    int cold_cells = 0;
    size_t kv_rb = 0;
    uint64_t cold_k_bytes = 0;

    KvSsdSpillFile() = default;
    ~KvSsdSpillFile() { close(); }
    KvSsdSpillFile(const KvSsdSpillFile&) = delete;
    KvSsdSpillFile& operator=(const KvSsdSpillFile&) = delete;
    KvSsdSpillFile(KvSsdSpillFile&& o) noexcept { move_from(std::move(o)); }
    KvSsdSpillFile& operator=(KvSsdSpillFile&& o) noexcept {
        if (this != &o) {
            close();
            move_from(std::move(o));
        }
        return *this;
    }

    void move_from(KvSsdSpillFile&& o) noexcept {
#if defined(_WIN32)
        fh = o.fh;
        o.fh = INVALID_HANDLE_VALUE;
#else
        fd = o.fd;
        o.fd = -1;
#endif
        cold_cells = o.cold_cells;
        kv_rb = o.kv_rb;
        cold_k_bytes = o.cold_k_bytes;
        o.cold_cells = 0;
        o.kv_rb = 0;
        o.cold_k_bytes = 0;
    }

    bool is_open() const {
#if defined(_WIN32)
        return fh != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

    static std::string resolve_dir() {
        if (const char* d = std::getenv("STRATA_KV_SPILL_DIR"); d && d[0]) return d;
#if defined(_WIN32)
        char buf[MAX_PATH] = {};
        DWORD n = GetTempPathA(MAX_PATH, buf);
        if (n > 0 && n < MAX_PATH) return std::string(buf, n);
        return ".";
#else
        if (const char* d = std::getenv("TMPDIR"); d && d[0]) return d;
        return "/tmp";
#endif
    }

    bool open(int n_cold_cells, size_t row_bytes) {
        close();
        if (n_cold_cells <= 0 || row_bytes == 0) return false;
        cold_cells = n_cold_cells;
        kv_rb = row_bytes;
        cold_k_bytes = (uint64_t)cold_cells * (uint64_t)kv_rb;
        const std::string dir = resolve_dir();
#if defined(_WIN32)
        char tmp_path[MAX_PATH] = {};
        if (GetTempFileNameA(dir.c_str(), "nck", 0, tmp_path) == 0) return false;
        fh = CreateFileA(tmp_path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            (void)DeleteFileA(tmp_path);
            return false;
        }
        return true;
#else
        std::string tmpl = dir;
        if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
        tmpl += "strata_ncx_kv_XXXXXX";
        std::vector<char> path(tmpl.begin(), tmpl.end());
        path.push_back('\0');
        fd = ::mkstemp(path.data());
        if (fd < 0) return false;
        (void)::unlink(path.data());  // auto-cleaned by kernel even on SIGKILL
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (fh != INVALID_HANDLE_VALUE) {
            (void)CloseHandle(fh);
            fh = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            (void)::close(fd);
            fd = -1;
        }
#endif
        cold_cells = 0;
        kv_rb = 0;
        cold_k_bytes = 0;
    }

    bool pwrite_exact(uint64_t off, const void* src, size_t bytes) const {
        if (!is_open() || bytes == 0) return is_open();
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < bytes) {
            const size_t rem = bytes - done;
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t cur = off + (uint64_t)done;
            ov.Offset = (DWORD)(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(cur >> 32);
            const DWORD chunk = (DWORD)std::min<size_t>(rem, 1u << 30);
            DWORD nw = 0;
            if (!WriteFile(fh, p + done, chunk, &nw, &ov) || nw == 0) return false;
            done += (size_t)nw;
#else
            const ssize_t nw = ::pwrite(fd, p + done, rem, (off_t)(off + (uint64_t)done));
            if (nw < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (nw == 0) return false;
            done += (size_t)nw;
#endif
        }
        return true;
    }

    bool pread_exact(uint64_t off, void* dst, size_t bytes) const {
        if (!is_open() || bytes == 0) return is_open();
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < bytes) {
            const size_t rem = bytes - done;
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t cur = off + (uint64_t)done;
            ov.Offset = (DWORD)(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(cur >> 32);
            const DWORD chunk = (DWORD)std::min<size_t>(rem, 1u << 30);
            DWORD nr = 0;
            if (!ReadFile(fh, p + done, chunk, &nr, &ov) || nr == 0) return false;
            done += (size_t)nr;
#else
            const ssize_t nr = ::pread(fd, p + done, rem, (off_t)(off + (uint64_t)done));
            if (nr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (nr == 0) return false;
            done += (size_t)nr;
#endif
        }
        return true;
    }

    bool write_rows(int cold_idx, int count, const void* src_k, const void* src_v) const {
        if (count <= 0) return true;
        if (cold_idx < 0 || cold_idx + count > cold_cells) return false;
        const uint64_t k_off = (uint64_t)cold_idx * (uint64_t)kv_rb;
        const size_t nb = (size_t)count * kv_rb;
        if (src_k && !pwrite_exact(k_off, src_k, nb)) return false;
        if (src_v && !pwrite_exact(cold_k_bytes + k_off, src_v, nb)) return false;
        return true;
    }

    bool read_rows(int cold_idx, int count, void* dst_k, void* dst_v) const {
        if (count <= 0) return true;
        if (cold_idx < 0 || cold_idx + count > cold_cells) return false;
        const uint64_t k_off = (uint64_t)cold_idx * (uint64_t)kv_rb;
        const size_t nb = (size_t)count * kv_rb;
        if (dst_k && !pread_exact(k_off, dst_k, nb)) return false;
        if (dst_v && !pread_exact(cold_k_bytes + k_off, dst_v, nb)) return false;
        return true;
    }
};

/// Shared one-layer E12 staging pool (~4 MiB VRAM + double-buffered pinned host RAM across all 8 DSA layers)
/// for pipelined cold KV spills and 4-worker concurrent coalesced DSA top-K SSD miss fetches into VRAM.
struct KvSsdStage {
    static constexpr int kMaxMissBatch = 8 * 2048;
    static constexpr int kRunCapRows = 256;
    static constexpr int kMaxReadWorkers = 4;

    struct SsdRun {
        int32_t tok0 = 0;
        int run_len = 0;
        size_t beg = 0;
        size_t end = 0;
    };

    uint8_t* h_k = nullptr;
    uint8_t* h_v = nullptr;
    uint8_t* h_k2 = nullptr;
    uint8_t* h_v2 = nullptr;
    cudaEvent_t dma_ev[2] = {nullptr, nullptr};
    void* d_k = nullptr;
    void* d_v = nullptr;
    int32_t* h_miss_tok = nullptr;
    int32_t* h_n_misses = nullptr;
    std::vector<uint8_t> run_k;
    std::vector<uint8_t> run_v;
    std::vector<uint8_t> w_run_k[kMaxReadWorkers];
    std::vector<uint8_t> w_run_v[kMaxReadWorkers];
    std::vector<std::pair<int32_t, int32_t>> ssd_work;
    std::vector<SsdRun> ssd_runs;
    size_t kv_rb = 0;
    int cap_rows = 0;

    // Persistent 3-helper-thread read pool (+ caller = 4 concurrent pread workers).
    std::mutex r_mu;
    std::condition_variable r_cv;
    std::condition_variable r_done_cv;
    std::vector<std::thread> r_threads;
    bool r_stop = false;
    uint64_t r_epoch = 0;
    int r_active = 0;
    std::atomic<size_t> r_next_run{0};
    std::atomic<bool> r_ok{true};
    const KvSsdSpillFile* r_cur_file = nullptr;
    int r_cur_ram_cells = 0;

    bool init(int rows, size_t row_bytes, size_t* vram_acct, size_t* host_acct) {
        release();
        if (rows <= 0 || row_bytes == 0) return false;
        cap_rows = rows;
        kv_rb = row_bytes;
        const size_t buf_b = (size_t)rows * kv_rb;
        if (cudaHostAlloc(&h_k, buf_b, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_v, buf_b, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_k2, buf_b, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_v2, buf_b, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_miss_tok, (size_t)kMaxMissBatch * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_n_misses, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_k, buf_b) != cudaSuccess ||
            cudaMalloc(&d_v, buf_b) != cudaSuccess) {
            (void)cudaGetLastError();
            release();
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&dma_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                dma_ev[i] = nullptr;
            }
        }
        run_k.resize((size_t)kRunCapRows * kv_rb);
        run_v.resize((size_t)kRunCapRows * kv_rb);
        ssd_work.reserve((size_t)rows);
        ssd_runs.reserve(256);
        if (vram_acct) *vram_acct += 2u * buf_b;
        if (host_acct) *host_acct += 4u * buf_b + (size_t)kMaxMissBatch * sizeof(int32_t) + sizeof(int32_t);
        return true;
    }

    bool valid() const { return h_k != nullptr && h_v != nullptr && d_k != nullptr && d_v != nullptr && cap_rows > 0; }

    bool execute_ssd_run(int wid, const KvSsdSpillFile& file, int ram_cells, const SsdRun& r) {
        const size_t need = (size_t)r.run_len * kv_rb;
        auto& rk = (wid == 0) ? run_k : w_run_k[wid];
        auto& rv = (wid == 0) ? run_v : w_run_v[wid];
        if (rk.size() < need) rk.resize(need);
        if (rv.size() < need) rv.resize(need);
        if (!file.read_rows(r.tok0 - ram_cells, r.run_len, rk.data(), rv.data())) return false;
        for (size_t j = r.beg; j < r.end; ++j) {
            const int off_in_run = ssd_work[j].first - r.tok0;
            const int dst_slot = ssd_work[j].second;
            std::memcpy(h_k + (size_t)dst_slot * kv_rb, rk.data() + (size_t)off_in_run * kv_rb, kv_rb);
            std::memcpy(h_v + (size_t)dst_slot * kv_rb, rv.data() + (size_t)off_in_run * kv_rb, kv_rb);
        }
        return true;
    }

    void read_worker_loop(int wid) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(r_mu);
                r_cv.wait(lk, [this, seen] { return r_stop || r_epoch != seen; });
                if (r_stop) return;
                seen = r_epoch;
            }
            const size_t nr = ssd_runs.size();
            for (size_t idx; (idx = r_next_run.fetch_add(1, std::memory_order_relaxed)) < nr;) {
                if (!execute_ssd_run(wid, *r_cur_file, r_cur_ram_cells, ssd_runs[idx]))
                    r_ok.store(false, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(r_mu);
            if (--r_active == 0) r_done_cv.notify_one();
        }
    }

    bool run_ssd_reads_parallel(const KvSsdSpillFile& file, int ram_cells) {
        const size_t nr = ssd_runs.size();
        if (nr == 0) return true;
        if (nr == 1) return execute_ssd_run(0, file, ram_cells, ssd_runs[0]);
        if (r_threads.empty()) {
            r_threads.reserve(kMaxReadWorkers - 1);
            for (int w = 1; w < kMaxReadWorkers; ++w)
                r_threads.emplace_back([this, w] { read_worker_loop(w); });
        }
        r_cur_file = &file;
        r_cur_ram_cells = ram_cells;
        r_next_run.store(0, std::memory_order_relaxed);
        r_ok.store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(r_mu);
            r_active = (int)r_threads.size();
            ++r_epoch;
        }
        r_cv.notify_all();
        for (size_t idx; (idx = r_next_run.fetch_add(1, std::memory_order_relaxed)) < nr;) {
            if (!execute_ssd_run(0, file, ram_cells, ssd_runs[idx]))
                r_ok.store(false, std::memory_order_relaxed);
        }
        std::unique_lock<std::mutex> lk(r_mu);
        r_done_cv.wait(lk, [this] { return r_active == 0; });
        return r_ok.load(std::memory_order_relaxed);
    }

    void release() {
        if (!r_threads.empty()) {
            {
                std::lock_guard<std::mutex> lk(r_mu);
                r_stop = true;
            }
            r_cv.notify_all();
            for (auto& t : r_threads) if (t.joinable()) t.join();
            r_threads.clear();
            r_stop = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (dma_ev[i]) { (void)cudaEventDestroy(dma_ev[i]); dma_ev[i] = nullptr; }
        }
        if (h_k) { cudaFreeHost(h_k); h_k = nullptr; }
        if (h_v) { cudaFreeHost(h_v); h_v = nullptr; }
        if (h_k2) { cudaFreeHost(h_k2); h_k2 = nullptr; }
        if (h_v2) { cudaFreeHost(h_v2); h_v2 = nullptr; }
        if (h_miss_tok) { cudaFreeHost(h_miss_tok); h_miss_tok = nullptr; }
        if (h_n_misses) { cudaFreeHost(h_n_misses); h_n_misses = nullptr; }
        if (d_k) { cudaFree(d_k); d_k = nullptr; }
        if (d_v) { cudaFree(d_v); d_v = nullptr; }
        run_k.clear();
        run_v.clear();
        for (int w = 0; w < kMaxReadWorkers; ++w) { w_run_k[w].clear(); w_run_v[w].clear(); }
        ssd_work.clear();
        ssd_runs.clear();
        cap_rows = 0;
        kv_rb = 0;
    }

    ~KvSsdStage() { release(); }
};

struct KvStreamDecision {
    bool enabled = false;
    bool ssd_spill = false;       // E12: cold KV rows [ram_cells, max_ctx) spill to SSD; only DSA top-K misses read back
    int resident_cells = 0;
    int ram_cells = 0;            // K/V cells backed by pinned Host RAM (== max_ctx when !ssd_spill; < max_ctx when ssd_spill)
    uint64_t full_host_bytes = 0;
    uint64_t ram_host_bytes = 0;
    uint64_t ssd_max_bytes = 0;
    uint64_t vram_res_bytes = 0;
    const char* reason = "off";
};

/// Pure planner deciding whether --kv-resident streamed host-pinned DSA KV (and E12 cold-KV SSD spill) activates.
/// cli_kv_resident: -1 = auto, 0 = force off, >0 = requested VRAM resident cells.
/// cli_kv_grow: -1 = auto, 0 = force off, 1 = force elastic VMM KV (disables auto kv-resident unless explicit).
inline KvStreamDecision kv_stream_plan(double budget_gib, int max_ctx, size_t kv_row_bytes, int n_dsa_layers,
                                       bool integrated, uint64_t host_pin_cap, int cli_kv_resident, int cli_kv_grow) {
    KvStreamDecision d;
    if (max_ctx <= kKvResidentMinCells || n_dsa_layers <= 0 || kv_row_bytes == 0) return d;
    const uint64_t kv_pair_b = (uint64_t)kv_row_bytes * 2ull;
    const uint64_t row_tot = kv_pair_b + 256ull;  // K + V + indexer key (128 bf16 = 256 B)
    d.full_host_bytes = (uint64_t)n_dsa_layers * (uint64_t)max_ctx * row_tot;
    const uint64_t ikc_tot_bytes = (uint64_t)n_dsa_layers * (uint64_t)max_ctx * 256ull;
    const uint64_t per_cell_kv_all = (uint64_t)n_dsa_layers * kv_pair_b;

    auto plan_ssd_spill = [&](int cells, const char* why) -> KvStreamDecision {
        KvStreamDecision s;
        if (!kv_ssd_spill_enabled_env() || host_pin_cap == 0 || per_cell_kv_all == 0) {
            s.full_host_bytes = d.full_host_bytes;
            s.reason = why;
            return s;
        }
        // Keep 70% of available host pin ceiling for K/V rows (reserve 30% + indexer keys for OS/staging).
        const uint64_t kv_budget = (host_pin_cap > ikc_tot_bytes)
            ? (uint64_t)((double)(host_pin_cap - ikc_tot_bytes) * 0.70)
            : 0ull;
        int fit_ram = (int)(kv_budget / per_cell_kv_all);
        fit_ram = (fit_ram / 256) * 256;
        if (fit_ram >= max_ctx) fit_ram = std::max(0, max_ctx - 256);
        if (fit_ram < 0) fit_ram = 0;
        s.enabled = true;
        s.ssd_spill = true;
        s.resident_cells = cells;
        s.ram_cells = fit_ram;
        s.full_host_bytes = d.full_host_bytes;
        s.ram_host_bytes = (uint64_t)fit_ram * per_cell_kv_all + ikc_tot_bytes;
        s.ssd_max_bytes = (uint64_t)(max_ctx - fit_ram) * per_cell_kv_all;
        s.vram_res_bytes = (uint64_t)n_dsa_layers * (uint64_t)cells * row_tot;
        s.reason = why;
        return s;
    };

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
            if (kv_ssd_spill_enabled_env()) {
                return plan_ssd_spill(cells, "explicit + E12 cold-KV SSD spill");
            }
            d.reason = "host pin ceiling too tight";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.ram_cells = max_ctx;
        d.ram_host_bytes = d.full_host_bytes;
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
    const int cells = (budget_gib <= 12.5) ? 8192 : 16384;
    if (cells >= max_ctx) return d;
    // Require comfortable host pinned headroom (full KV + 2 GiB safety margin); otherwise engage E12 cold-KV SSD spill!
    if (host_pin_cap < d.full_host_bytes + (2ull << 30)) {
        if (kv_ssd_spill_enabled_env() && host_pin_cap > 0) {
            return plan_ssd_spill(cells, "auto (tight VRAM+RAM -> E12 cold-KV SSD spill)");
        }
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    d.enabled = true;
    d.resident_cells = cells;
    d.ram_cells = max_ctx;
    d.ram_host_bytes = d.full_host_bytes;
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
    int ram_cells = 0;  // E12: K/V cells in pinned Host RAM (== max_ctx when !ssd_spill; < max_ctx when ssd_spill)
    int pinned_cells = 0;
    int base_pinned_cells = 0;
    int prefix_written = 0;
    bool lazy_host = false;
    bool ssd_spill = false;
    KvSsdSpillFile ssd_file;
    mutable uint64_t ssd_write_rows_cnt = 0;
    mutable uint64_t ssd_read_rows_cnt = 0;
    mutable uint64_t ssd_read_calls_cnt = 0;
    mutable uint64_t ssd_full_scan_rows_equiv = 0;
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
#if defined(MADV_NOHUGEPAGE)
        // Re-assert MADV_NOHUGEPAGE on every newly committed slice so THP=always never promotes split VMAs (#12387).
        (void)madvise(p, len, MADV_NOHUGEPAGE);
#endif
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
        // Replace the pages with a fresh inaccessible mapping, as kv_lazy_drop() does (strata/core/kv_lazy.hpp). On ROCm,
        // mprotect(PROT_NONE) on the old mapping after hipHostUnregister breaks the next commit + hipHostRegister of the same
        // addresses: the first GPU write to them faults "Page not present" (#12264, #12387).
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
#if defined(MAP_NORESERVE)
        flags |= MAP_NORESERVE;
#endif
        if (mmap(p, len, PROT_NONE, flags, -1, 0) != MAP_FAILED) {
#if defined(MADV_NOHUGEPAGE)
            (void)madvise(p, len, MADV_NOHUGEPAGE);  // the new mapping does not inherit va_reserve()'s advice
#endif
            return;
        }
        // The old mapping is still in place: free its pages, but leave it accessible (PROT_NONE is what breaks re-pinning).
        (void)madvise(p, len, MADV_DONTNEED);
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
            const bool c_kc = va_commit(h_kc, kc_off, kc_len);
            const bool c_vc = c_kc && va_commit(h_vc, kc_off, kc_len);
            const bool c_ikc = c_vc && va_commit(h_ikc, ikc_off, ikc_len);
            if (!c_ikc) {
                if (c_vc) va_decommit(h_vc, kc_off, kc_len);
                if (c_kc) va_decommit(h_kc, kc_off, kc_len);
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

    size_t reset_host_tail(bool* rotated_out = nullptr) {
        if (rotated_out) *rotated_out = false;
        if (!lazy_host) return 0;
        if (lazy_chunks.size() <= 1) {
            flush_pending_ = false;
            return 0;
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // Issue #12387: on Linux AMDKFD (especially THP=always / kernel 7.x), unregistering + MADV_DONTNEED +
        // mprotect(PROT_NONE) on chunks 1..N and later re-registering the exact same VA inside the same mmap VMA
        // triggers deterministic SDMA1 RW page faults (Page not present) on the first long prompt after reset().
        // Mirror kv_arena.rotate_vas(): reserve brand-new non-overlapping host VAs BEFORE munmap()ing the old VAs
        // (full VMA teardown via kernel mmu_notifier, zero in-place VMA reuse), then re-pin only chunk 0.
        size_t freed_rot = 0;
        for (size_t i = 1; i < lazy_chunks.size(); ++i) {
            freed_rot += 2 * lazy_chunks[i].kc_len + lazy_chunks[i].ikc_len;
        }
        void* new_kc = va_reserve(va_kc_bytes);
        void* new_vc = new_kc ? va_reserve(va_kc_bytes) : nullptr;
        void* new_ikc = new_vc ? va_reserve(va_ikc_bytes) : nullptr;
        if (new_kc && new_vc && new_ikc) {
            for (const auto& c : lazy_chunks) {
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_kc) + c.kc_off);
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_vc) + c.kc_off);
                (void)cudaHostUnregister(static_cast<uint8_t*>(h_ikc) + c.ikc_off);
            }
            lazy_chunks.clear();
            va_free(h_kc, va_kc_bytes);
            va_free(h_vc, va_kc_bytes);
            va_free(h_ikc, va_ikc_bytes);
            h_kc = new_kc;
            h_vc = new_vc;
            h_ikc = new_ikc;
            d_kc_host = h_kc;
            d_vc_host = h_vc;
            d_ikc_host = h_ikc;
            pinned_cells = 0;
            unreg_hi_chunks_ = 0;
            flush_pending_ = false;
            const int init_cells = std::min(max_ctx, kKvLazyChunkCells);
            bool defer_flush = false;
            if (!ensure_host_pinned(init_cells, /*verify_uva=*/true, &defer_flush)) {
                std::fprintf(stderr, "[kv] FATAL: failed to re-pin rotated lazy host KV chunk 0 after reset()\n");
                std::exit(5);
            }
            base_pinned_cells = pinned_cells;
            if (rotated_out) *rotated_out = true;
            return freed_rot;
        }
        if (new_kc) va_free(new_kc, va_kc_bytes);
        if (new_vc) va_free(new_vc, va_kc_bytes);
        if (new_ikc) va_free(new_ikc, va_ikc_bytes);
#endif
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
        return (size_t)(ssd_spill ? ram_cells : pinned_cells) * (2u * kv_rb) + (size_t)pinned_cells * 256u;
    }

    /// Chunk-boundary-safe async H2D copy from authoritative pinned host + E12 SSD cold tier [cell0, cell0 + count)
    /// to contiguous device buffers.
    void copy_host_to_dev(int cell0, int count, void* d_k, void* d_v, void* d_ik, cudaStream_t st,
                          KvSsdStage* ssd_stg = nullptr) const {
        if (count <= 0 || cell0 < 0 || cell0 >= max_ctx) return;
        const int end = std::min(max_ctx, cell0 + count);
        if (d_ik) {
            int cur = cell0;
            while (cur < end) {
                const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : end;
                const int n = std::min(end, chunk_end) - cur;
                cudaMemcpyAsync(static_cast<uint8_t*>(d_ik) + (size_t)(cur - cell0) * 256u,
                                static_cast<const uint8_t*>(h_ikc) + (size_t)cur * 256u,
                                (size_t)n * 256u, cudaMemcpyHostToDevice, st);
                cur += n;
            }
        }
        if (!d_k && !d_v) return;
        const int ram_end = std::min(end, ssd_spill ? ram_cells : max_ctx);
        int cur = cell0;
        while (cur < ram_end) {
            const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : ram_end;
            const int n = std::min(ram_end, chunk_end) - cur;
            const size_t h_koff = (size_t)cur * kv_rb;
            const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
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
            cur += n;
        }
        if (ssd_spill && cur < end && ssd_stg && ssd_stg->valid()) {
            // Double-buffered NVMe read <-> async H2D DMA pipeline across pinned staging pair (h_k/h_k2).
            uint8_t* hk[2] = {ssd_stg->h_k, ssd_stg->h_k2 ? ssd_stg->h_k2 : ssd_stg->h_k};
            uint8_t* hv[2] = {ssd_stg->h_v, ssd_stg->h_v2 ? ssd_stg->h_v2 : ssd_stg->h_v};
            const bool dbl = (ssd_stg->h_k2 != nullptr && ssd_stg->h_v2 != nullptr &&
                              ssd_stg->dma_ev[0] != nullptr && ssd_stg->dma_ev[1] != nullptr);
            int slot = 0;
            bool armed[2] = {false, false};
            while (cur < end) {
                const int n = std::min(ssd_stg->cap_rows, end - cur);
                if (dbl && armed[slot]) (void)cudaEventSynchronize(ssd_stg->dma_ev[slot]);
                if (!ssd_file.read_rows(cur - ram_cells, n, d_k ? hk[slot] : nullptr, d_v ? hv[slot] : nullptr)) {
                    std::fprintf(stderr, "[kv] FATAL: E12 SSD read failed at cell=%d count=%d\n", cur, n);
                    std::exit(5);
                }
                const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
                if (d_k) cudaMemcpyAsync(static_cast<uint8_t*>(d_k) + d_koff, hk[slot], (size_t)n * kv_rb, cudaMemcpyHostToDevice, st);
                if (d_v) cudaMemcpyAsync(static_cast<uint8_t*>(d_v) + d_koff, hv[slot], (size_t)n * kv_rb, cudaMemcpyHostToDevice, st);
                if (dbl) {
                    (void)cudaEventRecord(ssd_stg->dma_ev[slot], st);
                    armed[slot] = true;
                    slot ^= 1;
                } else {
                    (void)cudaStreamSynchronize(st);
                }
                ssd_read_rows_cnt += (uint64_t)n;
                ssd_read_calls_cnt += (uint64_t)((d_k ? 1 : 0) + (d_v ? 1 : 0));
                cur += n;
            }
            if (dbl) {
                if (armed[0]) (void)cudaEventSynchronize(ssd_stg->dma_ev[0]);
                if (armed[1]) (void)cudaEventSynchronize(ssd_stg->dma_ev[1]);
            }
        }
    }

    /// Chunk-boundary-safe async D2H copy from contiguous device buffers to authoritative pinned host + E12 SSD cold tier.
    void copy_dev_to_host(int cell0, int count, const void* d_k, const void* d_v, const void* d_ik, cudaStream_t st,
                          KvSsdStage* ssd_stg = nullptr) const {
        if (count <= 0 || cell0 < 0 || cell0 >= max_ctx) return;
        const int end = std::min(max_ctx, cell0 + count);
        if (d_ik) {
            int cur = cell0;
            while (cur < end) {
                const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : end;
                const int n = std::min(end, chunk_end) - cur;
                cudaMemcpyAsync(static_cast<uint8_t*>(h_ikc) + (size_t)cur * 256u,
                                static_cast<const uint8_t*>(d_ik) + (size_t)(cur - cell0) * 256u,
                                (size_t)n * 256u, cudaMemcpyDeviceToHost, st);
                cur += n;
            }
        }
        if (!d_k && !d_v) return;
        const int ram_end = std::min(end, ssd_spill ? ram_cells : max_ctx);
        int cur = cell0;
        while (cur < ram_end) {
            const int chunk_end = lazy_host ? (((cur / kKvLazyChunkCells) + 1) * kKvLazyChunkCells) : ram_end;
            const int n = std::min(ram_end, chunk_end) - cur;
            const size_t h_koff = (size_t)cur * kv_rb;
            const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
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
            cur += n;
        }
        if (ssd_spill && cur < end && ssd_stg && ssd_stg->valid()) {
            // Double-buffered async D2H DMA <-> NVMe O_DIRECT write pipeline across pinned staging pair.
            uint8_t* hk[2] = {ssd_stg->h_k, ssd_stg->h_k2 ? ssd_stg->h_k2 : ssd_stg->h_k};
            uint8_t* hv[2] = {ssd_stg->h_v, ssd_stg->h_v2 ? ssd_stg->h_v2 : ssd_stg->h_v};
            const bool dbl = (ssd_stg->h_k2 != nullptr && ssd_stg->h_v2 != nullptr &&
                              ssd_stg->dma_ev[0] != nullptr && ssd_stg->dma_ev[1] != nullptr);
            if (!dbl) {
                while (cur < end) {
                    const int n = std::min(ssd_stg->cap_rows, end - cur);
                    const size_t d_koff = (size_t)(cur - cell0) * kv_rb;
                    if (d_k) cudaMemcpyAsync(ssd_stg->h_k, static_cast<const uint8_t*>(d_k) + d_koff, (size_t)n * kv_rb, cudaMemcpyDeviceToHost, st);
                    if (d_v) cudaMemcpyAsync(ssd_stg->h_v, static_cast<const uint8_t*>(d_v) + d_koff, (size_t)n * kv_rb, cudaMemcpyDeviceToHost, st);
                    (void)cudaStreamSynchronize(st);
                    if (!ssd_file.write_rows(cur - ram_cells, n, d_k ? ssd_stg->h_k : nullptr, d_v ? ssd_stg->h_v : nullptr)) {
                        std::fprintf(stderr, "[kv] FATAL: E12 SSD write failed at cell=%d count=%d\n", cur, n);
                        std::exit(5);
                    }
                    ssd_write_rows_cnt += (uint64_t)n;
                    cur += n;
                }
            } else {
                int pend_cur = cur, pend_n = std::min(ssd_stg->cap_rows, end - cur), pend_slot = 0;
                {
                    const size_t d_koff = (size_t)(pend_cur - cell0) * kv_rb;
                    if (d_k) cudaMemcpyAsync(hk[0], static_cast<const uint8_t*>(d_k) + d_koff, (size_t)pend_n * kv_rb, cudaMemcpyDeviceToHost, st);
                    if (d_v) cudaMemcpyAsync(hv[0], static_cast<const uint8_t*>(d_v) + d_koff, (size_t)pend_n * kv_rb, cudaMemcpyDeviceToHost, st);
                    (void)cudaEventRecord(ssd_stg->dma_ev[0], st);
                }
                cur += pend_n;
                while (pend_n > 0) {
                    int next_cur = cur, next_n = (cur < end) ? std::min(ssd_stg->cap_rows, end - cur) : 0;
                    const int next_slot = pend_slot ^ 1;
                    if (next_n > 0) {
                        const size_t d_koff = (size_t)(next_cur - cell0) * kv_rb;
                        if (d_k) cudaMemcpyAsync(hk[next_slot], static_cast<const uint8_t*>(d_k) + d_koff, (size_t)next_n * kv_rb, cudaMemcpyDeviceToHost, st);
                        if (d_v) cudaMemcpyAsync(hv[next_slot], static_cast<const uint8_t*>(d_v) + d_koff, (size_t)next_n * kv_rb, cudaMemcpyDeviceToHost, st);
                        (void)cudaEventRecord(ssd_stg->dma_ev[next_slot], st);
                        cur += next_n;
                    }
                    (void)cudaEventSynchronize(ssd_stg->dma_ev[pend_slot]);
                    if (!ssd_file.write_rows(pend_cur - ram_cells, pend_n, d_k ? hk[pend_slot] : nullptr, d_v ? hv[pend_slot] : nullptr)) {
                        std::fprintf(stderr, "[kv] FATAL: E12 SSD write failed at cell=%d count=%d\n", pend_cur, pend_n);
                        std::exit(5);
                    }
                    ssd_write_rows_cnt += (uint64_t)pend_n;
                    pend_cur = next_cur;
                    pend_n = next_n;
                    pend_slot = next_slot;
                }
            }
        }
    }

    /// E12 selective top-K miss gather: fills stg.h_k[0..n) and stg.h_v[0..n) for the missed token IDs `miss_toks[0..n)`,
    /// serving [0, ram_cells) directly from Host RAM and coalescing contiguous cold runs [ram_cells, max_ctx) from SSD!
    bool gather_misses_into_stage(const int32_t* miss_toks, int n, KvSsdStage& stg) const {
        if (n <= 0) return true;
        if (n > stg.cap_rows || !stg.valid()) return false;
        stg.ssd_work.clear();
        const uint8_t* rk = static_cast<const uint8_t*>(h_kc);
        const uint8_t* rv = static_cast<const uint8_t*>(h_vc);
        for (int i = 0; i < n; ++i) {
            const int32_t tok = miss_toks[i];
            if (tok < 0 || tok >= max_ctx) return false;
            if (!ssd_spill || tok < ram_cells) {
                std::memcpy(stg.h_k + (size_t)i * kv_rb, rk + (size_t)tok * kv_rb, kv_rb);
                std::memcpy(stg.h_v + (size_t)i * kv_rb, rv + (size_t)tok * kv_rb, kv_rb);
            } else {
                stg.ssd_work.emplace_back(tok, i);
            }
        }
        if (stg.ssd_work.empty()) return true;
        std::sort(stg.ssd_work.begin(), stg.ssd_work.end(),
                  [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                      return a.first < b.first;
                  });
        stg.ssd_runs.clear();
        const size_t nw = stg.ssd_work.size();
        size_t p = 0;
        while (p < nw) {
            const int32_t tok0 = stg.ssd_work[p].first;
            size_t q = p + 1;
            while (q < nw) {
                const int32_t tok_q = stg.ssd_work[q].first;
                const int32_t prev_tok = stg.ssd_work[q - 1].first;
                if (tok_q > prev_tok + 1) break;  // only coalesce contiguous (or duplicate) tokens
                if ((tok_q - tok0) + 1 > KvSsdStage::kRunCapRows) break;
                ++q;
            }
            const int run_len = (stg.ssd_work[q - 1].first - tok0) + 1;
            stg.ssd_runs.push_back(KvSsdStage::SsdRun{tok0, run_len, p, q});
            ssd_read_calls_cnt += 2ull;
            ssd_read_rows_cnt += (uint64_t)(q - p);
            p = q;
        }
        return stg.run_ssd_reads_parallel(ssd_file, ram_cells);
    }

    bool init(int ctx, int resident_cells, size_t kv_row_bytes, size_t* vram_acct, size_t* host_acct,
              int host_ram_cells = -1) {
        release();
        max_ctx = ctx;
        res_cells = resident_cells;
        idx_cells = idx_vram_on() ? ctx : resident_cells;
        kv_rb = kv_row_bytes;
        const bool want_ssd = (host_ram_cells >= 0 && host_ram_cells < ctx);
        ram_cells = want_ssd ? host_ram_cells : ctx;
        ssd_spill = want_ssd;
        if (ssd_spill) {
            if (!ssd_file.open(ctx - ram_cells, kv_rb)) {
                release();
                return false;
            }
        }
        const size_t kc_b = (size_t)std::max(1, ram_cells) * kv_rb;
        const size_t ikc_b = (size_t)ctx * 256u;

        bool host_ok = false;
        if (!ssd_spill && kv_host_lazy_on() && ctx > kKvLazyChunkCells) {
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
        ssd_file.close();
        ssd_spill = false;
        ram_cells = 0;
        release_host_only();
        max_ctx = res_cells = idx_cells = prefix_written = 0;
        kv_rb = 0;
    }

    KvStreamLayer() = default;
    ~KvStreamLayer() { release(); }
    KvStreamLayer(const KvStreamLayer&) = delete;
    KvStreamLayer& operator=(const KvStreamLayer&) = delete;
    KvStreamLayer(KvStreamLayer&& o) noexcept { move_from(std::move(o)); }
    KvStreamLayer& operator=(KvStreamLayer&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    void move_from(KvStreamLayer&& o) noexcept {
        h_kc = o.h_kc; o.h_kc = nullptr;
        h_vc = o.h_vc; o.h_vc = nullptr;
        h_ikc = o.h_ikc; o.h_ikc = nullptr;
        d_kc_host = o.d_kc_host; o.d_kc_host = nullptr;
        d_vc_host = o.d_vc_host; o.d_vc_host = nullptr;
        d_ikc_host = o.d_ikc_host; o.d_ikc_host = nullptr;
        d_res_kc = o.d_res_kc; o.d_res_kc = nullptr;
        d_res_vc = o.d_res_vc; o.d_res_vc = nullptr;
        d_res_ikc = o.d_res_ikc; o.d_res_ikc = nullptr;
        d_tok_to_slot = o.d_tok_to_slot; o.d_tok_to_slot = nullptr;
        d_slot_tok = o.d_slot_tok; o.d_slot_tok = nullptr;
        d_slot_epoch = o.d_slot_epoch; o.d_slot_epoch = nullptr;
        d_remapped_topk = o.d_remapped_topk; o.d_remapped_topk = nullptr;
        d_miss_tok = o.d_miss_tok; o.d_miss_tok = nullptr;
        d_miss_slot = o.d_miss_slot; o.d_miss_slot = nullptr;
        d_hot_meta = o.d_hot_meta; o.d_hot_meta = nullptr;
        kv_rb = o.kv_rb; o.kv_rb = 0;
        va_kc_bytes = o.va_kc_bytes; o.va_kc_bytes = 0;
        va_ikc_bytes = o.va_ikc_bytes; o.va_ikc_bytes = 0;
        max_ctx = o.max_ctx; o.max_ctx = 0;
        res_cells = o.res_cells; o.res_cells = 0;
        idx_cells = o.idx_cells; o.idx_cells = 0;
        ram_cells = o.ram_cells; o.ram_cells = 0;
        pinned_cells = o.pinned_cells; o.pinned_cells = 0;
        base_pinned_cells = o.base_pinned_cells; o.base_pinned_cells = 0;
        prefix_written = o.prefix_written; o.prefix_written = 0;
        lazy_host = o.lazy_host; o.lazy_host = false;
        ssd_spill = o.ssd_spill; o.ssd_spill = false;
        ssd_file = std::move(o.ssd_file);
        ssd_write_rows_cnt = o.ssd_write_rows_cnt; o.ssd_write_rows_cnt = 0;
        ssd_read_rows_cnt = o.ssd_read_rows_cnt; o.ssd_read_rows_cnt = 0;
        ssd_read_calls_cnt = o.ssd_read_calls_cnt; o.ssd_read_calls_cnt = 0;
        ssd_full_scan_rows_equiv = o.ssd_full_scan_rows_equiv; o.ssd_full_scan_rows_equiv = 0;
        hot_cache_ready = o.hot_cache_ready; o.hot_cache_ready = false;
        hot_cache_engaged = o.hot_cache_engaged; o.hot_cache_engaged = false;
        unreg_hi_chunks_ = o.unreg_hi_chunks_; o.unreg_hi_chunks_ = 0;
        flush_pending_ = o.flush_pending_; o.flush_pending_ = false;
        lazy_chunks = std::move(o.lazy_chunks);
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

    KvStreamStage() = default;
    ~KvStreamStage() { release(); }
    KvStreamStage(const KvStreamStage&) = delete;
    KvStreamStage& operator=(const KvStreamStage&) = delete;
    KvStreamStage(KvStreamStage&& o) noexcept { move_from(std::move(o)); }
    KvStreamStage& operator=(KvStreamStage&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    void move_from(KvStreamStage&& o) noexcept {
        d_kc = o.d_kc; o.d_kc = nullptr;
        d_vc = o.d_vc; o.d_vc = nullptr;
        d_ikc = o.d_ikc; o.d_ikc = nullptr;
        kv_rb = o.kv_rb; o.kv_rb = 0;
        cap_rows = o.cap_rows; o.cap_rows = 0;
    }
};

}  // namespace ncx
