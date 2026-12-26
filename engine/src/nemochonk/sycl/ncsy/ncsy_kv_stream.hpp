#pragma once
// =============================================================================
// ncsy_kv_stream.hpp - Streamed host-pinned DSA KV (--kv-resident <cells>) and
// elastic growable VRAM DSA KV (--kv-grow / --no-kv-grow) for NemoChonk SYCL.
//
// NemoChonk has 8 sparse BF16 DSA attention layers (512 + 512 + 256 = 1,280 B
// per token per layer = 10 KiB/token total -> 1.25 GiB @ 128K, 10 GiB @ 1M).
//
// 1. --kv-resident <cells> (streamed host-pinned KV + hot VRAM window):
//    - Authoritative full-context K, V, and indexer keys live in pinned host USM
//      (sycl::malloc_host), respecting Windows GlobalMemoryStatusEx and Linux
//      /proc/meminfo + cgroup v1/v2 memory.stat pin ceilings, with lazy chunked
//      host pinning (default ON via NCSY_KV_HOST_LAZY=1) so short chats consume
//      0 B of pinned host RAM and long chats grow cleanly with non-fatal fallback.
//    - A compact hot VRAM window (sycl::aligned_alloc_device, floored at 4096
//      cells = 2x top-k=2048) splits into a permanent Attention-Sink prefix
//      [0, sink_cells) plus a power-of-2 Recent-Tail ring [sink_cells, res_cells):
//        * For contexts <= res_cells: identity-mapped in VRAM (100% VRAM BW,
//          zero PCIe traffic, zero host pinning when lazy).
//        * For contexts > res_cells: sinks [0, sink) and recent tokens
//          [kvlen - recent, kvlen) hit VRAM directly while middle positions
//          read seamlessly from pinned host USM!
//    - Prompt appends (T > 1) write into a compact one-layer VRAM staging pool
//      and flush via stream-ordered bulk D2H DMA (unstage_to_host, ON by default,
//      override via NCSY_KV_HOST_DMA=1|0) plus D2D hot-window mirroring.
//
// 2. --kv-grow / --no-kv-grow (elastic growable VRAM KV):
//    - Starts DSA KV at min(max_ctx, 4096) cells (40 MiB instead of 1.25-10 GiB),
//      maximizing VRAM expert residency at load time.
//    - Uses clean chunked/growable USM reallocation (sycl::aligned_alloc_device
//      per-array + q.memcpy + sycl::free) instead of raw Level Zero VMM
//      (zeVirtualMemReserve/zeVirtualMemUnmap), which avoids WDDM residency/TDR
//      hang risks on Windows Arc Pro B70 driver 32.0.101.8976 / Level Zero V2
//      and works identically on Windows & Linux.
//    - Because dsa_layer() always executes eagerly outside TrunkGraphs, pointer
//      updates on growth/shrink have zero pointer-aliasing or graph-stale bugs.
//    - On VRAM pressure during growth, trims coldest 64 MiB tail expert pool
//      chunks cleanly; on Engine::reset(), shrinks KV back to initial cells and
//      restores trimmed expert chunks to maximize VRAM hit rate.
// =============================================================================
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ncsy {

inline constexpr int kKvResidentMinCells = 4096;  // 2x DSA_TOPK (2048) verify window floor
inline constexpr int kKvGrowMinCells     = 4096;  // 40 MiB across 8 BF16 DSA layers
inline constexpr size_t kKvKRowBytes     = 256u * sizeof(uint16_t);  // 512 B
inline constexpr size_t kKvVRowBytes     = 256u * sizeof(uint16_t);  // 512 B
inline constexpr size_t kKvIkRowBytes    = 128u * sizeof(uint16_t);  // 256 B
inline constexpr size_t kKvLayerRowBytes = kKvKRowBytes + kKvVRowBytes + kKvIkRowBytes;  // 1280 B

inline bool kv_env_flag(const char* env, bool def_val) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return def_val;
}

inline int kv_prev_pow2(int v) {
    int p = 1;
    while (p <= v / 2) p <<= 1;
    return p;
}

/// Safe host pinned-memory ceiling in bytes respecting Windows GlobalMemoryStatusEx
/// and Linux /proc/meminfo + cgroup v1/v2 memory.stat.
inline uint64_t kv_host_pin_ceiling_bytes() {
    uint64_t avail = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        // Leave headroom for Windows WDDM / desktop / page-file commit ceilings (55% of available physical RAM)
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
                if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file") {
                    reclaimable = std::max(reclaimable, v);
                }
            }
        }
        const uint64_t eff_used = cur > reclaimable ? cur - reclaimable : 0;
        const uint64_t cg_avail = lim > eff_used ? (lim - eff_used) : 0;
        if (avail == 0 || cg_avail < avail) avail = cg_avail;
    }
    // Leave 25% host headroom on Linux
    avail = static_cast<uint64_t>(static_cast<double>(avail) * 0.75);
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

/// Planner for --kv-resident streamed host-pinned DSA KV (matching ncx_kv_stream.hpp semantics).
/// cli_kv_resident: -1 = auto, 0 = force off, >0 = requested VRAM resident cells.
/// cli_kv_grow: -1 = auto, 0 = force off, 1 = force elastic VRAM KV (disables auto kv-resident).
inline KvStreamDecision kv_stream_plan(double budget_gib, int max_ctx, int n_dsa_layers,
                                       bool integrated, uint64_t host_pin_cap,
                                       int cli_kv_resident, int cli_kv_grow, bool lazy_host) {
    KvStreamDecision d;
    if (max_ctx <= kKvResidentMinCells || n_dsa_layers <= 0) return d;
    d.full_host_bytes = static_cast<uint64_t>(n_dsa_layers) * static_cast<uint64_t>(max_ctx) * kKvLayerRowBytes;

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
        // In lazy mode, require at least 256 MiB pin ceiling; in eager mode, require full host KV to fit ceiling
        const uint64_t min_need = lazy_host ? std::min<uint64_t>(d.full_host_bytes, 256ull << 20) : d.full_host_bytes;
        if (host_pin_cap > 0 && min_need > host_pin_cap) {
            d.reason = "host pin ceiling too tight";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.vram_res_bytes = static_cast<uint64_t>(n_dsa_layers) * static_cast<uint64_t>(cells) * kKvLayerRowBytes;
        d.reason = "explicit (--kv-resident)";
        return d;
    }
    // Auto OOTB mode: never override explicit --kv-grow or UMA/integrated GPUs
    if (cli_kv_grow > 0 || integrated) {
        d.reason = integrated ? "integrated/UMA" : "explicit --kv-grow";
        return d;
    }
    if (max_ctx < 131072 || budget_gib <= 0.0) return d;
    const double full_kv_gib = static_cast<double>(d.full_host_bytes) / 1073741824.0;
    const bool vram_tight = (full_kv_gib >= 0.18 * budget_gib) || (budget_gib <= 24.5 && full_kv_gib >= 1.25);
    if (!vram_tight) return d;
    if (host_pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    const int cells = (budget_gib <= 12.5) ? 8192 : 16384;
    if (cells >= max_ctx) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = static_cast<uint64_t>(n_dsa_layers) * static_cast<uint64_t>(cells) * kKvLayerRowBytes;
    d.reason = "auto (tight VRAM long-ctx)";
    return d;
}

struct KvGrowDecision {
    bool enabled = false;
    int init_cells = 0;
    const char* reason = "off";
};

/// Planner for --kv-grow elastic growable VRAM KV (active when --kv-resident is off).
inline KvGrowDecision kv_grow_plan(double budget_gib, int max_ctx, int n_dsa_layers,
                                   bool kv_stream_on, int cli_kv_grow) {
    KvGrowDecision d;
    if (kv_stream_on || n_dsa_layers <= 0 || max_ctx <= kKvGrowMinCells) return d;
    if (cli_kv_grow == 0) {
        d.reason = "disabled (--no-kv-grow)";
        return d;
    }
    int init_req = kKvGrowMinCells;
    if (const char* ev = std::getenv("NCSY_KV_GROW_INIT")) {
        const int v = std::atoi(ev);
        if (v > 0) init_req = std::max(kKvGrowMinCells, (v + 255) & ~255);
    }
    const int init_cells = std::min(max_ctx, init_req);
    if (init_cells >= max_ctx) {
        d.reason = "init >= ctx (using eager VRAM KV)";
        return d;
    }
    if (cli_kv_grow > 0) {
        d.enabled = true;
        d.init_cells = init_cells;
        d.reason = "explicit (--kv-grow)";
        return d;
    }
    // Auto OOTB: engage elastic growable KV at >= 64K ctx or when full KV >= 12% of VRAM budget
    const double full_kv_gib = static_cast<double>(static_cast<uint64_t>(n_dsa_layers) *
                                                   static_cast<uint64_t>(max_ctx) * kKvLayerRowBytes) / 1073741824.0;
    if (max_ctx >= 65536 || (budget_gib > 0.0 && full_kv_gib >= 0.12 * budget_gib)) {
        d.enabled = true;
        d.init_cells = init_cells;
        d.reason = "auto (long-ctx VRAM savings)";
    }
    return d;
}

/// Per-DSA-layer streamed KV buffers:
///   - Compact VRAM hot window [0, res_cells) = Sink [0, sink_cells) + power-of-2 Recent Ring [sink_cells, res_cells).
///   - Authoritative pinned host USM [0, host_cap) (sycl::malloc_host), eagerly or lazily allocated/grown.
struct KvStreamLayer {
    uint16_t* h_kc = nullptr;
    uint16_t* h_vc = nullptr;
    uint16_t* h_ikc = nullptr;
    uint16_t* d_res_kc = nullptr;
    uint16_t* d_res_vc = nullptr;
    uint16_t* d_res_ikc = nullptr;
    int max_ctx = 0;
    int res_cells = 0;
    int sink_cells = 0;
    int recent_cells = 0;
    int recent_mask = 0;
    int host_cap = 0;

    bool init_vram(sycl::queue& q, int ctx, int resident_cells, size_t* vram_acct) {
        release(q);
        max_ctx = ctx;
        res_cells = std::min(ctx, std::max(kKvResidentMinCells, (resident_cells + 255) & ~255));
        recent_cells = std::max(2048, kv_prev_pow2(res_cells / 2));
        if (recent_cells >= res_cells) recent_cells = kv_prev_pow2(res_cells / 2);
        sink_cells = res_cells - recent_cells;
        recent_mask = recent_cells - 1;
        const size_t r_kb = static_cast<size_t>(res_cells) * kKvKRowBytes;
        const size_t r_ikb = static_cast<size_t>(res_cells) * kKvIkRowBytes;
        try {
            d_res_kc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, r_kb, q));
            d_res_vc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, r_kb, q));
            d_res_ikc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, r_ikb, q));
        } catch (...) {
            release(q);
            return false;
        }
        if (!d_res_kc || !d_res_vc || !d_res_ikc) {
            release(q);
            return false;
        }
        if (vram_acct) *vram_acct += 2 * r_kb + r_ikb;
        return true;
    }

    /// Ensure authoritative pinned host USM backs at least `target_cells` rows, preserving `[0, valid_rows)`.
    /// When promoting from host_cap == 0, copies valid prefix rows `[0, valid_rows)` from VRAM d_res_* -> h_*.
    bool ensure_host(sycl::queue& q, int target_cells, int valid_rows, size_t* host_acct) {
        target_cells = std::min(max_ctx, target_cells);
        if (target_cells <= host_cap && h_kc && h_vc && h_ikc) return true;
        const size_t new_kb = static_cast<size_t>(target_cells) * kKvKRowBytes;
        const size_t new_ikb = static_cast<size_t>(target_cells) * kKvIkRowBytes;
        uint16_t* n_kc = nullptr;
        uint16_t* n_vc = nullptr;
        uint16_t* n_ikc = nullptr;
        try {
            n_kc = static_cast<uint16_t*>(sycl::malloc_host(new_kb, q));
            n_vc = static_cast<uint16_t*>(sycl::malloc_host(new_kb, q));
            n_ikc = static_cast<uint16_t*>(sycl::malloc_host(new_ikb, q));
        } catch (...) {
            if (n_kc) sycl::free(n_kc, q);
            if (n_vc) sycl::free(n_vc, q);
            if (n_ikc) sycl::free(n_ikc, q);
            return false;
        }
        if (!n_kc || !n_vc || !n_ikc) {
            if (n_kc) sycl::free(n_kc, q);
            if (n_vc) sycl::free(n_vc, q);
            if (n_ikc) sycl::free(n_ikc, q);
            return false;
        }
        if (valid_rows > 0) {
            if (host_cap > 0 && h_kc && h_vc && h_ikc) {
                q.wait();
                const int cp = std::min(valid_rows, host_cap);
                std::memcpy(n_kc, h_kc, static_cast<size_t>(cp) * kKvKRowBytes);
                std::memcpy(n_vc, h_vc, static_cast<size_t>(cp) * kKvVRowBytes);
                std::memcpy(n_ikc, h_ikc, static_cast<size_t>(cp) * kKvIkRowBytes);
            } else if (d_res_kc && d_res_vc && d_res_ikc) {
                // First spill out of VRAM window: valid_rows <= res_cells, identity-mapped in d_res_*!
                const int cp = std::min(valid_rows, res_cells);
                q.memcpy(n_kc, d_res_kc, static_cast<size_t>(cp) * kKvKRowBytes);
                q.memcpy(n_vc, d_res_vc, static_cast<size_t>(cp) * kKvVRowBytes);
                q.memcpy(n_ikc, d_res_ikc, static_cast<size_t>(cp) * kKvIkRowBytes);
                q.wait();
            }
        } else if (host_cap > 0) {
            q.wait();
        }
        const size_t old_bytes = static_cast<size_t>(host_cap) * kKvLayerRowBytes;
        if (h_kc) sycl::free(h_kc, q);
        if (h_vc) sycl::free(h_vc, q);
        if (h_ikc) sycl::free(h_ikc, q);
        h_kc = n_kc;
        h_vc = n_vc;
        h_ikc = n_ikc;
        host_cap = target_cells;
        if (host_acct) {
            *host_acct = (*host_acct >= old_bytes ? *host_acct - old_bytes : 0) + (2 * new_kb + new_ikb);
        }
        return true;
    }

    void free_host(sycl::queue& q, size_t* host_acct) {
        if (host_cap == 0 && !h_kc) return;
        const size_t old_bytes = static_cast<size_t>(host_cap) * kKvLayerRowBytes;
        if (h_kc) { sycl::free(h_kc, q); h_kc = nullptr; }
        if (h_vc) { sycl::free(h_vc, q); h_vc = nullptr; }
        if (h_ikc) { sycl::free(h_ikc, q); h_ikc = nullptr; }
        host_cap = 0;
        if (host_acct) *host_acct = (*host_acct >= old_bytes) ? (*host_acct - old_bytes) : 0;
    }

    /// Mirror rows `[p0, p0 + T)` from a contiguous device stage `[0, T)` into VRAM Sink [0, sink) + Recent Ring.
    void mirror_from_stage(sycl::queue& q, const uint16_t* stg_kc, const uint16_t* stg_vc, const uint16_t* stg_ikc,
                           int p0, int T) const {
        if (T <= 0 || !d_res_kc) return;
        // 1. Permanent attention-sink prefix [0, sink_cells)
        if (p0 < sink_cells) {
            const int rT = std::min(T, sink_cells - p0);
            q.memcpy(d_res_kc + static_cast<size_t>(p0) * 256, stg_kc, static_cast<size_t>(rT) * kKvKRowBytes);
            q.memcpy(d_res_vc + static_cast<size_t>(p0) * 256, stg_vc, static_cast<size_t>(rT) * kKvVRowBytes);
            q.memcpy(d_res_ikc + static_cast<size_t>(p0) * 128, stg_ikc, static_cast<size_t>(rT) * kKvIkRowBytes);
        }
        // 2. Recent-tail ring [sink_cells, sink_cells + recent_cells): only last `recent_cells` of [p0, p0+T) matter
        const int end = p0 + T;
        if (end > sink_cells) {
            const int m0 = std::max(p0, std::max(sink_cells, end - recent_cells));
            int rem = end - m0;
            int pos = m0;
            while (rem > 0) {
                const int ring_off = (pos - sink_cells) & recent_mask;
                const int run = std::min(rem, recent_cells - ring_off);
                const int dst_slot = sink_cells + ring_off;
                const int src_row = pos - p0;
                q.memcpy(d_res_kc + static_cast<size_t>(dst_slot) * 256,
                         stg_kc + static_cast<size_t>(src_row) * 256, static_cast<size_t>(run) * kKvKRowBytes);
                q.memcpy(d_res_vc + static_cast<size_t>(dst_slot) * 256,
                         stg_vc + static_cast<size_t>(src_row) * 256, static_cast<size_t>(run) * kKvVRowBytes);
                q.memcpy(d_res_ikc + static_cast<size_t>(dst_slot) * 128,
                         stg_ikc + static_cast<size_t>(src_row) * 128, static_cast<size_t>(run) * kKvIkRowBytes);
                pos += run;
                rem -= run;
            }
        }
    }

    /// Restore overwritten recent-ring rows from authoritative host USM when rewinding past (MTP rollback / ckpt resume).
    void rewind_ring(sycl::queue& q, int old_high, int new_past) const {
        if (!d_res_kc || !h_kc || old_high <= res_cells || new_past >= old_high) return;
        const int want_lo = std::max(sink_cells, new_past - recent_cells);
        const int have_lo = std::max(sink_cells, old_high - recent_cells);
        const int restore_hi = std::min(have_lo, new_past);
        int pos = want_lo;
        int rem = restore_hi - want_lo;
        while (rem > 0) {
            const int ring_off = (pos - sink_cells) & recent_mask;
            const int run = std::min(rem, recent_cells - ring_off);
            const int dst_slot = sink_cells + ring_off;
            q.memcpy(d_res_kc + static_cast<size_t>(dst_slot) * 256,
                     h_kc + static_cast<size_t>(pos) * 256, static_cast<size_t>(run) * kKvKRowBytes);
            q.memcpy(d_res_vc + static_cast<size_t>(dst_slot) * 256,
                     h_vc + static_cast<size_t>(pos) * 256, static_cast<size_t>(run) * kKvVRowBytes);
            q.memcpy(d_res_ikc + static_cast<size_t>(dst_slot) * 128,
                     h_ikc + static_cast<size_t>(pos) * 128, static_cast<size_t>(run) * kKvIkRowBytes);
            pos += run;
            rem -= run;
        }
    }

    void release(sycl::queue& q) {
        if (d_res_kc) { sycl::free(d_res_kc, q); d_res_kc = nullptr; }
        if (d_res_vc) { sycl::free(d_res_vc, q); d_res_vc = nullptr; }
        if (d_res_ikc) { sycl::free(d_res_ikc, q); d_res_ikc = nullptr; }
        if (h_kc) { sycl::free(h_kc, q); h_kc = nullptr; }
        if (h_vc) { sycl::free(h_vc, q); h_vc = nullptr; }
        if (h_ikc) { sycl::free(h_ikc, q); h_ikc = nullptr; }
        max_ctx = res_cells = sink_cells = recent_cells = recent_mask = host_cap = 0;
    }
};

/// Shared one-layer VRAM staging pool for bulk stream-ordered prompt DMA unstage (unstage_to_host).
struct KvStreamStage {
    uint16_t* d_kc = nullptr;
    uint16_t* d_vc = nullptr;
    uint16_t* d_ikc = nullptr;
    int cap_rows = 0;

    bool init(sycl::queue& q, int rows, size_t* vram_acct) {
        release(q);
        if (rows <= 0) return false;
        const size_t kb = static_cast<size_t>(rows) * kKvKRowBytes;
        const size_t ikb = static_cast<size_t>(rows) * kKvIkRowBytes;
        try {
            d_kc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, kb, q));
            d_vc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, kb, q));
            d_ikc = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, ikb, q));
        } catch (...) {
            release(q);
            return false;
        }
        if (!d_kc || !d_vc || !d_ikc) {
            release(q);
            return false;
        }
        cap_rows = rows;
        if (vram_acct) *vram_acct += 2 * kb + ikb;
        return true;
    }

    bool valid() const { return d_kc != nullptr && d_vc != nullptr && d_ikc != nullptr && cap_rows > 0; }

    /// Stream-ordered bulk DMA unstage from VRAM stage [0, T) to authoritative pinned host [p0, p0 + T),
    /// plus D2D mirror of sink + recent-ring rows into the compact VRAM hot window.
    void unstage_to_host(sycl::queue& q, const KvStreamLayer& dst, int p0, int T) const {
        if (T <= 0 || !dst.h_kc) return;
        const size_t kb = static_cast<size_t>(T) * kKvKRowBytes;
        const size_t ikb = static_cast<size_t>(T) * kKvIkRowBytes;
        q.memcpy(dst.h_kc + static_cast<size_t>(p0) * 256, d_kc, kb);
        q.memcpy(dst.h_vc + static_cast<size_t>(p0) * 256, d_vc, kb);
        q.memcpy(dst.h_ikc + static_cast<size_t>(p0) * 128, d_ikc, ikb);
        dst.mirror_from_stage(q, d_kc, d_vc, d_ikc, p0, T);
    }

    void release(sycl::queue& q) {
        if (d_kc) { sycl::free(d_kc, q); d_kc = nullptr; }
        if (d_vc) { sycl::free(d_vc, q); d_vc = nullptr; }
        if (d_ikc) { sycl::free(d_ikc, q); d_ikc = nullptr; }
        cap_rows = 0;
    }
};

}  // namespace ncsy
