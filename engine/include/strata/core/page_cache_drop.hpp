// give the page cache of the model files back while and after the expert arena is read, on an integrated AMD GPU under Linux.
//
// Radeon 780M (gfx1103), Linux.  The expert arena (31.6 GiB of the Q2_0 pack) is filled with buffered reads of experts.bin and registered with the
// driver (a KFD userptr); the GPU's own buffers take about 12 GiB of the same RAM, and the file cache of the model files the start read fills most
// of what is left: MemFree 1.6-2.4 GiB, Cached 6.9-7.6 GiB at READY.  With free memory that small and that broken up, the kernel's proactive
// compaction (kcompactd, fragmentation score above its high mark) scans and migrates the node's pages in passes: one right after the fill and,
// when a pass made no progress, the next 32 s later (500 ms << COMPACT_MAX_DEFER_SHIFT).  A pass that moves pages of the registered arena makes
// KFD evict the process's queues, and the gc 11 MES firmware never answers the eviction while a dispatch sits in a barrier (
// passive starts under a g++ load, late passes in 3 of 8; with the file cache given back by the harness at this point, 0 of 8, MemFree at READY
// 8.4-9.3 GiB, order 9 / 10 free blocks 0.8-3.3 GiB against 0.01-0.25 GiB).
//
// So the engine gives the cache back: posix_fadvise(POSIX_FADV_DONTNEED) behind the read position of each chunk of experts.bin as it is copied
// into the arena, and once per model file after the load (experts.bin, the pack's dense.bin and embd.bin, the GGUF shards of --native except the
// PLE table's, whose rows are read directly).  It is advice for clean pages: a file still mapped keeps its mapped pages, a failure is ignored, no
// file is written or deleted, and what a later reader needs is read from the drive again.  Automatic on the device class (arch_defaults.hpp,
// igpu_cache_drop_default); STRATA_NO_ARENA_CACHE_DROP=1 turns it off (research / A-B only).
//
// Pure pieces, so they can be tested without a GPU: drop_range (one range of an open file), drop_file (a whole file by path), enabled, the
// meminfo reader, the draft line.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace strata::core {

/// Set by the engine on the device class this is for (arch_defaults.hpp, igpu_cache_drop_default); enabled() is false while it is false.
inline std::atomic<bool>& arena_cache_drop_flag() {
    static std::atomic<bool> f{false};
    return f;
}

namespace page_cache_drop {

/// STRATA_NO_ARENA_CACHE_DROP: anything but empty or 0 turns the give-back off.
inline bool off_by_env() {
    const char* e = std::getenv("STRATA_NO_ARENA_CACHE_DROP");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

/// Whether the engine gives the cache back: Linux, the device class set the flag, the switch is not set.
inline bool enabled() {
#if defined(__linux__)
    return arena_cache_drop_flag().load(std::memory_order_relaxed) && !off_by_env();
#else
    return false;
#endif
}

/// Bytes the engine has asked the kernel to drop behind its reads so far (drop_range's successful calls).
inline std::atomic<uint64_t>& advised_bytes() {
    static std::atomic<uint64_t> n{0};
    return n;
}

/// Advice for one range of an open file: its cached clean pages may go (pages that are mapped, dirty or in use stay).  False when the range
/// is empty, the descriptor is not valid or the kernel refused; never an error for the caller.
inline bool drop_range(int fd, uint64_t off, uint64_t len) {
#if defined(__linux__)
    if (fd < 0 || len == 0) return false;
    if (::posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED) != 0) return false;
    advised_bytes().fetch_add(len, std::memory_order_relaxed);
    return true;
#else
    (void) fd; (void) off; (void) len;
    return false;
#endif
}

/// The same for a whole file by path (opened read-only for this call only).  False when it cannot be opened or the kernel refused.
inline bool drop_file(const std::string& path) {
#if defined(__linux__)
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;   // length 0 = to the end of the file
    ::close(fd);
    return ok;
#else
    (void) path;
    return false;
#endif
}

/// One value of /proc/meminfo in bytes ("Cached", "MemFree" ...); 0 where it cannot be read.
inline uint64_t meminfo_bytes(const char* key) {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    const size_t n = std::strlen(key);
    uint64_t v = 0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, key, n) == 0 && line[n] == ':') {
            v = (uint64_t) std::strtoull(line + n + 1, nullptr, 10) * 1024ull;
            break;
        }
    }
    std::fclose(f);
    return v;
#else
    (void) key;
    return 0;
#endif
}

struct Outcome {
    size_t files = 0;              ///< the files the final call went to (empty and repeated paths left out)
    size_t failed = 0;             ///< of them, the calls that did not work (ignored)
    uint64_t advised_behind = 0;   ///< bytes asked back behind the reads before the final call
    uint64_t cached_before = 0;    ///< /proc/meminfo Cached before the final call, bytes
    uint64_t cached_after = 0;     ///< and after it
    double ms = 0.0;               ///< the final call's time
};

/// The final call: every file once.  Empty and repeated paths are skipped, a failure is counted and ignored.
inline Outcome give_back(const std::vector<std::string>& files) {
    Outcome o;
    o.advised_behind = advised_bytes().load(std::memory_order_relaxed);
    o.cached_before = meminfo_bytes("Cached");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> seen;
    for (const std::string& p : files) {
        if (p.empty()) continue;
        bool dup = false;
        for (const std::string& s : seen) dup = dup || s == p;
        if (dup) continue;
        seen.push_back(p);
        ++o.files;
        if (!drop_file(p)) ++o.failed;
    }
    o.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    o.cached_after = meminfo_bytes("Cached");
    return o;
}

/// One byte span [offset, offset + length) inside a read-only file-backed mapping (`base`, `map_bytes`, `fd`).
/// Caller must guarantee that `base` (when non-null) is a strictly read-only file-backed mapping (never anonymous/writable).
struct MappedFileSpan {
    const uint8_t* base = nullptr;   ///< read-only mmap base of this shard (page-aligned; nullptr skips madvise)
    uint64_t map_bytes = 0;          ///< total byte length of this shard mapping (hard upper bound)
    int fd = -1;                     ///< open read-only file descriptor for this shard (< 0 skips posix_fadvise)
    uint64_t offset = 0;             ///< byte offset inside the shard
    uint64_t length = 0;             ///< byte length of this span
    uint32_t shard_id = 0;           ///< shard grouping key for strictly-adjacent coalescing
};

struct MappedDropStats {
    uint64_t input_spans = 0;        ///< valid non-empty resident spans submitted
    uint64_t coalesced_spans = 0;    ///< strictly-adjacent merged spans (never bridging gaps)
    uint64_t dropped_bytes = 0;      ///< total inward-page-aligned bytes advised to OS
};

/// Releases OS page-cache copies of read-only file-backed mapped spans on Linux:
///   1. Validates bounds with overflow-safe uint64_t/uintptr_t/off_t arithmetic.
///   2. Sorts per shard and coalesces ONLY strictly adjacent or overlapping spans (NEVER bridging a gap,
///      so boundary pages shared with any unsubmitted/spilled neighbour are strictly preserved).
///   3. Rounds each coalesced span strictly INWARD to OS page boundaries.
///   4. Executes madvise(MADV_DONTNEED) BEFORE posix_fadvise(POSIX_FADV_DONTNEED), because Linux
///      mm/truncate.c invalidate_mapping_pages() skips folio_mapped folios with active PTEs.
/// Does NOT mutate iGPU `advised_bytes()`.  No-op (0 dropped) off Linux.
inline MappedDropStats drop_mapped_file_spans(std::vector<MappedFileSpan> spans,
                                              uint64_t page_size_override = 0) {
    MappedDropStats stats{};
#if defined(__linux__)
    uint64_t page = page_size_override;
    if (page == 0) {
        const long ps = ::sysconf(_SC_PAGESIZE);
        page = (ps > 0 && ((uint64_t) ps & ((uint64_t) ps - 1ull)) == 0) ? (uint64_t) ps : 4096ull;
    }
    if (page == 0 || (page & (page - 1ull)) != 0) return stats;

    // 1. Filter to strictly valid, overflow-free spans.
    std::vector<MappedFileSpan> valid;
    valid.reserve(spans.size());
    constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    constexpr uint64_t kMaxSz  = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    constexpr uintptr_t kMaxPtr = std::numeric_limits<uintptr_t>::max();
    for (const MappedFileSpan& s : spans) {
        if (s.length == 0 || s.map_bytes == 0) continue;
        if (s.base == nullptr && s.fd < 0) continue;
        if (s.offset >= s.map_bytes || s.length > s.map_bytes - s.offset) continue;
        if (s.length > kMaxSz) continue;
        if (s.fd >= 0 && (s.offset > kMaxOff || s.length > kMaxOff - s.offset)) continue;
        if (s.base != nullptr) {
            const uintptr_t base_u = reinterpret_cast<uintptr_t>(s.base);
            if ((base_u & static_cast<uintptr_t>(page - 1ull)) != 0) continue;
            if (s.offset > static_cast<uint64_t>(kMaxPtr - base_u)) continue;
            const uintptr_t start_u = base_u + static_cast<uintptr_t>(s.offset);
            if (s.length > static_cast<uint64_t>(kMaxPtr - start_u)) continue;
        }
        valid.push_back(s);
    }
    if (valid.empty()) return stats;
    stats.input_spans = static_cast<uint64_t>(valid.size());

    // 2. Sort per shard/mapping and coalesce ONLY strictly adjacent (or overlapping) spans.
    std::sort(valid.begin(), valid.end(), [](const MappedFileSpan& a, const MappedFileSpan& b) {
        if (a.shard_id != b.shard_id) return a.shard_id < b.shard_id;
        if (a.fd != b.fd) return a.fd < b.fd;
        if (a.base != b.base) return a.base < b.base;
        if (a.map_bytes != b.map_bytes) return a.map_bytes < b.map_bytes;
        if (a.offset != b.offset) return a.offset < b.offset;
        return a.length < b.length;
    });

    auto apply_coalesced = [&](const MappedFileSpan& s, uint64_t end) {
        ++stats.coalesced_spans;
        // Strict inward alignment: [a, b) is the maximal whole-page sub-range inside [s.offset, end).
        const uint64_t rem = s.offset & (page - 1ull);
        if (rem != 0 && s.offset > std::numeric_limits<uint64_t>::max() - (page - rem)) return;
        const uint64_t a = (rem == 0) ? s.offset : (s.offset + (page - rem));
        const uint64_t b = end & ~(page - 1ull);
        if (b <= a) return;
        const uint64_t len = b - a;
        bool ok = true;
        if (s.base != nullptr) {
            if (::madvise(const_cast<uint8_t*>(s.base + static_cast<size_t>(a)),
                          static_cast<size_t>(len), MADV_DONTNEED) != 0) {
                ok = false;
            }
        }
        if (ok && s.fd >= 0) {
            if (::posix_fadvise(s.fd, static_cast<off_t>(a), static_cast<off_t>(len),
                                POSIX_FADV_DONTNEED) != 0) {
                ok = false;
            }
        }
        if (ok) stats.dropped_bytes += len;
    };

    MappedFileSpan cur = valid[0];
    uint64_t cur_end = cur.offset + cur.length;
    for (size_t i = 1; i < valid.size(); ++i) {
        const MappedFileSpan& nx = valid[i];
        const uint64_t nx_end = nx.offset + nx.length;
        if (nx.shard_id == cur.shard_id && nx.fd == cur.fd &&
            nx.base == cur.base && nx.map_bytes == cur.map_bytes &&
            nx.offset <= cur_end) {
            if (nx_end > cur_end) cur_end = nx_end;
        } else {
            apply_coalesced(cur, cur_end);
            cur = nx;
            cur_end = nx_end;
        }
    }
    apply_coalesced(cur, cur_end);
#else
    (void) spans;
    (void) page_size_override;
#endif
    return stats;
}

/// Unified OS page-cache drop policy (STRATA_CACHE_DROP=auto|on|off).
/// Backwards-compatible: STRATA_INK_KEEP_MAPPED_PAGES=1 and STRATA_NO_ARENA_CACHE_DROP=1 always resolve to OFF.
enum class CacheDropMode : uint8_t { Auto = 0, On = 1, Off = 2 };

/// Headroom above total model file bytes required to keep OS page cache warm in `auto` mode (8 GiB for OS, desktop,
/// CUDA host staging, and spilled experts).
inline constexpr uint64_t kAutoHeadroomBytes = 8ull << 30;

struct CacheDropDecision {
    CacheDropMode mode = CacheDropMode::Auto;
    bool drop = false;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
    uint64_t model_file_bytes = 0;
    uint64_t threshold_bytes = 0;
    const char* source = "auto";
};

inline bool ascii_ieq(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a++);
        const unsigned char cb = static_cast<unsigned char>(*b++);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
        if (la != lb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline CacheDropMode parse_cache_drop_env(const char* val) {
    if (val == nullptr || val[0] == '\0' || ascii_ieq(val, "auto")) return CacheDropMode::Auto;
    if (ascii_ieq(val, "on") || ascii_ieq(val, "1") || ascii_ieq(val, "true") || ascii_ieq(val, "yes"))
        return CacheDropMode::On;
    if (ascii_ieq(val, "off") || ascii_ieq(val, "0") || ascii_ieq(val, "false") || ascii_ieq(val, "no"))
        return CacheDropMode::Off;
    return CacheDropMode::Auto;
}

/// Pure, deterministic policy resolver (safe for unit tests without touching /proc/meminfo).
/// Rule in `auto` mode: drop when effective available RAM (< min(MemAvail, MemTotal)) < model_file_bytes + 8 GiB.
/// Thus: 16 GB hosts with >= 8 GiB models ALWAYS drop, 32 GB hosts drop when memory is tight and keep warm cache
/// when ample free RAM exists, and 64-128 GB workstations with ample free RAM keep warm restarts fast.
inline CacheDropDecision resolve_cache_drop_policy(uint64_t model_file_bytes,
                                                   uint64_t mem_total_bytes,
                                                   uint64_t mem_avail_bytes,
                                                   const char* cache_drop_env,
                                                   bool no_arena_cache_drop,
                                                   bool keep_mapped_pages_flag) {
    CacheDropDecision d{};
    d.mem_total_bytes = mem_total_bytes;
    d.mem_avail_bytes = mem_avail_bytes;
    d.model_file_bytes = model_file_bytes;
    d.threshold_bytes = (model_file_bytes > std::numeric_limits<uint64_t>::max() - kAutoHeadroomBytes)
                            ? std::numeric_limits<uint64_t>::max()
                            : (model_file_bytes + kAutoHeadroomBytes);
    if (keep_mapped_pages_flag) {
        d.mode = CacheDropMode::Off;
        d.drop = false;
        d.source = "STRATA_INK_KEEP_MAPPED_PAGES=1";
        return d;
    }
    if (no_arena_cache_drop) {
        d.mode = CacheDropMode::Off;
        d.drop = false;
        d.source = "STRATA_NO_ARENA_CACHE_DROP=1";
        return d;
    }
    d.mode = parse_cache_drop_env(cache_drop_env);
    if (d.mode == CacheDropMode::On) {
        d.drop = true;
        d.source = "STRATA_CACHE_DROP=on";
        return d;
    }
    if (d.mode == CacheDropMode::Off) {
        d.drop = false;
        d.source = "STRATA_CACHE_DROP=off";
        return d;
    }
    d.source = "auto";
    uint64_t effective_avail = 0;
    if (mem_total_bytes > 0 && mem_avail_bytes > 0)
        effective_avail = std::min(mem_total_bytes, mem_avail_bytes);
    else if (mem_avail_bytes > 0)
        effective_avail = mem_avail_bytes;
    else
        effective_avail = mem_total_bytes;
    d.drop = (effective_avail > 0) && (effective_avail < d.threshold_bytes);
    return d;
}

/// Process-wide resolved cache-drop state: 0 = unconfigured, 1 = ON, 2 = OFF.
inline std::atomic<int>& policy_configured_state() {
    static std::atomic<int> st{0};
    return st;
}

/// Evaluates and installs the process-wide cache-drop policy once at startup (before weight loads).
inline CacheDropDecision configure_policy(uint64_t model_file_bytes) {
    const uint64_t mem_total = meminfo_bytes("MemTotal");
    uint64_t mem_avail = meminfo_bytes("MemAvailable");
    if (mem_avail == 0 && mem_total > 0) {
        mem_avail = meminfo_bytes("MemFree") + meminfo_bytes("Cached") + meminfo_bytes("Buffers");
    }
    const char* keep_env = std::getenv("STRATA_INK_KEEP_MAPPED_PAGES");
    const bool keep_flag = (keep_env != nullptr && keep_env[0] == '1');
    const CacheDropDecision d = resolve_cache_drop_policy(
        model_file_bytes, mem_total, mem_avail,
        std::getenv("STRATA_CACHE_DROP"), off_by_env(), keep_flag);
    policy_configured_state().store(d.drop ? 1 : 2, std::memory_order_release);
    return d;
}

/// Fast runtime gate for OS page-cache drops (dense.bin, GGUF tensors, resident experts).
/// - Always false off Linux or when STRATA_INK_KEEP_MAPPED_PAGES=1 or STRATA_NO_ARENA_CACHE_DROP=1 is set.
/// - Returns the cached startup decision when configure_policy() was called.
/// - If unconfigured (standalone library/test caller), honors STRATA_CACHE_DROP=off/0 vs on/1/unset (default true).
inline bool should_drop_cache() {
#if defined(__linux__)
    const char* keep_env = std::getenv("STRATA_INK_KEEP_MAPPED_PAGES");
    if (keep_env != nullptr && keep_env[0] == '1') return false;
    if (off_by_env()) return false;
    const int st = policy_configured_state().load(std::memory_order_acquire);
    if (st == 1) return true;
    if (st == 2) return false;
    return parse_cache_drop_env(std::getenv("STRATA_CACHE_DROP")) != CacheDropMode::Off;
#else
    return false;
#endif
}

/// Formats one concise startup status line for the resolved cache-drop policy.
inline std::string policy_log_line(const CacheDropDecision& d) {
    constexpr double kGiB = 1073741824.0;
    char buf[384];
    if (d.mode == CacheDropMode::Auto) {
        std::snprintf(buf, sizeof buf,
                      "cache drop: auto -> %s (MemTotal %.1f GiB, MemAvail %.1f GiB, model files %.1f GiB, "
                      "keep threshold %.1f GiB; set STRATA_CACHE_DROP=%s to %s)",
                      d.drop ? "ON" : "OFF",
                      static_cast<double>(d.mem_total_bytes) / kGiB,
                      static_cast<double>(d.mem_avail_bytes) / kGiB,
                      static_cast<double>(d.model_file_bytes) / kGiB,
                      static_cast<double>(d.threshold_bytes) / kGiB,
                      d.drop ? "off" : "on",
                      d.drop ? "keep warm cache" : "force drop");
    } else {
        std::snprintf(buf, sizeof buf,
                      "cache drop: %s (%s; MemTotal %.1f GiB, MemAvail %.1f GiB, model files %.1f GiB)",
                      d.drop ? "ON" : "OFF",
                      d.source != nullptr ? d.source : "env",
                      static_cast<double>(d.mem_total_bytes) / kGiB,
                      static_cast<double>(d.mem_avail_bytes) / kGiB,
                      static_cast<double>(d.model_file_bytes) / kGiB);
    }
    return std::string(buf);
}

/// The one line the engine prints: empty when nothing was given back.
inline std::string draft_line(const Outcome& o) {
    const double gib = 1073741824.0;
    const uint64_t after_call = o.cached_before > o.cached_after ? o.cached_before - o.cached_after : 0;
    if (o.advised_behind == 0 && after_call == 0) return std::string();
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "the model files' cached pages were given back after the expert load: %.1f GiB asked back during the read, %.1f GiB "
                  "by the call after it (%.0f ms); the file cache is %.1f GiB now (STRATA_NO_ARENA_CACHE_DROP=1 keeps it)",
                  (double) o.advised_behind / gib, (double) after_call / gib, o.ms, (double) o.cached_after / gib);
    return std::string(buf);
}

}  // namespace page_cache_drop
}  // namespace strata::core
