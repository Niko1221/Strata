// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) rows read off the decode's critical path.
//
// A token's Engram rows depend only on the token ids, so they are asked for as soon as the window's tokens are known
// and collected only right before the layer that adds them (layer 1's hide behind the embedding and layer 0, layer
// 14's behind layers 0-13).  The reads run on the reader's own threads, each with its own handles to the model's files
// (on Windows each worker issues FILE_FLAG_OVERLAPPED parallel NVMe batches through an I/O Completion Port), FIFO:
// the first Engram layer's rows first.  A bounded row cache (clock eviction) keeps rows already fetched: a row that
// recurs (the same n-gram again, in the prompt or later) is a copy, not a read.  The rows are the file's bytes either
// way, so the output is the same.
#pragma once

#include "ds4_os.hpp"

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mman.h>
#include <sys/syscall.h>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30u << MAP_HUGE_SHIFT)
#endif
#endif
#endif

#include <algorithm>
#include <limits>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Rows already fetched: key -> `bytes` of payload, at most `cap` rows (grown on demand in blocks), clock eviction.
/// Not thread-safe (the caller locks).
class EgRowCache {
public:
    void init(size_t cap, size_t bytes) {
        cap_ = cap;
        bytes_ = bytes;
        map_.reserve(std::min<size_t>(cap, 1u << 20));
    }
    size_t capacity() const { return cap_; }
    size_t size() const { return keys_.size(); }
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        ref_[it->second] = 1;
        return at(it->second);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it != map_.end()) return at(it->second);
        uint32_t s;
        if (keys_.size() < cap_) {
            s = (uint32_t) keys_.size();
            if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            map_.erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        map_.emplace(key, s);
        return at(s);
    }

private:
    static constexpr uint32_t kBlock = 4096;
    uint8_t* at(uint32_t s) { return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_; }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

/// One row to fetch: its bytes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n row bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a GGUF's
/// Q6_K or IQ4_NL row, their scales inside their n bytes: 210 a 256 values, 18 a 32).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

inline void eg_prefetch_t0(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

/// Resolved direct-RAM pointers for one Engram layer's embedding table (and optional split FP8 scale table).
struct EgRamLayer {
    const uint8_t* w_ptr = nullptr;
    uint64_t w_bytes = 0;
    const uint8_t* s_ptr = nullptr;
    uint64_t s_bytes = 0;
    uint64_t n_rows = 0;
    uint32_t w_row_bytes = 0;
    uint32_t s_row_bytes = 0;
    int fmt = -1;   // 0=MXFP8, 1=Q6_K, 2=IQ4_NL, 3=FP8 split, 4=BF16, 5=Q8_0
};

/// Copy one Engram row directly from resident mmap RAM into (rd, sd); bounds-checked (zeros on out-of-range id).
inline bool eg_ram_copy_row(const EgRamLayer& lay, int64_t id, uint8_t* rd, uint8_t* sd, size_t eg_rb, int hd) {
    const size_t sc_b = (size_t) hd / 32;
    if (id < 0 || (uint64_t) id >= lay.n_rows || lay.w_ptr == nullptr) {
        std::memset(rd, 0, eg_rb);
        std::memset(sd, 0, sc_b);
        return false;
    }
    const uint64_t uid = (uint64_t) id;
    if (lay.fmt == 0) {   // MXFP8: [scale, 32 codes] interleaved per 32 values -> codes | scales
        const uint8_t* src = lay.w_ptr + uid * (uint64_t) lay.w_row_bytes;
        const uint32_t nb = lay.w_row_bytes / 33;
        for (uint32_t k = 0; k < nb; ++k) {
            sd[k] = src[(size_t) k * 33];
            std::memcpy(rd + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
        }
        return true;
    }
    std::memcpy(rd, lay.w_ptr + uid * (uint64_t) lay.w_row_bytes, lay.w_row_bytes);
    if (lay.fmt == 3) {   // Official FP8 split codes + scales
        if (lay.s_ptr == nullptr) {
            std::memset(rd, 0, eg_rb);
            std::memset(sd, 0, sc_b);
            return false;
        }
        std::memcpy(sd, lay.s_ptr + uid * (uint64_t) lay.s_row_bytes, lay.s_row_bytes);
    }
    return true;
}

/// Owns page-aligned read-only mmap/anonymous RAM ranges for opt-in Engram residency (DS4_ENGRAM_RAM=1/2/3).
class EgRamStore {
public:
    EgRamStore() = default;
    EgRamStore(const EgRamStore&) = delete;
    EgRamStore& operator=(const EgRamStore&) = delete;
    ~EgRamStore() { clear(); }

    void clear() {
#if !defined(_WIN32)
        for (Range& r : ranges_) {
            if (r.locked_bytes > 0 && r.map_base != nullptr) ::munlock(r.map_base, r.locked_bytes);
            if (r.map_base != nullptr && r.map_len > 0) ::munmap(r.map_base, r.map_len);
        }
#endif
        ranges_.clear();
        total_bytes_ = 0;
        huge1g_ranges_ = 0;
        huge1g_bytes_ = 0;
        huge1g_fallback_ranges_ = 0;
        numa_balanced_ranges_ = 0;
    }

    /// Headroom-equalizing asymmetric NUMA placement for DS4_ENGRAM_RAM=2 (DS4_ENGRAM_NUMA_BALANCED; default ON,
    /// auto-active when multi-socket free RAM differs by > 5%, =0 forces symmetric MPOL_INTERLEAVE).
    static bool engram_numa_balanced_enabled() {
        const char* e = std::getenv("DS4_ENGRAM_NUMA_BALANCED");
        return e == nullptr || std::atoi(e) != 0;
    }

    /// Opt-in 1 GiB HugeTLB pages for DS4_ENGRAM_RAM=2 (DS4_ENGRAM_HUGE1G=1; default OFF; graceful 2 MiB THP fallback).
    static bool engram_huge1g_enabled() {
        const char* e = std::getenv("DS4_ENGRAM_HUGE1G");
        return e != nullptr && std::atoi(e) != 0;
    }

    /// Minimum range size to attempt 1 GiB HugeTLB allocation (DS4_ENGRAM_HUGE1G_MIN_MB; default 512 MiB).
    static uint64_t engram_huge1g_min_bytes() {
        const char* e = std::getenv("DS4_ENGRAM_HUGE1G_MIN_MB");
        if (e == nullptr || *e == '\0') return 512ull << 20;
        const long mb = std::atol(e);
        return mb <= 0 ? 0ull : ((uint64_t) mb << 20);
    }

    /// Number of currently free 1 GiB HugeTLB pages on Linux (0 elsewhere or if unavailable).
    static uint64_t free_huge1g_pages() {
#if defined(__linux__)
        if (std::FILE* f = std::fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages", "r")) {
            unsigned long long n = 0;
            const int ok = std::fscanf(f, "%llu", &n);
            std::fclose(f);
            return ok == 1 ? (uint64_t) n : 0ull;
        }
#endif
        return 0ull;
    }

    const uint8_t* map_range(const std::string& path, int file, uint64_t off, uint64_t len, std::string& err) {
#if defined(_WIN32)
        (void) path; (void) file; (void) off; (void) len;
        err = "DS4_ENGRAM_RAM requires POSIX mmap";
        return nullptr;
#else
        const long pg_l = ::sysconf(_SC_PAGESIZE);
        if (file < 0 || len == 0 || pg_l <= 0) {
            err = "invalid file or range";
            return nullptr;
        }
        const uint64_t pg = (uint64_t) pg_l;
        const uint64_t begin = off - (off % pg);
        const uint64_t pad = off - begin;
        if (len > (uint64_t) std::numeric_limits<size_t>::max() - pad ||
            begin > (uint64_t) std::numeric_limits<off_t>::max()) {
            err = "range exceeds addressable size";
            return nullptr;
        }
        const size_t map_len = (size_t) (pad + len);
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) {
            err = "cannot open " + path;
            return nullptr;
        }
        const uint64_t fsz = os::file_size(fd);
        if (off > fsz || len > fsz - off) {
            os::close_fd(fd);
            err = "range exceeds file size (" + path + ")";
            return nullptr;
        }
        void* raw = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, (int) fd, (off_t) begin);
        const int m_err = errno;
        os::close_fd(fd);
        if (raw == MAP_FAILED) {
            err = std::string("mmap failed: ") + std::strerror(m_err);
            return nullptr;
        }
        (void) ::madvise(raw, map_len, MADV_RANDOM);
        Range r;
        r.file = file;
        r.off = off;
        r.len = len;
        r.map_base = raw;
        r.map_len = map_len;
        r.data = static_cast<const uint8_t*>(raw) + (size_t) pad;
        r.locked_bytes = 0;
        ranges_.push_back(r);
        total_bytes_ += len;
        return r.data;
#endif
    }

    /// Parallel sequential pre-fault across all mapped ranges (DS4_ENGRAM_RAM=3), plus optional mlock.
    bool prefault_and_lock(int threads, bool do_mlock, bool& locked_out, std::string& lock_warn,
                           double* sec_out = nullptr, double* gibps_out = nullptr, int* numa_nodes_out = nullptr) {
        if (numa_nodes_out) *numa_nodes_out = 0;
        locked_out = false;
        lock_warn.clear();
#if defined(_WIN32)
        (void) threads; (void) do_mlock;
        if (sec_out) *sec_out = 0.0;
        if (gibps_out) *gibps_out = 0.0;
        return false;
#else
        if (ranges_.empty()) {
            if (sec_out) *sec_out = 0.0;
            if (gibps_out) *gibps_out = 0.0;
            return true;
        }
        const long pg_l = ::sysconf(_SC_PAGESIZE);
        const size_t pg = pg_l > 0 ? (size_t) pg_l : 4096u;
        const size_t stripe_bytes = (size_t) 32u << 20;
        struct Stripe {
            uint8_t* ptr;
            size_t len;
        };
        std::vector<Stripe> stripes;
        size_t mapped_sum = 0;
        for (const Range& r : ranges_) {
            mapped_sum += r.map_len;
            uint8_t* base = static_cast<uint8_t*>(r.map_base);
            for (size_t o = 0; o < r.map_len; o += stripe_bytes) {
                stripes.push_back({base + o, std::min(stripe_bytes, r.map_len - o)});
            }
        }
        unsigned long numa_mask[4] = {0, 0, 0, 0};
        const int numa_cnt = discover_numa_mask(numa_mask);
        if (numa_nodes_out) *numa_nodes_out = numa_cnt > 1 ? numa_cnt : 0;

        const int nth = std::max(1, std::min<int>(std::min(threads, 16), (int) stripes.size()));
        const int64_t t0 = now_ns();
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> sink{0};
        auto worker = [&] {
#if defined(__linux__) && defined(SYS_set_mempolicy)
            bool set_pol = false;
            if (numa_cnt > 1) {
                set_pol = (::syscall(SYS_set_mempolicy, 3 /* MPOL_INTERLEAVE */, numa_mask, 256ul) == 0);
            }
#endif
            uint64_t acc = 0;
            for (;;) {
                const size_t si = next.fetch_add(1, std::memory_order_relaxed);
                if (si >= stripes.size()) break;
                const Stripe& st = stripes[si];
                (void) ::madvise(st.ptr, st.len, MADV_SEQUENTIAL);
                (void) ::madvise(st.ptr, st.len, MADV_WILLNEED);
                const volatile uint8_t* vp = st.ptr;
                for (size_t p = 0; p < st.len; p += pg) acc ^= vp[p];
            }
            sink.fetch_xor(acc, std::memory_order_relaxed);
#if defined(__linux__) && defined(SYS_set_mempolicy)
            if (set_pol) (void) ::syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0ul);
#endif
        };
        std::vector<std::thread> pool;
        pool.reserve((size_t) (nth - 1));
        for (int i = 1; i < nth; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        (void) sink.load(std::memory_order_relaxed);
        for (const Range& r : ranges_) (void) ::madvise(r.map_base, r.map_len, MADV_RANDOM);

        if (do_mlock) {
            const size_t lock_chunk = (size_t) 256u << 20;
            bool ok = true;
            for (Range& r : ranges_) {
                uint8_t* base = static_cast<uint8_t*>(r.map_base);
                for (size_t o = 0; o < r.map_len; o += lock_chunk) {
                    const size_t cl = std::min(lock_chunk, r.map_len - o);
                    if (::mlock(base + o, cl) != 0) {
                        const int le = errno;
                        lock_warn = std::string("mlock failed: ") + std::strerror(le);
                        ok = false;
                        break;
                    }
                    r.locked_bytes = o + cl;
                }
                if (!ok) break;
            }
            if (!ok) {
                for (Range& r : ranges_) {
                    if (r.locked_bytes > 0 && r.map_base != nullptr) {
                        ::munlock(r.map_base, r.locked_bytes);
                        r.locked_bytes = 0;
                    }
                }
                locked_out = false;
            } else {
                locked_out = true;
            }
        }
        const double sec = std::max(1e-6, (double) (now_ns() - t0) / 1e9);
        if (sec_out) *sec_out = sec;
        if (gibps_out) *gibps_out = ((double) mapped_sum / (double) (1ull << 30)) / sec;
        return true;
#endif
    }

    /// Allocate anonymous NUMA-balanced (opt-in 1 GiB HugeTLB with graceful 2 MiB THP fallback) RAM and stream-load
    /// [off, off+len) in parallel via pread + POSIX_FADV_DONTNEED. Used by DS4_ENGRAM_RAM=2.
    const uint8_t* load_anon_range(const std::string& path, int file, uint64_t off, uint64_t len, int threads,
                                   bool do_mlock, bool& locked_ok_inout, std::string& lock_warn, std::string& err,
                                   int* numa_nodes_out = nullptr, bool* thp_out = nullptr,
                                   bool* huge1g_out = nullptr) {
        if (huge1g_out) *huge1g_out = false;
#if defined(_WIN32)
        (void) path; (void) file; (void) off; (void) len; (void) threads;
        (void) do_mlock; (void) locked_ok_inout; (void) lock_warn; (void) numa_nodes_out; (void) thp_out;
        err = "DS4_ENGRAM_RAM=2 requires POSIX mmap";
        return nullptr;
#else
        if (file < 0 || len == 0) {
            err = "invalid file or range";
            return nullptr;
        }
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) {
            err = "cannot open " + path;
            return nullptr;
        }
        const uint64_t fsz = os::file_size(fd);
        if (off > fsz || len > fsz - off) {
            os::close_fd(fd);
            err = "range exceeds file size (" + path + ")";
            return nullptr;
        }

        const size_t align2m = (size_t) 2u << 20;
        if (len > (uint64_t) std::numeric_limits<size_t>::max() - (align2m - 1u)) {
            os::close_fd(fd);
            err = "range exceeds addressable size";
            return nullptr;
        }
        size_t map_len = ((size_t) len + align2m - 1u) & ~(align2m - 1u);
        void* raw = MAP_FAILED;
        bool used_huge1g = false;
        bool fell_back_huge1g = false;
        int huge1g_errno = 0;

#if defined(__linux__) && defined(MAP_HUGETLB)
        if (engram_huge1g_enabled() && len >= engram_huge1g_min_bytes()) {
            const size_t align1g = (size_t) 1u << 30;
            if (len <= (uint64_t) std::numeric_limits<size_t>::max() - (align1g - 1u)) {
                const size_t hlen = ((size_t) len + align1g - 1u) & ~(align1g - 1u);
                void* hraw = ::mmap(nullptr, hlen, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
                if (hraw != MAP_FAILED) {
                    raw = hraw;
                    map_len = hlen;
                    used_huge1g = true;
                } else {
                    huge1g_errno = errno;
                    fell_back_huge1g = true;
                }
            }
        }
#endif
        if (raw == MAP_FAILED) {
            raw = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        }
        if (raw == MAP_FAILED) {
            const int me = errno;
            os::close_fd(fd);
            err = std::string("anon mmap failed: ") + std::strerror(me);
            return nullptr;
        }
        unsigned long numa_mask[4] = {0, 0, 0, 0};
        const int numa_cnt = discover_numa_mask(numa_mask);
        if (numa_nodes_out) *numa_nodes_out = numa_cnt > 1 ? numa_cnt : 0;
        bool applied_asym_numa = false;
#if defined(__linux__) && defined(SYS_mbind)
        if (numa_cnt > 1) {
            bool mbound = false;
            if (engram_numa_balanced_enabled()) {
                const auto nmem = os::numa_node_mem();
                const size_t align_pg = used_huge1g ? ((size_t) 1u << 30) : align2m;
                const auto slices = os::plan_asymmetric_numa(nmem, map_len, align_pg, used_huge1g);
                if (!slices.empty()) {
                    uint8_t* base_p = static_cast<uint8_t*>(raw);
                    size_t ok_slices = 0;
                    for (const os::NumaPlanSlice& sl : slices) {
                        if (::syscall(SYS_mbind, base_p + sl.off, sl.len, sl.mode, sl.mask, 256ul, 0ul) == 0)
                            ++ok_slices;
                    }
                    mbound = (ok_slices == slices.size());
                    applied_asym_numa = mbound && (slices.size() > 1 || slices[0].mode == 2);
                    if (applied_asym_numa) {
                        std::fprintf(stderr, "ds4: DS4_ENGRAM_NUMA_BALANCED=1 range %zu (%.2f GiB): %zu asymmetric mbind slice(s) equalizing per-node free RAM\n",
                                     ranges_.size(), (double) len / (double) (1ull << 30), slices.size());
                    }
                }
            }
            if (!mbound) {
                (void) ::syscall(SYS_mbind, raw, map_len, 3 /* MPOL_INTERLEAVE */, numa_mask, 256ul, 0ul);
            }
        }
#endif
        bool use_thp = false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (!used_huge1g) {
            static const bool want_thp = [] {
                if (const char* e = std::getenv("DS4_ENGRAM_THP")) return std::atoi(e) != 0;
                if (const char* e = std::getenv("STRATA_DS4_THP")) return std::atoi(e) != 0;
                std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
                if (!f) return true;
                char buf[128] = {};
                const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
                std::fclose(f);
                const std::string s(buf, n);
                return s.find("[madvise]") == std::string::npos && s.find("[always]") == std::string::npos &&
                       s.find("[defer+madvise]") == std::string::npos;
            }();
            if (want_thp) {
                use_thp = (::madvise(raw, map_len, MADV_HUGEPAGE) == 0);
            }
        }
#endif
        if (thp_out) *thp_out = use_thp || used_huge1g;
        if (huge1g_out) *huge1g_out = used_huge1g;
        if (used_huge1g) {
            std::fprintf(stderr, "ds4: DS4_ENGRAM_HUGE1G=1 active for range %zu (%.2f GiB -> %zu x 1 GiB hugetlb, numa_interleave=%d)\n",
                         ranges_.size(), (double) len / (double) (1ull << 30), map_len >> 30,
                         numa_cnt > 1 ? numa_cnt : 0);
        } else if (fell_back_huge1g) {
            std::fprintf(stderr, "ds4: DS4_ENGRAM_HUGE1G=1 range %zu (%.2f GiB) fell back to 2 MiB THP (%s; free_1g=%llu)\n",
                         ranges_.size(), (double) len / (double) (1ull << 30), std::strerror(huge1g_errno),
                         (unsigned long long) free_huge1g_pages());
        }

        const size_t stripe_bytes = (size_t) 32u << 20;
        const size_t n_stripes = ((size_t) len + stripe_bytes - 1u) / stripe_bytes;
        const int nth = std::max(1, std::min<int>(std::min(threads, 16), (int) n_stripes));
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        uint8_t* dst_base = static_cast<uint8_t*>(raw);
        auto worker = [&] {
            for (;;) {
                const size_t si = next.fetch_add(1, std::memory_order_relaxed);
                if (si >= n_stripes || failed.load(std::memory_order_relaxed)) break;
                const uint64_t rel = (uint64_t) si * (uint64_t) stripe_bytes;
                const uint64_t n = std::min<uint64_t>(stripe_bytes, len - rel);
                if (!os::pread_full(fd, dst_base + rel, n, off + rel)) {
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                (void) ::posix_fadvise((int) fd, (off_t) (off + rel), (off_t) n, POSIX_FADV_DONTNEED);
#endif
            }
        };
        std::vector<std::thread> pool;
        pool.reserve((size_t) (nth - 1));
        for (int i = 1; i < nth; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        os::close_fd(fd);
        if (failed.load(std::memory_order_relaxed)) {
            ::munmap(raw, map_len);
            err = "parallel pread failed on " + path;
            return nullptr;
        }
        (void) ::mprotect(raw, map_len, PROT_READ);
        Range r;
        r.file = file;
        r.off = off;
        r.len = len;
        r.map_base = raw;
        r.map_len = map_len;
        r.data = static_cast<const uint8_t*>(raw);
        r.locked_bytes = 0;
        r.is_huge1g = used_huge1g;
        if (do_mlock && locked_ok_inout && !used_huge1g) {
            const size_t lock_chunk = (size_t) 256u << 20;
            uint8_t* base = static_cast<uint8_t*>(r.map_base);
            for (size_t o = 0; o < r.map_len; o += lock_chunk) {
                const size_t cl = std::min(lock_chunk, r.map_len - o);
                if (::mlock(base + o, cl) != 0) {
                    const int le = errno;
                    lock_warn = std::string("mlock failed: ") + std::strerror(le);
                    locked_ok_inout = false;
                    if (r.locked_bytes > 0) {
                        ::munlock(r.map_base, r.locked_bytes);
                        r.locked_bytes = 0;
                    }
                    for (Range& prev : ranges_) {
                        if (prev.locked_bytes > 0 && prev.map_base != nullptr) {
                            ::munlock(prev.map_base, prev.locked_bytes);
                            prev.locked_bytes = 0;
                        }
                    }
                    break;
                }
                r.locked_bytes = o + cl;
            }
        }
        ranges_.push_back(r);
        total_bytes_ += len;
        if (used_huge1g) {
            ++huge1g_ranges_;
            huge1g_bytes_ += map_len;
        } else if (fell_back_huge1g) {
            ++huge1g_fallback_ranges_;
        }
        if (applied_asym_numa) ++numa_balanced_ranges_;
        return r.data;
#endif
    }

    uint64_t total_bytes() const { return total_bytes_; }
    size_t range_count() const { return ranges_.size(); }
    size_t huge1g_ranges() const { return huge1g_ranges_; }
    uint64_t huge1g_bytes() const { return huge1g_bytes_; }
    size_t huge1g_fallback_ranges() const { return huge1g_fallback_ranges_; }
    size_t numa_balanced_ranges() const { return numa_balanced_ranges_; }

private:
    static int discover_numa_mask(unsigned long numa_mask[4]) {
        int numa_cnt = 0;
#if defined(__linux__)
        if (std::FILE* nf = std::fopen("/sys/devices/system/node/online", "r")) {
            char buf[256] = {};
            if (std::fgets(buf, (int) sizeof(buf), nf) != nullptr) {
                const char* p = buf;
                while (*p != '\0') {
                    while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
                    if (*p < '0' || *p > '9') break;
                    char* end1 = nullptr;
                    unsigned long a = std::strtoul(p, &end1, 10);
                    unsigned long b = a;
                    p = end1;
                    if (*p == '-') {
                        ++p;
                        char* end2 = nullptr;
                        b = std::strtoul(p, &end2, 10);
                        p = end2;
                    }
                    for (unsigned long nd = a; nd <= b && nd < 256ul; ++nd) {
                        const unsigned long bit = 1ul << (nd % 64ul);
                        if ((numa_mask[nd / 64ul] & bit) == 0) {
                            numa_mask[nd / 64ul] |= bit;
                            ++numa_cnt;
                        }
                    }
                }
            }
            std::fclose(nf);
        }
#else
        (void) numa_mask;
#endif
        return numa_cnt;
    }
    struct Range {
        int file = -1;
        uint64_t off = 0;
        uint64_t len = 0;
        void* map_base = nullptr;
        size_t map_len = 0;
        const uint8_t* data = nullptr;
        size_t locked_bytes = 0;
        bool is_huge1g = false;
    };
    std::vector<Range> ranges_;
    uint64_t total_bytes_ = 0;
    size_t huge1g_ranges_ = 0;
    uint64_t huge1g_bytes_ = 0;
    size_t huge1g_fallback_ranges_ = 0;
    size_t numa_balanced_ranges_ = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // per read: 1 read whole
    std::atomic<int> left{0};                                           // reads not yet done
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    // Direct-RAM gather mode (DS4_ENGRAM_RAM=1/2/3): flat row-id list copied lock-free from resident RAM pointers.
    bool ram_mode = false;
    const EgRamLayer* ram_layer = nullptr;
    uint8_t* ram_dst = nullptr;
    size_t ram_per = 0;
    size_t ram_eg_rb = 0;
    int ram_cols = 0;
    int ram_hd = 0;
    std::vector<int64_t> ram_ids;                                       // [T * cols]: >=0 row id, -1 skip
    void clear() {
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
        ram_mode = false;
        ram_layer = nullptr;
        ram_dst = nullptr;
        ram_per = 0;
        ram_eg_rb = 0;
        ram_cols = 0;
        ram_hd = 0;
        ram_ids.clear();
    }
};

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
class EgReader {
public:
    ~EgReader() { stop(); }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        stop();
        quit_ = false;
        paths_ = paths;
        direct_ = std::move(direct);
        const int nth = std::max(1, threads);
        for (int i = 0; i < nth; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        const int64_t cn = check_n_.exchange(0);
        if (cn > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) cn, (long long) check_bad_.exchange(0));
    }
    int threads() const { return (int) th_.size(); }
    void submit(EgBatch& b) {
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
#if defined(_WIN32)
        // Each Windows worker runs a parallel IOCP overlapped batch (up to 128 in-flight NVMe ops), so keep chunks
        // large enough to build deep NVMe queue depth without waking extra threads unnecessarily.
        const int max_workers = std::max(1, std::min<int>((int) th_.size(), 4));
        const int step = (n <= 128) ? n : std::max(64, std::min(256, (n + max_workers - 1) / max_workers));
#else
        // a token's rows one job each; a prompt chunk's in runs (fewer trips through the queue's lock)
        const int step = std::max(1, std::min(32, n / (int) (th_.size() * 4)));
#endif
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; i += step, ++jobs) q_.push_back({&b, i, std::min(n, i + step), false});
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Inline row-count threshold for direct-RAM gather before fanning out to EgReader threads (DS4_EG_INLINE_MAX; default 256).
    static int eg_inline_max() {
        static const int lim = [] {
            const char* e = std::getenv("DS4_EG_INLINE_MAX");
            if (e == nullptr || *e == '\0') return 256;
            const int v = std::atoi(e);
            if (v < 0) return 0;
            return v > 4096 ? 4096 : v;
        }();
        return lim;
    }
    /// Lock-free direct-RAM gather across reader threads (DS4_ENGRAM_RAM=1/2/3: 0 syscalls, 0 FDs, 0 row-cache locks).
    void submit_ram(EgBatch& b) {
        b.ram_mode = true;
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        const int n = (int) b.ram_ids.size();
        b.left.store(n, std::memory_order_release);
        if (n == 0 || b.ram_layer == nullptr || b.ram_dst == nullptr || b.ram_cols <= 0) {
            b.left.store(0, std::memory_order_release);
            return;
        }
        if (th_.empty() || n <= eg_inline_max()) {
            exec_ram_slice(b, 0, n);
            b.t1.store(now_ns(), std::memory_order_relaxed);
            b.left.store(0, std::memory_order_release);
            return;
        }
        const int step = std::max(32, std::min(512, (n + (int) th_.size() * 2 - 1) / ((int) th_.size() * 2)));
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; i += step, ++jobs) q_.push_back({&b, i, std::min(n, i + step), true});
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }

private:
    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
#if defined(_WIN32)
        WinBatchScratch scratch;
#else
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
#endif
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (quit_ && q_.empty()) break;
                job = q_.front();
                q_.pop_front();
            }
            EgBatch& b = *job.b;
            if (job.ram) {
                exec_ram_slice(b, job.i0, job.i1);
            } else {
#if defined(_WIN32)
                read_batch_win(fds, ufds, scratch, b, job.i0, job.i1);
#else
                for (int i = job.i0; i < job.i1; ++i) b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
#endif
            }
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(job.i1 - job.i0, std::memory_order_acq_rel) == job.i1 - job.i0) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
#if defined(_WIN32)
        scratch.io.reset_handles();
#endif
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
#if defined(_WIN32)
    struct WinBatchScratch {
        os::OverlappedBatchIO io;
        std::vector<os::BatchReadReq> reqs;
        std::vector<os::BatchReadReq> retry_reqs;
        struct ReqMeta {
            int read_idx = 0;
            int file = -1;
        };
        std::vector<ReqMeta> meta;
        struct MxSpan {
            int read_idx = 0;
            size_t off = 0;
            uint32_t n = 0;
        };
        std::vector<MxSpan> mx_spans;
        std::vector<uint8_t> mx_buf;
        std::vector<uint8_t> check_ref;
    };

    void read_batch_win(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, WinBatchScratch& sc,
                        EgBatch& b, int i0, int i1) {
        auto get_fd = [&](int file) -> os::fd_t {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) fds[(size_t) file] = os::open_overlapped_random(paths_[(size_t) file]);
            return fds[(size_t) file];
        };
        auto get_ufd = [&](int file) -> os::fd_t {
            if (file < 0 || file >= (int) ufds.size()) return os::kBadFd;
            if (ufds[(size_t) file] == os::kBadFd) ufds[(size_t) file] = os::open_unbuffered(paths_[(size_t) file]);
            return ufds[(size_t) file];
        };
        auto can_direct = [&](int file, uint64_t off, uint32_t len) -> bool {
            return file >= 0 && (size_t) file < direct_.size() && direct_[(size_t) file] &&
                   len > 0 && os::direct_span(off, len) <= os::OverlappedBatchIO::kSlabBytes;
        };

        sc.reqs.clear();
        sc.retry_reqs.clear();
        sc.meta.clear();
        sc.mx_spans.clear();

        size_t mx_total = 0;
        for (int i = i0; i < i1; ++i) {
            const EgRead& r = b.reads[(size_t) i];
            if (r.mx8) mx_total += r.n;
        }
        if (sc.mx_buf.size() < mx_total) sc.mx_buf.resize(mx_total);

        size_t mx_off = 0;
        for (int i = i0; i < i1; ++i) {
            const EgRead& r = b.reads[(size_t) i];
            b.ok[(size_t) i] = 0;

            bool use_u1 = can_direct(r.file, r.off, r.n);
            os::fd_t h1 = use_u1 ? get_ufd(r.file) : os::kBadFd;
            if (h1 == os::kBadFd) {
                use_u1 = false;
                h1 = get_fd(r.file);
            }
            if (h1 == os::kBadFd) continue;

            const bool dual = (!r.mx8 && r.n2 > 0);
            bool use_u2 = false;
            os::fd_t h2 = os::kBadFd;
            if (dual) {
                use_u2 = can_direct(r.file2, r.off2, r.n2);
                h2 = use_u2 ? get_ufd(r.file2) : os::kBadFd;
                if (h2 == os::kBadFd) {
                    use_u2 = false;
                    h2 = get_fd(r.file2);
                }
                if (h2 == os::kBadFd) continue;
            }

            b.ok[(size_t) i] = 1;
            uint8_t* dst1 = r.dst;
            if (r.mx8) {
                dst1 = sc.mx_buf.data() + mx_off;
                sc.mx_spans.push_back({i, mx_off, r.n});
                mx_off += r.n;
            }

            os::BatchReadReq q1;
            q1.fd = h1;
            q1.off = r.off;
            q1.len = r.n;
            q1.dst = dst1;
            q1.unbuffered = use_u1;
            q1.tag = (uint32_t) sc.reqs.size();
            sc.reqs.push_back(q1);
            sc.meta.push_back({i, r.file});

            if (dual) {
                os::BatchReadReq q2;
                q2.fd = h2;
                q2.off = r.off2;
                q2.len = r.n2;
                q2.dst = r.scales;
                q2.unbuffered = use_u2;
                q2.tag = (uint32_t) sc.reqs.size();
                sc.reqs.push_back(q2);
                sc.meta.push_back({i, r.file2});
            }
        }

        if (sc.reqs.empty()) return;

        os::pread_batch_overlapped(sc.io, sc.reqs.data(), sc.reqs.size());

        // Seamless buffered fallback for any unbuffered read that failed.
        for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
            const os::BatchReadReq& q = sc.reqs[ri];
            if (q.unbuffered && !q.ok) {
                const os::fd_t fb = get_fd(sc.meta[ri].file);
                if (fb == os::kBadFd) continue;
                os::BatchReadReq rq = q;
                rq.fd = fb;
                rq.unbuffered = false;
                rq.tag = (uint32_t) ri;
                rq.ok = 0;
                sc.retry_reqs.push_back(rq);
            }
        }
        if (!sc.retry_reqs.empty()) {
            os::pread_batch_overlapped(sc.io, sc.retry_reqs.data(), sc.retry_reqs.size());
            for (const os::BatchReadReq& rq : sc.retry_reqs) {
                if (rq.ok) {
                    sc.reqs[rq.tag].ok = 1;
                    sc.reqs[rq.tag].unbuffered = false;
                }
            }
        }

        static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;
        if (check) {
            for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
                const os::BatchReadReq& q = sc.reqs[ri];
                if (!q.unbuffered || !q.ok) continue;
                if (sc.check_ref.size() < q.len) sc.check_ref.resize(q.len);
                const os::fd_t f2 = get_fd(sc.meta[ri].file);
                const bool ok = f2 != os::kBadFd && os::pread_full(f2, sc.check_ref.data(), q.len, q.off);
                if (!ok || std::memcmp(sc.check_ref.data(), q.dst, q.len) != 0) ++check_bad_;
                ++check_n_;
            }
        }

        for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
            if (!sc.reqs[ri].ok) b.ok[(size_t) sc.meta[ri].read_idx] = 0;
        }

        for (const WinBatchScratch::MxSpan& sp : sc.mx_spans) {
            if (!b.ok[(size_t) sp.read_idx]) continue;
            const EgRead& r = b.reads[(size_t) sp.read_idx];
            const uint8_t* src = sc.mx_buf.data() + sp.off;
            for (uint32_t k = 0; k < sp.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                r.scales[k] = src[(size_t) k * 33];
                std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
            }
        }
    }
#else
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al, const EgRead& r,
              std::vector<uint8_t>& buf) {
        if ((r.mx8 || r.n2 == 0) && r.file >= 0 && (size_t) r.file < direct_.size() && direct_[(size_t) r.file] &&
            os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) r.file]);
            if (u != os::kBadFd && os::pread_unbuffered(u, al, r.n, r.off)) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buffered too)
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    os::fd_t& f2 = fds[(size_t) r.file];
                    if (f2 == os::kBadFd) f2 = os::open_ro(paths_[(size_t) r.file]);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                if (!r.mx8) {   // (a GGUF's Q6_K / IQ4_NL row: its bytes as they are, the scales inside)
                    std::memcpy(r.dst, src, r.n);
                    return true;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            }   // (else buffered, below)
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
            return fds[(size_t) file];
        };
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            if (r.n2 == 0) return true;
            const os::fd_t f2 = fd(r.file2);
            return f2 != os::kBadFd && os::pread_full(f2, r.scales, r.n2, r.off2);
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }
#endif

    std::vector<std::string> paths_;
    std::vector<char> direct_;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    static void exec_ram_slice(EgBatch& b, int i0, int i1) {
        if (i0 >= i1) return;
        const EgRamLayer& lay = *b.ram_layer;
        const int cols = b.ram_cols;
        const size_t sc_stride = (size_t) b.ram_hd / 32;
        const size_t sc_off = (size_t) cols * b.ram_eg_rb;
        const bool can_pf = lay.w_ptr != nullptr && lay.w_row_bytes > 0;
        const bool can_pf_s = lay.fmt == 3 && lay.s_ptr != nullptr && lay.s_row_bytes > 0;
        constexpr int kPrefetchDist = 16;
        int t = i0 / cols;
        int c = i0 % cols;
        for (int idx = i0; idx < i1; ++idx) {
            if (can_pf && idx + kPrefetchDist < i1) {
                const int64_t pid = b.ram_ids[(size_t) (idx + kPrefetchDist)];
                if (pid >= 0 && (uint64_t) pid < lay.n_rows) {
                    const uint8_t* wp = lay.w_ptr + (uint64_t) pid * (uint64_t) lay.w_row_bytes;
                    eg_prefetch_t0(wp);
                    if (lay.w_row_bytes > 64) eg_prefetch_t0(wp + 64);
                    if (lay.w_row_bytes > 128) eg_prefetch_t0(wp + 128);
                    if (lay.w_row_bytes > 192) eg_prefetch_t0(wp + 192);
                    if (can_pf_s) eg_prefetch_t0(lay.s_ptr + (uint64_t) pid * (uint64_t) lay.s_row_bytes);
                }
            }
            const int64_t id = b.ram_ids[(size_t) idx];
            if (id >= 0) {
                uint8_t* rd0 = b.ram_dst + (size_t) t * b.ram_per;
                eg_ram_copy_row(lay, id, rd0 + (size_t) c * b.ram_eg_rb, rd0 + sc_off + (size_t) c * sc_stride,
                                b.ram_eg_rb, b.ram_hd);
            }
            if (++c == cols) {
                c = 0;
                ++t;
            }
        }
    }
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads or ram_ids [i0, i1)
        bool ram = false;
    };
    std::deque<Job> q_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace strata::ds4
