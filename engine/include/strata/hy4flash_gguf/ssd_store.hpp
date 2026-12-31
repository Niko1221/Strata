#pragma once
// Cleanroom cross-platform Direct-IO SSD Expert Store for Hy4.1-Flash (Plan 3 S1 + S2-SSD + S3 + S4).
//
// Components:
//   1. DirectIoFile & DirectIoQueue (S1):
//      - Windows: CreateFileA(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) + IOCP (QD=32)
//      - Linux:   O_DIRECT + raw Linux io_uring syscall ring (zero liburing dep) with automatic
//                 fallback to 16-thread O_DIRECT pread pool (e.g. under Docker seccomp) and
//                 buffered pread fallback on filesystems that reject O_DIRECT (tmpfs/WSL/9p).
//      - Dual-priority demand > prefetch queues, atomic prefetch cancellation, demand promotion.
//      - prefetch_cold_ranges(): single-call OS page-in hint (PrefetchVirtualMemory / MADV_WILLNEED)
//        when operating on mapped files without the unbuffered store.
//   2. SsdExpertStore (S2-SSD + S3):
//      - Exclusive 3-tier RAM cache under VRAM and above SSD (at most one copy in VRAM or RAM).
//      - Per-size-class arenas (up to 8 classes for mixed-quant GGUFs like IQ3_S / Q4_K_M).
//      - O(1) 32-sample heat/LRU eviction, 8 GiB OS free-RAM floor + dynamic shrink under 4 GiB.
//      - VRAM->RAM put-back (put_begin/put_done) so evicted VRAM experts avoid SSD re-reads.
//      - S3 RAM-first split API: begin_layer() returns RAM-resident experts immediately while SSD
//        reads stream asynchronously in parallel; SSD wait time is tracked separately from CPU compute.
//   3. SsdPrefillReadAhead (S4):
//      - Superchunk sizing from drive speed & missing expert bytes.
//      - Layer-order double-buffered Direct-IO prompt read-ahead with frozen RAM set.

#include "strata/hy4flash_gguf/expert_heat.hpp"
#include "strata/hy4flash_gguf/host_memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define STRATA_HY4_HAVE_IO_URING_HDR 1
#endif
#endif
#endif

namespace strata::hy4_flash {

inline constexpr std::size_t kSsdDirectAlign = 4096;
inline constexpr std::size_t kSsdPlaneSlack  = 8192;

/// P2 hit skipping for S4 prefill staging: reuse RAM-resident experts instead of re-reading them.
inline bool ssd_prefill_skip_hits_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_S4_SKIP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

inline uint64_t ssd_align_down(uint64_t off) noexcept {
    return off & ~(uint64_t(kSsdDirectAlign) - 1ull);
}

inline uint64_t ssd_align_up(uint64_t n) noexcept {
    return (n + uint64_t(kSsdDirectAlign) - 1ull) & ~(uint64_t(kSsdDirectAlign) - 1ull);
}

inline uint64_t ssd_direct_span(uint64_t off, uint64_t len) noexcept {
    if (len == 0) return 0;
    const uint64_t a0 = ssd_align_down(off);
    const uint64_t a1 = ssd_align_up(off + len);
    return a1 - a0;
}

inline void* ssd_alloc_aligned(std::size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const std::size_t sz = (std::size_t) ssd_align_up(bytes);
#ifdef _WIN32
    return VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
    if (sz >= (2u << 20)) (void) ::madvise(p, sz, MADV_HUGEPAGE);
#endif
    return p;
#endif
}

inline void ssd_free_aligned(void* p, std::size_t bytes) noexcept {
    if (!p) return;
#ifdef _WIN32
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    const std::size_t sz = (std::size_t) ssd_align_up(bytes);
    ::munmap(p, sz);
#endif
}

inline void* ssd_reserve_va(std::size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const std::size_t sz = (std::size_t) ssd_align_up(bytes);
#ifdef _WIN32
    return VirtualAlloc(nullptr, sz, MEM_RESERVE, PAGE_NOACCESS);
#else
    void* p = ::mmap(nullptr, sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

inline bool ssd_commit_va(void* p, std::size_t bytes) noexcept {
    if (!p || bytes == 0) return false;
#ifdef _WIN32
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    if (::mprotect(p, bytes, PROT_READ | PROT_WRITE) != 0) return false;
#if defined(MADV_HUGEPAGE)
    if (bytes >= (2u << 20)) (void) ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return true;
#endif
}

inline void ssd_decommit_va(void* p, std::size_t bytes) noexcept {
    if (!p || bytes == 0) return;
#ifdef _WIN32
    VirtualFree(p, bytes, MEM_DECOMMIT);
#else
#if defined(MADV_DONTNEED)
    (void) ::madvise(p, bytes, MADV_DONTNEED);
#endif
    (void) ::mprotect(p, bytes, PROT_NONE);
#endif
}

inline void ssd_release_va(void* p, std::size_t bytes) noexcept {
    if (!p) return;
#ifdef _WIN32
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, (std::size_t) ssd_align_up(bytes));
#endif
}

inline uint64_t ssd_available_ram_bytes() noexcept {
    HostMemory hm{};
    if (host_available_memory(hm) && hm.available > 0) return hm.available;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullAvailPhys);
#else
    if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                std::fclose(mf);
                return kb * 1024ull;
            }
        }
        std::fclose(mf);
    }
#endif
    return ~uint64_t{0};
}

/// S1 Wave-1 OS batch page-in hint for mapped files when RAM < file size (no unbuffered store active).
/// Asks the OS to fetch all missing expert ranges of a layer in a single call.
inline void prefetch_cold_ranges(const std::pair<const void*, std::size_t>* ranges, std::size_t n) noexcept {
    if (!ranges || n == 0) return;
#ifdef _WIN32
    struct MemRangeEntry {
        void* VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, MemRangeEntry*, ULONG);
    static const PrefetchFn fn = []() -> PrefetchFn {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
    }();
    if (!fn) return;
    MemRangeEntry stack_entries[64];
    std::vector<MemRangeEntry> heap_entries;
    MemRangeEntry* dst = stack_entries;
    if (n > 64) {
        heap_entries.resize(n);
        dst = heap_entries.data();
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!ranges[i].first || ranges[i].second == 0) continue;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ranges[i].first) & ~uintptr_t(kSsdDirectAlign - 1);
        const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ranges[i].first) + ranges[i].second + kSsdDirectAlign - 1) &
                             ~uintptr_t(kSsdDirectAlign - 1);
        dst[count].VirtualAddress = reinterpret_cast<void*>(p0);
        dst[count].NumberOfBytes = static_cast<SIZE_T>(p1 - p0);
        ++count;
    }
    if (count > 0) fn(GetCurrentProcess(), static_cast<ULONG_PTR>(count), dst, 0);
#else
    for (std::size_t i = 0; i < n; ++i) {
        if (!ranges[i].first || ranges[i].second == 0) continue;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ranges[i].first) & ~uintptr_t(kSsdDirectAlign - 1);
        const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ranges[i].first) + ranges[i].second + kSsdDirectAlign - 1) &
                             ~uintptr_t(kSsdDirectAlign - 1);
        (void) ::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
    }
#endif
}

// ---------------------------------------------------------------------------
// DirectIoFile: cross-platform unbuffered + buffered fallback handle pair
// ---------------------------------------------------------------------------
class DirectIoFile {
public:
    DirectIoFile() = default;
    ~DirectIoFile() { close(); }
    DirectIoFile(const DirectIoFile&) = delete;
    DirectIoFile& operator=(const DirectIoFile&) = delete;
    DirectIoFile(DirectIoFile&& o) noexcept { move_from(std::move(o)); }
    DirectIoFile& operator=(DirectIoFile&& o) noexcept {
        if (this != &o) { close(); move_from(std::move(o)); }
        return *this;
    }

    bool open(const std::string& path, bool allow_direct = true) {
        close();
        path_ = path;
#ifdef _WIN32
        h_buf_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_buf_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h_buf_, &sz)) { close(); return false; }
        size_ = static_cast<uint64_t>(sz.QuadPart);
        if (allow_direct) {
            h_direct_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_EXISTING,
                                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                                    nullptr);
            if (h_direct_ != INVALID_HANDLE_VALUE) {
                // Probe one aligned 4 KiB sector read to verify filesystem/volume supports NO_BUFFERING.
                if (size_ >= kSsdDirectAlign) {
                    void* probe = ssd_alloc_aligned(kSsdDirectAlign);
                    if (probe) {
                        OVERLAPPED ov{};
                        ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
                        DWORD got = 0;
                        BOOL ok = ReadFile(h_direct_, probe, static_cast<DWORD>(kSsdDirectAlign), &got, &ov);
                        if (!ok && GetLastError() == ERROR_IO_PENDING) {
                            ok = GetOverlappedResult(h_direct_, &ov, &got, TRUE);
                        }
                        if (ov.hEvent) CloseHandle(ov.hEvent);
                        ssd_free_aligned(probe, kSsdDirectAlign);
                        if (ok && got > 0) {
                            direct_ok_ = true;
                        } else {
                            CloseHandle(h_direct_);
                            h_direct_ = INVALID_HANDLE_VALUE;
                        }
                    }
                } else {
                    direct_ok_ = true;
                }
            }
        }
        return true;
#else
        fd_buf_ = ::open(path.c_str(), O_RDONLY);
        if (fd_buf_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_buf_, &st) != 0) { close(); return false; }
        size_ = static_cast<uint64_t>(st.st_size);
        if (allow_direct) {
            fd_direct_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd_direct_ >= 0) {
                if (size_ >= kSsdDirectAlign) {
                    void* probe = ssd_alloc_aligned(kSsdDirectAlign);
                    if (probe) {
                        ssize_t r = -1;
                        do { r = ::pread(fd_direct_, probe, kSsdDirectAlign, 0); } while (r < 0 && errno == EINTR);
                        ssd_free_aligned(probe, kSsdDirectAlign);
                        if (r > 0) {
                            direct_ok_ = true;
                        } else {
                            ::close(fd_direct_);
                            fd_direct_ = -1;
                        }
                    }
                } else {
                    direct_ok_ = true;
                }
            }
        }
        return true;
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (h_direct_ != INVALID_HANDLE_VALUE) { CloseHandle(h_direct_); h_direct_ = INVALID_HANDLE_VALUE; }
        if (h_buf_ != INVALID_HANDLE_VALUE) { CloseHandle(h_buf_); h_buf_ = INVALID_HANDLE_VALUE; }
#else
        if (fd_direct_ >= 0) { ::close(fd_direct_); fd_direct_ = -1; }
        if (fd_buf_ >= 0) { ::close(fd_buf_); fd_buf_ = -1; }
#endif
        direct_ok_ = false;
        size_ = 0;
    }

    bool is_open() const noexcept {
#ifdef _WIN32
        return h_buf_ != INVALID_HANDLE_VALUE;
#else
        return fd_buf_ >= 0;
#endif
    }
    bool direct_ok() const noexcept { return direct_ok_; }
    uint64_t file_size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }

#ifdef _WIN32
    HANDLE direct_handle() const noexcept { return h_direct_; }
    HANDLE buffered_handle() const noexcept { return h_buf_; }
#else
    int direct_fd() const noexcept { return fd_direct_; }
    int buffered_fd() const noexcept { return fd_buf_; }
#endif

    /// Synchronous single direct read into `dst` (sector-aligned, >= ssd_direct_span(off, len)).
    bool pread_direct_aligned(void* dst_aligned, uint64_t off, uint64_t len) const noexcept {
        if (!direct_ok_ || len == 0) return false;
        const uint64_t a0 = ssd_align_down(off);
        const uint64_t span = ssd_direct_span(off, len);
        const uint64_t max_bytes = a0 < size_ ? (size_ - a0) : 0;
        if (max_bytes < (off - a0) + len) return false;
#ifdef _WIN32
        // M9: Set low-order bit 1 on ov.hEvent so synchronous reads on an IOCP-associated handle
        // NEVER post a dangling stack OVERLAPPED* completion packet to DirectIoQueue's IOCP!
        HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ev) return false;
        OVERLAPPED ov{};
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | uintptr_t(1));
        uint64_t done = 0;
        bool ok = true;
        while (done < span) {
            const uint64_t rem = span - done;
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(rem, 64ull << 20));
            const uint64_t pos = a0 + done;
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ResetEvent(ev);
            DWORD got = 0;
            BOOL r = ReadFile(h_direct_, static_cast<uint8_t*>(dst_aligned) + done, want, &got, &ov);
            if (!r) {
                const DWORD gle = GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    r = GetOverlappedResult(h_direct_, &ov, &got, TRUE);
                } else if (gle == ERROR_HANDLE_EOF) {
                    r = TRUE;
                }
            }
            if (!r || got == 0) {
                if (done + got >= (off - a0) + len) break;
                ok = false;
                break;
            }
            done += got;
            if (done >= max_bytes) break;
        }
        CloseHandle(ev);
        return ok && done >= (off - a0) + len;
#else
        uint64_t done = 0;
        while (done < span) {
            const uint64_t want = std::min<uint64_t>(span - done, 64ull << 20);
            const ssize_t r = ::pread(fd_direct_, static_cast<uint8_t*>(dst_aligned) + done,
                                      static_cast<size_t>(want), static_cast<off_t>(a0 + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) break;
            done += static_cast<uint64_t>(r);
            if (done >= max_bytes) break;
        }
        return done >= (off - a0) + len;
#endif
    }

    /// Synchronous single buffered read directly to exact `dst`.
    bool pread_buffered(void* dst, uint64_t off, uint64_t len, bool drop_cache = false) const noexcept {
        if (!is_open() || len == 0 || off + len > size_) return false;
#ifdef _WIN32
        (void) drop_cache;
        // M9: Low-order bit 1 suppresses IOCP queuing for synchronous fallback on IOCP-bound h_buf_.
        HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ev) return false;
        OVERLAPPED ov{};
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | uintptr_t(1));
        uint64_t done = 0;
        bool ok = true;
        while (done < len) {
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(len - done, 64ull << 20));
            const uint64_t pos = off + done;
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ResetEvent(ev);
            DWORD got = 0;
            BOOL r = ReadFile(h_buf_, static_cast<uint8_t*>(dst) + done, want, &got, &ov);
            if (!r && GetLastError() == ERROR_IO_PENDING) {
                r = GetOverlappedResult(h_buf_, &ov, &got, TRUE);
            }
            if (!r || got == 0) { ok = false; break; }
            done += got;
        }
        CloseHandle(ev);
        return ok;
#else
        uint64_t done = 0;
        while (done < len) {
            const uint64_t want = std::min<uint64_t>(len - done, 64ull << 20);
            const ssize_t r = ::pread(fd_buf_, static_cast<uint8_t*>(dst) + done,
                                      static_cast<size_t>(want), static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<uint64_t>(r);
        }
        if (drop_cache) {
            (void) ::posix_fadvise(fd_buf_, static_cast<off_t>(ssd_align_down(off)),
                                   static_cast<off_t>(ssd_direct_span(off, len)), POSIX_FADV_DONTNEED);
        }
        return true;
#endif
    }

private:
    void move_from(DirectIoFile&& o) noexcept {
        path_ = std::move(o.path_);
        size_ = o.size_;
        direct_ok_ = o.direct_ok_;
#ifdef _WIN32
        h_direct_ = o.h_direct_; h_buf_ = o.h_buf_;
        o.h_direct_ = INVALID_HANDLE_VALUE; o.h_buf_ = INVALID_HANDLE_VALUE;
#else
        fd_direct_ = o.fd_direct_; fd_buf_ = o.fd_buf_;
        o.fd_direct_ = -1; o.fd_buf_ = -1;
#endif
        o.size_ = 0;
        o.direct_ok_ = false;
    }

    std::string path_;
    uint64_t size_ = 0;
    bool direct_ok_ = false;
#ifdef _WIN32
    HANDLE h_direct_ = INVALID_HANDLE_VALUE;
    HANDLE h_buf_ = INVALID_HANDLE_VALUE;
#else
    int fd_direct_ = -1;
    int fd_buf_ = -1;
#endif
};

// ---------------------------------------------------------------------------
// DirectIoQueue: high-QD async unbuffered SSD reader
//   - Windows: IOCP overlapped queue (QD up to 32) on FILE_FLAG_NO_BUFFERING
//   - Linux:   raw io_uring SQ/CQ ring (QD up to 32) when permitted, else
//              multi-threaded O_DIRECT pread worker pool (16 threads = QD 16)
//   - Dual-priority demand > prefetch queues + demand promotion + cancellation
// ---------------------------------------------------------------------------
class DirectIoQueue {
public:
    struct Job {
        const DirectIoFile* file = nullptr;
        uint64_t off = 0;
        uint64_t len = 0;
        uint8_t* dst = nullptr;            ///< aligned landing buffer (if !exact) or exact target (if exact)
        uint8_t* keep = nullptr;           ///< if non-null and !exact: memmove dst+lead -> keep
        bool exact = false;                ///< if true: bounce through thread-local aligned buffer to dst
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        std::atomic<bool>* cancel = nullptr;
        uint64_t tag = 0;                  ///< optional slot/expert key for demand promotion
    };

    explicit DirectIoQueue(int workers = 16, bool allow_uring = true)
        : workers_(std::max(1, std::min(workers, 32))) {
        (void) allow_uring;
#ifdef _WIN32
        iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (iocp_ != nullptr) {
            backend_ = "win_iocp_direct";
            iocp_thread_ = std::thread([this] { win_iocp_loop(); });
            return;
        }
#elif defined(STRATA_HY4_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        if (allow_uring && init_linux_io_uring(64)) {
            backend_ = "linux_io_uring_direct";
            uring_thread_ = std::thread([this] { linux_uring_loop(); });
            return;
        }
#endif
        backend_ = "pread_direct_pool";
        for (int i = 0; i < workers_; ++i) pool_.emplace_back([this] { worker_loop(); });
    }

    ~DirectIoQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
#ifdef _WIN32
        if (iocp_ != nullptr) PostQueuedCompletionStatus(iocp_, 0, 0, nullptr);
        if (iocp_thread_.joinable()) iocp_thread_.join();
        if (iocp_ != nullptr) { CloseHandle(iocp_); iocp_ = nullptr; }
#elif defined(STRATA_HY4_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        if (uring_thread_.joinable()) uring_thread_.join();
        close_linux_io_uring();
#endif
        for (auto& t : pool_) if (t.joinable()) t.join();
    }

    DirectIoQueue(const DirectIoQueue&) = delete;
    DirectIoQueue& operator=(const DirectIoQueue&) = delete;

    void push(const Job* jobs, int n, bool low_priority = false) {
        if (!jobs || n <= 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto& q = low_priority ? q_low_ : q_high_;
            for (int i = 0; i < n; ++i) q.push_back(jobs[i]);
        }
#ifdef _WIN32
        if (iocp_ != nullptr) PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
#endif
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }

    /// Plan 3 S2: if a prefetched expert becomes a real demand miss, move its queued reads to high priority.
    int promote_demand(uint64_t tag) {
        int moved = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = q_low_.begin(); it != q_low_.end();) {
                if (it->tag == tag) {
                    Job j = *it;
                    j.cancel = nullptr; // real demand read must not be cancelled as stale prefetch
                    q_high_.push_back(j);
                    it = q_low_.erase(it);
                    ++moved;
                } else {
                    ++it;
                }
            }
        }
        if (moved > 0) {
#ifdef _WIN32
            if (iocp_ != nullptr) PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
#endif
            cv_.notify_all();
        }
        return moved;
    }

    void wait_any(int timeout_us = 2000) {
        std::unique_lock<std::mutex> lk(done_mu_);
        const uint64_t seen = done_seq_;
        done_cv_.wait_for(lk, std::chrono::microseconds(timeout_us), [&] { return done_seq_ != seen; });
    }

    const char* backend_name() const noexcept { return backend_; }
    uint64_t direct_bytes() const noexcept { return direct_bytes_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const noexcept { return buffered_bytes_.load(std::memory_order_relaxed); }
    uint64_t jobs_done() const noexcept { return jobs_done_.load(std::memory_order_relaxed); }
    double busy_ms() const noexcept { return static_cast<double>(busy_us_.load(std::memory_order_relaxed)) * 1e-3; }

private:
    void signal_complete(const Job& j, bool ok) {
        if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
        if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
        jobs_done_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            ++done_seq_;
        }
        done_cv_.notify_all();
    }

    bool execute_sync_job(const Job& j) {
        if (!j.file || !j.file->is_open() || j.len == 0 || !j.dst) return false;
        const uint64_t lead = j.off % kSsdDirectAlign;
        if (j.exact) {
            thread_local void* tl_bounce = nullptr;
            thread_local std::size_t tl_cap = 0;
            const std::size_t need = static_cast<std::size_t>(ssd_direct_span(j.off, j.len));
            if (j.file->direct_ok()) {
                if (tl_cap < need) {
                    if (tl_bounce) ssd_free_aligned(tl_bounce, tl_cap);
                    tl_cap = std::max<std::size_t>(need, 4u << 20);
                    tl_bounce = ssd_alloc_aligned(tl_cap);
                    if (!tl_bounce) tl_cap = 0;
                }
                if (tl_bounce && j.file->pread_direct_aligned(tl_bounce, j.off, j.len)) {
                    std::memcpy(j.dst, static_cast<const uint8_t*>(tl_bounce) + lead, static_cast<size_t>(j.len));
                    direct_bytes_.fetch_add(j.len, std::memory_order_relaxed);
                    return true;
                }
            }
            if (j.file->pread_buffered(j.dst, j.off, j.len, true)) {
                buffered_bytes_.fetch_add(j.len, std::memory_order_relaxed);
                return true;
            }
            return false;
        }
        if (j.file->direct_ok() &&
            (reinterpret_cast<uintptr_t>(j.dst) & (kSsdDirectAlign - 1)) == 0 &&
            j.file->pread_direct_aligned(j.dst, j.off, j.len)) {
            if (j.keep != nullptr) std::memmove(j.keep, j.dst + lead, static_cast<size_t>(j.len));
            direct_bytes_.fetch_add(j.len, std::memory_order_relaxed);
            return true;
        }
        if (j.file->pread_buffered(j.keep ? j.keep : (j.dst + lead), j.off, j.len, true)) {
            buffered_bytes_.fetch_add(j.len, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    void worker_loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_high_.empty() || !q_low_.empty(); });
                if (quit_ && q_high_.empty() && q_low_.empty()) return;
                auto& q = q_high_.empty() ? q_low_ : q_high_;
                j = q.front();
                q.pop_front();
            }
            if (j.cancel != nullptr && j.cancel->load(std::memory_order_acquire)) {
                signal_complete(j, false);
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = execute_sync_job(j);
            busy_us_.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count()),
                std::memory_order_relaxed);
            signal_complete(j, ok);
        }
    }

#ifdef _WIN32
    static constexpr ULONG_PTR kWakeKey = 1;
    static constexpr ULONG_PTR kIoKey   = 2;
    static constexpr int kWinMaxInflight = 32;

    void win_ensure_associated(HANDLE h) {
        if (h == INVALID_HANDLE_VALUE) return;
        for (HANDLE x : associated_) if (x == h) return;
        CreateIoCompletionPort(h, iocp_, kIoKey, 0);
        associated_.push_back(h);
    }

    void win_iocp_loop() {
        struct Slot {
            OVERLAPPED ov{};
            Job job{};
            bool active = false;
            bool used_direct = false;
            void* bounce = nullptr;
            std::size_t bounce_cap = 0;
            uint64_t aligned_off = 0;
            uint64_t want_span = 0;
            std::chrono::steady_clock::time_point t0{};
        };
        std::vector<Slot> slots(kWinMaxInflight);
        int inflight = 0;

        auto free_bounces = [&] {
            for (auto& s : slots) {
                if (s.bounce) { ssd_free_aligned(s.bounce, s.bounce_cap); s.bounce = nullptr; s.bounce_cap = 0; }
            }
        };

        auto pop_job = [&](Job& out) -> bool {
            std::lock_guard<std::mutex> lk(mu_);
            if (q_high_.empty() && q_low_.empty()) return false;
            auto& q = q_high_.empty() ? q_low_ : q_high_;
            out = q.front();
            q.pop_front();
            return true;
        };

        auto finish_slot = [&](Slot& s, bool ok) {
            const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - s.t0).count();
            busy_us_.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
            if (ok) {
                const uint64_t lead = s.job.off % kSsdDirectAlign;
                if (s.used_direct) {
                    if (s.job.exact) {
                        std::memcpy(s.job.dst, static_cast<const uint8_t*>(s.bounce) + lead,
                                    static_cast<size_t>(s.job.len));
                    } else if (s.job.keep != nullptr) {
                        std::memmove(s.job.keep, s.job.dst + lead, static_cast<size_t>(s.job.len));
                    }
                    direct_bytes_.fetch_add(s.job.len, std::memory_order_relaxed);
                } else {
                    if (!s.job.exact && s.job.keep != nullptr) {
                        // Buffered read landed straight into keep.
                    }
                    buffered_bytes_.fetch_add(s.job.len, std::memory_order_relaxed);
                }
            }
            s.active = false;
            --inflight;
            signal_complete(s.job, ok);
        };

        auto submit_more = [&] {
            while (inflight < kWinMaxInflight) {
                int sid = -1;
                for (int i = 0; i < kWinMaxInflight; ++i) if (!slots[i].active) { sid = i; break; }
                if (sid < 0) break;
                Job j;
                if (!pop_job(j)) break;
                if (j.cancel != nullptr && j.cancel->load(std::memory_order_acquire)) {
                    signal_complete(j, false);
                    continue;
                }
                if (!j.file || !j.file->is_open() || j.len == 0 || !j.dst || j.len > (64ull << 20)) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = execute_sync_job(j);
                    busy_us_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
                    signal_complete(j, ok);
                    continue;
                }
                Slot& s = slots[sid];
                s.job = j;
                s.t0 = std::chrono::steady_clock::now();
                std::memset(&s.ov, 0, sizeof(s.ov));

                const bool can_direct = j.file->direct_ok() &&
                    (j.exact || ((reinterpret_cast<uintptr_t>(j.dst) & (kSsdDirectAlign - 1)) == 0));
                HANDLE h = INVALID_HANDLE_VALUE;
                void* target = nullptr;
                DWORD want = 0;
                uint64_t file_pos = 0;
                if (can_direct) {
                    const uint64_t span = ssd_direct_span(j.off, j.len);
                    if (j.exact) {
                        if (s.bounce_cap < span) {
                            if (s.bounce) ssd_free_aligned(s.bounce, s.bounce_cap);
                            s.bounce_cap = std::max<std::size_t>(static_cast<std::size_t>(span), 2u << 20);
                            s.bounce = ssd_alloc_aligned(s.bounce_cap);
                            if (!s.bounce) s.bounce_cap = 0;
                        }
                        target = s.bounce;
                    } else {
                        target = j.dst;
                    }
                    if (target != nullptr && span <= (64ull << 20)) {
                        h = j.file->direct_handle();
                        file_pos = ssd_align_down(j.off);
                        want = static_cast<DWORD>(span);
                        s.used_direct = true;
                        s.aligned_off = file_pos;
                        s.want_span = span;
                    }
                }
                if (h == INVALID_HANDLE_VALUE) {
                    h = j.file->buffered_handle();
                    file_pos = j.off;
                    want = static_cast<DWORD>(j.len);
                    target = j.exact ? j.dst : (j.keep ? j.keep : (j.dst + (j.off % kSsdDirectAlign)));
                    s.used_direct = false;
                    s.aligned_off = file_pos;
                    s.want_span = j.len;
                }
                win_ensure_associated(h);
                s.ov.Offset = static_cast<DWORD>(file_pos & 0xffffffffull);
                s.ov.OffsetHigh = static_cast<DWORD>(file_pos >> 32);
                s.active = true;
                ++inflight;
                DWORD got = 0;
                const BOOL r = ReadFile(h, target, want, &got, &s.ov);
                if (!r) {
                    const DWORD gle = GetLastError();
                    if (gle != ERROR_IO_PENDING) {
                        // Direct failed synchronously -> fall back cleanly to sync read.
                        s.active = false;
                        --inflight;
                        const bool ok = execute_sync_job(j);
                        signal_complete(j, ok);
                    }
                }
            }
        };

        for (;;) {
            submit_more();
            bool should_exit = false;
            if (inflight == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                should_exit = quit_ && q_high_.empty() && q_low_.empty();
            }
            if (should_exit) break;

            DWORD transferred = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp_, &transferred, &key, &ov, inflight > 0 ? 50 : 200);
            if (ov == nullptr) continue;
            if (key != kIoKey) continue;
            auto* sp = reinterpret_cast<Slot*>(ov);
            const uint64_t lead = sp->used_direct ? (sp->job.off % kSsdDirectAlign) : 0;
            const bool enough = (ok || GetLastError() == ERROR_HANDLE_EOF) &&
                                static_cast<uint64_t>(transferred) >= lead + sp->job.len;
            if (!enough && sp->used_direct) {
                // Retry transparently on buffered path if an edge EOF/alignment error occurred.
                Job retry = sp->job;
                sp->active = false;
                --inflight;
                const bool bok = execute_sync_job(retry);
                signal_complete(retry, bok);
            } else {
                finish_slot(*sp, enough);
            }
        }
        free_bounces();
    }

    HANDLE iocp_ = nullptr;
    std::thread iocp_thread_;
    std::vector<HANDLE> associated_;
#elif defined(STRATA_HY4_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    static constexpr int kUringMaxInflight = 32;

    bool init_linux_io_uring(unsigned entries) {
        struct io_uring_params p{};
        const int fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) return false;
        ur_fd_ = fd;
        ur_sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        ur_cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        ur_sq_ring_ = ::mmap(nullptr, ur_sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                             ur_fd_, IORING_OFF_SQ_RING);
        ur_cq_ring_ = ::mmap(nullptr, ur_cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                             ur_fd_, IORING_OFF_CQ_RING);
        ur_sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        ur_sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, ur_sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   ur_fd_, IORING_OFF_SQES));
        if (ur_sq_ring_ == MAP_FAILED || ur_cq_ring_ == MAP_FAILED || ur_sqes_ == MAP_FAILED) {
            close_linux_io_uring();
            return false;
        }
        auto* sqb = static_cast<uint8_t*>(ur_sq_ring_);
        auto* cqb = static_cast<uint8_t*>(ur_cq_ring_);
        ur_sq_head_  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        ur_sq_tail_  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        ur_sq_mask_  = *reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        ur_sq_array_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        ur_cq_head_  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        ur_cq_tail_  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        ur_cq_mask_  = *reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        ur_cqes_     = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        // Probe one IORING_OP_NOP to verify io_uring_enter is allowed by container/seccomp policy.
        {
            const uint32_t tail = *ur_sq_tail_;
            const uint32_t idx = tail & ur_sq_mask_;
            struct io_uring_sqe& sqe = ur_sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_NOP;
            sqe.user_data = 0x55AAu;
            ur_sq_array_[idx] = idx;
            __atomic_store_n(ur_sq_tail_, tail + 1, __ATOMIC_RELEASE);
            long rc = 0;
            do {
                rc = ::syscall(__NR_io_uring_enter, ur_fd_, 1u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
            } while (rc < 0 && errno == EINTR);
            if (rc < 0) {
                close_linux_io_uring();
                return false;
            }
            const uint32_t chead = *ur_cq_head_;
            const uint32_t ctail = __atomic_load_n(ur_cq_tail_, __ATOMIC_ACQUIRE);
            if (chead == ctail) {
                close_linux_io_uring();
                return false;
            }
            __atomic_store_n(ur_cq_head_, ctail, __ATOMIC_RELEASE);
        }
        return true;
    }

    void close_linux_io_uring() {
        if (ur_sqes_ && ur_sqes_ != MAP_FAILED) { ::munmap(ur_sqes_, ur_sqes_sz_); ur_sqes_ = nullptr; }
        if (ur_cq_ring_ && ur_cq_ring_ != MAP_FAILED) { ::munmap(ur_cq_ring_, ur_cq_ring_sz_); ur_cq_ring_ = nullptr; }
        if (ur_sq_ring_ && ur_sq_ring_ != MAP_FAILED) { ::munmap(ur_sq_ring_, ur_sq_ring_sz_); ur_sq_ring_ = nullptr; }
        if (ur_fd_ >= 0) { ::close(ur_fd_); ur_fd_ = -1; }
    }

    void linux_uring_loop() {
        struct Slot {
            Job job{};
            bool active = false;
            bool used_direct = false;
            void* bounce = nullptr;
            std::size_t bounce_cap = 0;
            uint64_t want_span = 0;
            std::chrono::steady_clock::time_point t0{};
        };
        std::vector<Slot> slots(kUringMaxInflight);
        int inflight = 0;

        auto free_bounces = [&] {
            for (auto& s : slots) {
                if (s.bounce) { ssd_free_aligned(s.bounce, s.bounce_cap); s.bounce = nullptr; s.bounce_cap = 0; }
            }
        };

        for (;;) {
            if (inflight == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_high_.empty() || !q_low_.empty(); });
                if (quit_ && q_high_.empty() && q_low_.empty()) break;
            }

            // Fill SQ up to kUringMaxInflight concurrent reads.
            unsigned to_submit = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                while (inflight < kUringMaxInflight && (!q_high_.empty() || !q_low_.empty())) {
                    int sid = -1;
                    for (int i = 0; i < kUringMaxInflight; ++i) if (!slots[i].active) { sid = i; break; }
                    if (sid < 0) break;
                    auto& q = q_high_.empty() ? q_low_ : q_high_;
                    Job j = q.front();
                    q.pop_front();
                    if (j.cancel != nullptr && j.cancel->load(std::memory_order_acquire)) {
                        signal_complete(j, false);
                        continue;
                    }
                    if (!j.file || !j.file->is_open() || j.len == 0 || !j.dst || j.len > (64ull << 20)) {
                        const bool ok = execute_sync_job(j);
                        signal_complete(j, ok);
                        continue;
                    }
                    Slot& s = slots[sid];
                    s.job = j;
                    s.t0 = std::chrono::steady_clock::now();
                    const bool can_direct = j.file->direct_ok() &&
                        (j.exact || ((reinterpret_cast<uintptr_t>(j.dst) & (kSsdDirectAlign - 1)) == 0));
                    int fd = -1;
                    void* target = nullptr;
                    uint64_t file_pos = 0;
                    uint32_t want = 0;
                    if (can_direct) {
                        const uint64_t span = ssd_direct_span(j.off, j.len);
                        if (j.exact) {
                            if (s.bounce_cap < span) {
                                if (s.bounce) ssd_free_aligned(s.bounce, s.bounce_cap);
                                s.bounce_cap = std::max<std::size_t>(static_cast<std::size_t>(span), 2u << 20);
                                s.bounce = ssd_alloc_aligned(s.bounce_cap);
                                if (!s.bounce) s.bounce_cap = 0;
                            }
                            target = s.bounce;
                        } else {
                            target = j.dst;
                        }
                        if (target != nullptr && span <= (64ull << 20)) {
                            fd = j.file->direct_fd();
                            file_pos = ssd_align_down(j.off);
                            want = static_cast<uint32_t>(span);
                            s.used_direct = true;
                            s.want_span = span;
                        }
                    }
                    if (fd < 0) {
                        fd = j.file->buffered_fd();
                        file_pos = j.off;
                        want = static_cast<uint32_t>(j.len);
                        target = j.exact ? j.dst : (j.keep ? j.keep : (j.dst + (j.off % kSsdDirectAlign)));
                        s.used_direct = false;
                        s.want_span = j.len;
                    }

                    const uint32_t tail = *ur_sq_tail_;
                    const uint32_t idx = tail & ur_sq_mask_;
                    struct io_uring_sqe& sqe = ur_sqes_[idx];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = IORING_OP_READ;
                    sqe.fd = fd;
                    sqe.off = file_pos;
                    sqe.addr = reinterpret_cast<uint64_t>(target);
                    sqe.len = want;
                    sqe.user_data = static_cast<uint64_t>(sid);
                    ur_sq_array_[idx] = idx;
                    __atomic_store_n(ur_sq_tail_, tail + 1, __ATOMIC_RELEASE);
                    s.active = true;
                    ++inflight;
                    ++to_submit;
                }
            }

            if (to_submit > 0 || inflight > 0) {
                const unsigned min_complete = inflight > 0 ? 1u : 0u;
                const unsigned flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u;
                long rc = 0;
                do {
                    rc = ::syscall(__NR_io_uring_enter, ur_fd_, to_submit, min_complete, flags, nullptr, 0);
                } while (rc < 0 && errno == EINTR);
                if (rc < 0 && errno != EAGAIN && errno != EBUSY) {
                    // Kernel/seccomp rejected io_uring_enter: drain active slots synchronously so we never deadlock.
                    for (int i = 0; i < kUringMaxInflight; ++i) {
                        if (!slots[i].active) continue;
                        Job retry = slots[i].job;
                        slots[i].active = false;
                        --inflight;
                        const bool bok = execute_sync_job(retry);
                        signal_complete(retry, bok);
                    }
                    continue;
                }
            }

            // Reap all available CQEs.
            uint32_t head = *ur_cq_head_;
            const uint32_t tail = __atomic_load_n(ur_cq_tail_, __ATOMIC_ACQUIRE);
            while (head != tail) {
                const struct io_uring_cqe& cqe = ur_cqes_[head & ur_cq_mask_];
                const int sid = static_cast<int>(cqe.user_data);
                const int32_t res = cqe.res;
                ++head;
                if (sid < 0 || sid >= kUringMaxInflight || !slots[sid].active) continue;
                Slot& s = slots[sid];
                const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - s.t0).count();
                busy_us_.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
                const uint64_t lead = s.used_direct ? (s.job.off % kSsdDirectAlign) : 0;
                bool ok = (res > 0) && (static_cast<uint64_t>(res) >= lead + s.job.len);
                if (ok) {
                    if (s.used_direct) {
                        if (s.job.exact) {
                            std::memcpy(s.job.dst, static_cast<const uint8_t*>(s.bounce) + lead,
                                        static_cast<size_t>(s.job.len));
                        } else if (s.job.keep != nullptr) {
                            std::memmove(s.job.keep, s.job.dst + lead, static_cast<size_t>(s.job.len));
                        }
                        direct_bytes_.fetch_add(s.job.len, std::memory_order_relaxed);
                    } else {
                        buffered_bytes_.fetch_add(s.job.len, std::memory_order_relaxed);
                    }
                    s.active = false;
                    --inflight;
                    signal_complete(s.job, true);
                } else {
                    Job retry = s.job;
                    s.active = false;
                    --inflight;
                    const bool bok = execute_sync_job(retry);
                    signal_complete(retry, bok);
                }
            }
            __atomic_store_n(ur_cq_head_, head, __ATOMIC_RELEASE);
        }
        free_bounces();
    }

    int ur_fd_ = -1;
    void* ur_sq_ring_ = nullptr;
    void* ur_cq_ring_ = nullptr;
    struct io_uring_sqe* ur_sqes_ = nullptr;
    std::size_t ur_sq_ring_sz_ = 0, ur_cq_ring_sz_ = 0, ur_sqes_sz_ = 0;
    uint32_t *ur_sq_head_ = nullptr, *ur_sq_tail_ = nullptr, *ur_sq_array_ = nullptr;
    uint32_t *ur_cq_head_ = nullptr, *ur_cq_tail_ = nullptr;
    uint32_t ur_sq_mask_ = 0, ur_cq_mask_ = 0;
    struct io_uring_cqe* ur_cqes_ = nullptr;
    std::thread uring_thread_;
#endif

    int workers_ = 16;
    const char* backend_ = "none";
    std::vector<std::thread> pool_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_high_, q_low_;
    uint64_t done_seq_ = 0;
    bool quit_ = false;
    std::atomic<uint64_t> direct_bytes_{0}, buffered_bytes_{0}, jobs_done_{0}, busy_us_{0};
};

// ---------------------------------------------------------------------------
// SsdExpertStore (Plan 3 S2-SSD + S3):
// Exclusive 3-tier RAM store (VRAM | RAM | SSD-only) with per-size-class arenas,
// 32-sample heat eviction, 8 GiB OS free-RAM floor, VRAM->RAM put-back,
// demand promotion over prefetches, and S3 RAM-first / SSD-as-landed compute.
// ---------------------------------------------------------------------------
class SsdExpertStore {
public:
    static constexpr int kMaxClasses = 32;  // matches ExpertSlices::kMaxPools for mixed-quant GSQ-RCO layers
    static constexpr int kEvictSamples = 32;
    static constexpr std::size_t kChunkSlots = 64;

    struct LayerSpec {
        int block = 0;
        int n_expert = 0;
        int size_class = 0;
        int file_idx[3] = {0, 0, 0};
        uint64_t file_off[3] = {0, 0, 0};
        std::size_t stride[3] = {0, 0, 0};
    };

    struct Config {
        std::size_t budget_bytes = 0;           ///< max total RAM across all size classes
        std::size_t floor_bytes = 8ull << 30;   ///< OS headroom floor (Plan 3 S2: 8 GiB)
        std::size_t shrink_floor = 4ull << 30;  ///< live shrink trigger (Plan 3 Sec 9: < 4 GiB)
        int io_threads = 16;
        bool allow_uring = true;
        bool allow_direct = true;
        /// Plan 3 S9: optional mirror/secondary-drive shard paths (same order or single matching shard path)
        /// for read-striping across two NVMe drives from one shared DirectIoQueue.
        std::vector<std::string> mirror_paths;
    };

    struct Stats {
        std::atomic<uint64_t> ram_hits{0};
        std::atomic<uint64_t> ssd_misses{0};
        std::atomic<uint64_t> prefetched{0};
        std::atomic<uint64_t> prefetch_used{0};
        std::atomic<uint64_t> prefetch_promoted{0};
        std::atomic<uint64_t> evictions{0};
        std::atomic<uint64_t> put_backs{0};
        std::atomic<uint64_t> ssd_bytes_read{0};
        std::atomic<uint64_t> ssd_wait_ns{0};
        std::atomic<uint64_t> read_fails{0};
        std::atomic<uint64_t> shrunk_chunks{0};
    };

    SsdExpertStore() = default;
    ~SsdExpertStore() { shutdown(); }
    SsdExpertStore(const SsdExpertStore&) = delete;
    SsdExpertStore& operator=(const SsdExpertStore&) = delete;

    bool init(const Config& cfg, const std::vector<std::string>& file_paths,
              const std::vector<LayerSpec>& layers, std::string& err) {
        shutdown();
        cfg_ = cfg;
        layers_ = layers;
        if (file_paths.empty() || layers.empty()) {
            err = "ssd_store: empty file or layer specification";
            return false;
        }
        files_.resize(file_paths.size());
        mirror_files_.clear();
        mirror_files_.resize(file_paths.size());
        has_mirror_ = false;
        for (std::size_t i = 0; i < file_paths.size(); ++i) {
            if (!files_[i].open(file_paths[i], cfg.allow_direct)) {
                err = "ssd_store: cannot open " + file_paths[i];
                shutdown();
                return false;
            }
            // Plan 3 S9: open optional mirror drive copy of the same shard (verified exact size match!)
            if (i < cfg.mirror_paths.size() && !cfg.mirror_paths[i].empty()) {
                if (mirror_files_[i].open(cfg.mirror_paths[i], cfg.allow_direct) &&
                    mirror_files_[i].file_size() == files_[i].file_size()) {
                    has_mirror_ = true;
                } else {
                    mirror_files_[i].close();
                }
            }
        }
        // Build size classes from layers.
        n_classes_ = 0;
        std::array<std::size_t, kMaxClasses> class_weight{};
        for (const auto& ls : layers_) {
            if (ls.size_class < 0 || ls.size_class >= kMaxClasses) {
                err = "ssd_store: size_class out of range";
                shutdown();
                return false;
            }
            n_classes_ = std::max(n_classes_, ls.size_class + 1);
            auto& cl = classes_[ls.size_class];
            std::size_t off = kSsdPlaneSlack;
            for (int r = 0; r < 3; ++r) {
                cl.plane_off[r] = off;
                cl.plane_stride[r] = std::max(cl.plane_stride[r], ls.stride[r]);
                off += ssd_align_up(cl.plane_stride[r]) + kSsdPlaneSlack;
            }
            cl.slot_bytes = static_cast<std::size_t>(ssd_align_up(off + kSsdPlaneSlack));
            class_weight[ls.size_class] += static_cast<std::size_t>(ls.n_expert) *
                                           (ls.stride[0] + ls.stride[1] + ls.stride[2]);
        }
        std::size_t total_weight = 0;
        for (int c = 0; c < n_classes_; ++c) total_weight += class_weight[c];
        if (total_weight == 0 || cfg_.budget_bytes == 0) {
            err = "ssd_store: zero budget or empty expert weights";
            shutdown();
            return false;
        }
        // Proportional budget across size classes (minimum 32 slots per active class).
        for (int c = 0; c < n_classes_; ++c) {
            if (class_weight[c] == 0) continue;
            auto& cl = classes_[c];
            const std::size_t share = static_cast<std::size_t>(
                (double(cfg_.budget_bytes) * double(class_weight[c])) / double(total_weight));
            cl.n_max = std::max<std::size_t>(32, share / cl.slot_bytes);
            cl.arena_bytes = ((cl.n_max + kChunkSlots - 1) / kChunkSlots) * kChunkSlots * cl.slot_bytes;
            cl.arena = static_cast<uint8_t*>(ssd_reserve_va(cl.arena_bytes));
            if (!cl.arena) {
                err = "ssd_store: virtual arena reserve failed";
                shutdown();
                return false;
            }
            cl.slots.reset(new Slot[cl.n_max]);
            // M4: Guarantee initial minimum RAM commitment even when free RAM is near floor_bytes
            // so the SSD store never silently starts with n_alloc == 0 and fails every miss.
            if (!grow_class_locked(c, /*force_min=*/true)) {
                err = "ssd_store: minimum initial RAM commit failed for class " + std::to_string(c);
                shutdown();
                return false;
            }
        }
        last_shrink_check_ = std::chrono::steady_clock::now();

        max_block_ = 0;
        max_expert_ = 0;
        for (const auto& ls : layers_) {
            max_block_ = std::max(max_block_, ls.block + 1);
            max_expert_ = std::max(max_expert_, ls.n_expert);
        }
        layer_by_block_.assign(static_cast<std::size_t>(max_block_), -1);
        for (std::size_t i = 0; i < layers_.size(); ++i)
            layer_by_block_[static_cast<std::size_t>(layers_[i].block)] = static_cast<int>(i);
        where_.assign(static_cast<std::size_t>(max_block_) * static_cast<std::size_t>(max_expert_), -1);
        heat_.reset(where_.size());
        io_ = std::make_unique<DirectIoQueue>(cfg_.io_threads, cfg_.allow_uring);
        active_ = true;
        return true;
    }

    void shutdown() {
        active_ = false;
        io_.reset();
        for (int c = 0; c < n_classes_; ++c) {
            auto& cl = classes_[c];
            if (cl.arena) { ssd_release_va(cl.arena, cl.arena_bytes); cl.arena = nullptr; }
            cl.slots.reset();
            cl.chunk_starts.clear();
            cl.n_max = cl.n_alloc = cl.chunks = cl.free_hint = cl.evict_hand = 0;
            cl.arena_bytes = 0;
        }
        files_.clear();
        mirror_files_.clear();
        has_mirror_ = false;
        layers_.clear();
        layer_by_block_.clear();
        where_.clear();
        n_classes_ = 0;
    }

    bool active() const noexcept { return active_; }
    bool has_mirror() const noexcept { return has_mirror_; }
    const char* io_backend() const noexcept { return io_ ? io_->backend_name() : "none"; }
    bool any_direct() const noexcept {
        for (const auto& f : files_) if (f.direct_ok()) return true;
        return false;
    }
    const Stats& stats() const noexcept { return st_; }
    DirectIoQueue* queue() const noexcept { return io_.get(); }
    const DirectIoFile* file_at(int idx) const noexcept {
        return (idx >= 0 && static_cast<std::size_t>(idx) < files_.size()) ? &files_[idx] : nullptr;
    }
    /// Plan 3 S9: stripe reads across primary and mirror drive copies when configured.
    const DirectIoFile* pick_file_striped(int idx, uint64_t stripe_key) const noexcept {
        if (idx < 0 || static_cast<std::size_t>(idx) >= files_.size()) return nullptr;
        if (has_mirror_ && static_cast<std::size_t>(idx) < mirror_files_.size() &&
            mirror_files_[static_cast<std::size_t>(idx)].is_open() && (stripe_key & 1ull) != 0) {
            return &mirror_files_[static_cast<std::size_t>(idx)];
        }
        return &files_[static_cast<std::size_t>(idx)];
    }
    const DirectIoFile* mirror_at(int idx) const noexcept {
        if (idx < 0 || static_cast<std::size_t>(idx) >= mirror_files_.size()) return nullptr;
        return mirror_files_[static_cast<std::size_t>(idx)].is_open() ? &mirror_files_[static_cast<std::size_t>(idx)] : nullptr;
    }
    /// Plan 3 Y2: notify heat table whether speculative drafting is active (3*fast vs 6*fast).
    void set_drafting(bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        heat_.set_drafting(on);
    }
    /// Plan 3 Y2: record near-miss experts (ranks 17..32) into the RAM heat table.
    void observe_near_miss(int block, const int* experts, int n) {
        if (!active_ || !experts || n <= 0 || block < 0 || block >= max_block_) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int e = experts[i];
            if (e >= 0 && e < max_expert_)
                heat_.observe_near_miss(static_cast<std::size_t>(block) * max_expert_ + static_cast<std::size_t>(e));
        }
    }
    /// Plan 3 S5: populate the RAM expert store directly from a completed superchunk's layer buffer
    /// (zero extra SSD reads!) for the hottest experts observed during a long prompt.
    std::size_t admit_from_layer_buffer(int block, const uint8_t* planes[3], const std::vector<int>& hot_experts) {
        if (!active_ || !planes[0] || !planes[1] || !planes[2] || hot_experts.empty()) return 0;
        if (block < 0 || block >= max_block_) return 0;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return 0;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        auto& cl = classes_[ls.size_class];
        std::size_t admitted = 0;
        std::lock_guard<std::mutex> lk(mu_);
        for (int e : hot_experts) {
            if (e < 0 || e >= ls.n_expert) continue;
            const std::size_t key = static_cast<std::size_t>(block) * max_expert_ + static_cast<std::size_t>(e);
            heat_.observe(key);
            if (where_[key] >= 0) continue; // already resident in RAM store
            const int s = take_slot_locked(ls.size_class);
            if (s < 0) break;
            Slot& sp = cl.slots[static_cast<std::size_t>(s)];
            evict_old_locked(sp);
            for (int r = 0; r < 3; ++r) {
                std::memcpy(sp.base + cl.plane_off[r],
                            planes[r] + static_cast<std::size_t>(e) * ls.stride[r],
                            ls.stride[r]);
            }
            sp.key = static_cast<int64_t>(key);
            sp.pin = 0;
            sp.prefetch = false;
            sp.tick = ++clock_;
            sp.bad.store(false, std::memory_order_relaxed);
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kReady, std::memory_order_release);
            where_[key] = s;
            ++admitted;
        }
        return admitted;
    }
    const LayerSpec* layer_spec(int block) const noexcept {
        if (block < 0 || block >= max_block_) return nullptr;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        return li >= 0 ? &layers_[static_cast<std::size_t>(li)] : nullptr;
    }
    /// Export current RAM store heat scores (Plan 3 S10).
    void export_heat(std::vector<uint16_t>& out) {
        std::lock_guard<std::mutex> lk(mu_);
        heat_.export_scores(out);
    }
    void import_heat(const std::vector<uint16_t>& in) {
        std::lock_guard<std::mutex> lk(mu_);
        heat_.import_scores(in);
    }
    std::size_t allocated_bytes() const noexcept {
        std::size_t sum = 0;
        for (int c = 0; c < n_classes_; ++c) sum += classes_[c].n_alloc * classes_[c].slot_bytes;
        return sum;
    }
    void set_frozen(bool frozen) noexcept { frozen_.store(frozen, std::memory_order_release); }
    bool is_frozen() const noexcept { return frozen_.load(std::memory_order_acquire); }

    /// S3 Split API: inspect a layer's requested experts, pin all RAM hits (ready immediately!),
    /// and kick asynchronous Direct-IO reads for all SSD-only misses in one batch.
    struct LayerHandle {
        int block = -1;
        int size_class = -1;
        int count = 0;
        int experts[128] = {};
        int slots[128] = {};
        uint8_t ready_now[128] = {};
        uint8_t ok[128] = {};
    };

    void begin_layer(int block, const int* experts, int n, LayerHandle& h) {
        h = LayerHandle{};
        h.block = block;
        if (!active_ || n <= 0 || block < 0 || block >= max_block_) return;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        h.size_class = ls.size_class;
        h.count = std::min(n, 128);
        auto& cl = classes_[ls.size_class];

        std::vector<DirectIoQueue::Job> batch;
        batch.reserve(static_cast<std::size_t>(h.count) * 3);

        std::lock_guard<std::mutex> lk(mu_);
        // M5: Do NOT call heat_.advance_tokens(1) per layer (41x/token); callers advance once per token/pass!
        for (int i = 0; i < h.count; ++i) {
            const int e = experts[i];
            h.experts[i] = e;
            h.slots[i] = -1;
            if (e < 0 || e >= ls.n_expert) continue;
            const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                    static_cast<std::size_t>(e);
            heat_.observe(key);
            int s = where_[key];
            if (s >= 0) {
                Slot& sp = cl.slots[static_cast<std::size_t>(s)];
                try_mark_ready(sp);
                if (sp.prefetch) {
                    sp.prefetch = false;
                    st_.prefetch_used.fetch_add(1, std::memory_order_relaxed);
                    if (sp.state.load(std::memory_order_acquire) == kLoading) {
                        if (io_->promote_demand(static_cast<uint64_t>(key)) > 0)
                            st_.prefetch_promoted.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (sp.state.load(std::memory_order_acquire) == kReady) {
                    st_.ram_hits.fetch_add(1, std::memory_order_relaxed);
                }
                // A prefetch pin already holds one reference: hand that pin to this layer handle
                // instead of stacking a second one.  Otherwise a normal hit is pinned here.
                if (sp.prefetch_pin) sp.prefetch_pin = false;
                else sp.pin++;
                sp.tick = ++clock_;
                h.slots[i] = s;
                if (sp.state.load(std::memory_order_acquire) == kReady) {
                    h.ready_now[i] = 1;
                    h.ok[i] = 1;
                }
                continue;
            }
            st_.ssd_misses.fetch_add(1, std::memory_order_relaxed);
            s = start_fill_locked(ls, key, e, true, batch);
            h.slots[i] = s;
        }
        if (!batch.empty()) io_->push(batch.data(), static_cast<int>(batch.size()), false);
    }

    /// True if item `i` of `h` has finished its SSD reads (non-blocking check for S3 overlap).
    bool is_loaded(const LayerHandle& h, int i) const noexcept {
        if (i < 0 || i >= h.count || h.slots[i] < 0) return false;
        const Slot& sp = classes_[h.size_class].slots[static_cast<std::size_t>(h.slots[i])];
        return sp.left.load(std::memory_order_acquire) <= 0;
    }

    /// Wait for item `i` of `h` to finish loading from SSD, returning true on valid data.
    /// Adds ONLY the SSD wait duration to `wait_us_out` (for S3 CpuSplitModel exclusion).
    bool wait_item(LayerHandle& h, int i, uint64_t* wait_us_out = nullptr) {
        if (i < 0 || i >= h.count || h.slots[i] < 0) return false;
        if (h.ok[i]) return true;
        auto& cl = classes_[h.size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(h.slots[i])];
        const auto t0 = std::chrono::steady_clock::now();
        while (sp.left.load(std::memory_order_acquire) > 0) io_->wait_any(1000);
        const auto ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        st_.ssd_wait_ns.fetch_add(ns, std::memory_order_relaxed);
        if (wait_us_out) *wait_us_out += ns / 1000ull;

        std::lock_guard<std::mutex> lk(mu_);
        finish_slot_locked(cl, sp);
        if (sp.state.load(std::memory_order_acquire) == kReady) {
            h.ok[i] = 1;
            return true;
        }
        if (sp.pin > 0) sp.pin--;
        h.slots[i] = -1;
        return false;
    }

    /// Wait until at least one remaining pending item in `h` lands, returning indices that newly became ready.
    int wait_next_ready(LayerHandle& h, int* newly_ready, int max_out, uint64_t* wait_us_out = nullptr) {
        if (!active_ || h.size_class < 0) return 0;
        auto& cl = classes_[h.size_class];
        const auto t0 = std::chrono::steady_clock::now();
        int found = 0;
        for (;;) {
            int pending = 0;
            for (int i = 0; i < h.count; ++i) {
                if (h.ok[i] || h.slots[i] < 0) continue;
                ++pending;
                if (cl.slots[static_cast<std::size_t>(h.slots[i])].left.load(std::memory_order_acquire) <= 0) {
                    if (found < max_out) newly_ready[found++] = i;
                }
            }
            if (found > 0 || pending == 0) break;
            io_->wait_any(1000);
        }
        const auto ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        st_.ssd_wait_ns.fetch_add(ns, std::memory_order_relaxed);
        if (wait_us_out) *wait_us_out += ns / 1000ull;

        int good = 0;
        if (found > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            for (int k = 0; k < found; ++k) {
                const int i = newly_ready[k];
                Slot& sp = cl.slots[static_cast<std::size_t>(h.slots[i])];
                finish_slot_locked(cl, sp);
                if (sp.state.load(std::memory_order_acquire) == kReady) {
                    h.ok[i] = 1;
                    newly_ready[good++] = i;
                } else {
                    if (sp.pin > 0) sp.pin--;
                    h.slots[i] = -1;
                }
            }
        }
        return good;
    }

    /// M5: Tick dual-timescale heat clock once per token/pass (not once per layer).
    void advance_token(uint64_t n = 1) {
        if (!active_ || n == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        heat_.advance_tokens(n);
    }

    /// P2: Thread-safe check+copy of a single RAM-resident expert into caller plane buffers.
    /// Returns true if the expert was ready in RAM (skipping an SSD read!), false otherwise.
    bool copy_ready_expert(int block, int expert, void* dst_planes[3], const std::size_t dst_off[3]) {
        if (!active_ || block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return false;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return false;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        std::lock_guard<std::mutex> lk(mu_);
        const int s = find_ready(block, expert);
        if (s < 0) return false;
        auto& cl = classes_[ls.size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        sp.tick = ++clock_;
        for (int r = 0; r < 3; ++r) {
            if (!dst_planes[r]) return false;
            std::memcpy(static_cast<uint8_t*>(dst_planes[r]) + dst_off[r],
                        sp.base + cl.plane_off[r], ls.stride[r]);
        }
        st_.ram_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    /// P2: Count how many experts of `block` are currently ready in the RAM store.
    int count_ready_in_block(int block) {
        if (!active_ || block < 0 || block >= max_block_) return 0;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return 0;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        std::lock_guard<std::mutex> lk(mu_);
        int hits = 0;
        for (int e = 0; e < ls.n_expert; ++e) {
            if (find_ready(block, e) >= 0) ++hits;
        }
        return hits;
    }

    /// Fill `mask[e] = 1` for every expert of `block` currently ready in RAM; returns the count.
    /// One short lock (vs one lock per expert in copy_ready_expert) for the S4 hit-skip fast path.
    int ready_mask(int block, uint8_t* mask) {
        if (!active_ || block < 0 || block >= max_block_ || mask == nullptr) return 0;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return 0;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        std::lock_guard<std::mutex> lk(mu_);
        int hits = 0;
        for (int e = 0; e < ls.n_expert; ++e) {
            const int s = find_ready(block, e);
            mask[static_cast<std::size_t>(e)] = (s >= 0) ? 1u : 0u;
            if (s >= 0) ++hits;
        }
        return hits;
    }

    void release_layer(LayerHandle& h) {
        if (!active_ || h.size_class < 0) return;
        {
            auto& cl = classes_[h.size_class];
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < h.count; ++i) {
                if (h.slots[i] >= 0) {
                    Slot& sp = cl.slots[static_cast<std::size_t>(h.slots[i])];
                    if (sp.pin > 0) sp.pin--;
                    h.slots[i] = -1;
                }
            }
        }
        // M4: Periodically check host RAM pressure (once per second) and shrink tail chunks if needed.
        const auto now = std::chrono::steady_clock::now();
        if (now - last_shrink_check_ >= std::chrono::seconds(1)) {
            last_shrink_check_ = now;
            (void) maybe_shrink_under_pressure();
        }
    }

    /// Return pointer to plane r (0=gate, 1=up, 2=down) for a pinned ready item in `h`.
    const uint8_t* plane_ptr(const LayerHandle& h, int i, int role) const noexcept {
        if (i < 0 || i >= h.count || h.slots[i] < 0 || role < 0 || role > 2) return nullptr;
        const auto& cl = classes_[h.size_class];
        return cl.slots[static_cast<std::size_t>(h.slots[i])].base + cl.plane_off[role];
    }

    /// Look up an already-resident expert in RAM (non-blocking, returns slot index or -1).
    int find_ready(int block, int expert) const noexcept {
        if (!active_ || block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return -1;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return -1;
        const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                static_cast<std::size_t>(expert);
        const int s = where_[key];
        if (s < 0) return -1;
        auto& cl = classes_[layers_[static_cast<std::size_t>(li)].size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        try_mark_ready(sp);
        return (sp.state.load(std::memory_order_acquire) == kReady && sp.key == static_cast<int64_t>(key)) ? s : -1;
    }

    /// Plan 3 S2 Rule 3: VRAM -> RAM eviction put-back. Reserves a RAM slot so the caller can
    /// D2H the evicted GPU expert directly into RAM instead of discarding it back to SSD.
    bool put_begin(int block, int expert, uint8_t* dst_planes[3]) {
        if (!active_ || frozen_.load(std::memory_order_acquire)) return false;
        if (block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return false;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return false;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                static_cast<std::size_t>(expert);
        std::lock_guard<std::mutex> lk(mu_);
        if (where_[key] >= 0) return false; // already in RAM
        auto& cl = classes_[ls.size_class];
        const int s = take_slot_locked(ls.size_class);
        if (s < 0) return false;
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        evict_old_locked(sp);
        sp.key = static_cast<int64_t>(key);
        sp.pin = 1;
        sp.prefetch = false;
        sp.tick = ++clock_;
        sp.bad.store(false, std::memory_order_relaxed);
        sp.cancel.store(false, std::memory_order_relaxed);
        sp.left.store(1, std::memory_order_release);
        sp.state.store(kLoading, std::memory_order_release);
        where_[key] = s;
        for (int r = 0; r < 3; ++r) dst_planes[r] = sp.base + cl.plane_off[r];
        st_.put_backs.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void put_done(int block, int expert, bool ok) {
        if (!active_ || block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                static_cast<std::size_t>(expert);
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[key];
        if (s < 0) return;
        auto& cl = classes_[ls.size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        if (sp.pin > 0) sp.pin--;
        if (ok) {
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kReady, std::memory_order_release);
        } else {
            where_[key] = -1;
            sp.key = -1;
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kFree, std::memory_order_release);
            cl.free_hint = std::min<std::size_t>(cl.free_hint, static_cast<std::size_t>(s));
        }
    }

    /// Drop an expert from RAM when it moves permanently onto VRAM (enforces exclusive single-copy invariant).
    void drop_expert(int block, int expert) {
        if (!active_ || block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                static_cast<std::size_t>(expert);
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[key];
        if (s < 0) return;
        auto& cl = classes_[ls.size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        if (sp.pin > 0 || sp.state.load(std::memory_order_acquire) == kLoading) return;
        where_[key] = -1;
        sp.key = -1;
        sp.prefetch = false;
        sp.state.store(kFree, std::memory_order_release);
        cl.free_hint = std::min<std::size_t>(cl.free_hint, static_cast<std::size_t>(s));
    }

    /// Low-priority speculative SSD prefetch (never blocks demand reads; cancellable).
    void prefetch_expert(int block, int expert) {
        if (!active_ || frozen_.load(std::memory_order_acquire)) return;
        if (block < 0 || block >= max_block_ || expert < 0 || expert >= max_expert_) return;
        const int li = layer_by_block_[static_cast<std::size_t>(block)];
        if (li < 0) return;
        const LayerSpec& ls = layers_[static_cast<std::size_t>(li)];
        const std::size_t key = static_cast<std::size_t>(block) * static_cast<std::size_t>(max_expert_) +
                                static_cast<std::size_t>(expert);
        std::vector<DirectIoQueue::Job> batch;
        batch.reserve(3);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_[key] >= 0) return;
            const int s = start_fill_locked(ls, key, expert, false, batch);
            if (s >= 0) {
                // Pin the prefetched slot so it cannot be evicted before the demand that asked for it
                // consumes it (begin_layer hands this pin over; stale pins expire in take_slot_locked).
                Slot& sp = classes_[ls.size_class].slots[static_cast<std::size_t>(s)];
                sp.pin = 1;
                sp.prefetch_pin = true;
                st_.prefetched.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!batch.empty()) io_->push(batch.data(), static_cast<int>(batch.size()), true);
    }

    /// Plan 3 Sec 9: if host free RAM falls below `shrink_floor` (4 GiB), decommit tail chunks.
    std::size_t maybe_shrink_under_pressure() {
        if (!active_) return 0;
        const uint64_t avail = ssd_available_ram_bytes();
        if (avail == ~uint64_t{0} || avail >= cfg_.shrink_floor) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        std::size_t freed_chunks = 0;
        for (int c = 0; c < n_classes_; ++c) {
            auto& cl = classes_[c];
            while (cl.chunk_starts.size() > 1) {
                const std::size_t first = cl.chunk_starts.back();
                if (first >= cl.n_alloc || cl.n_alloc > cl.n_max) break;
                bool busy = false;
                for (std::size_t i = first; i < cl.n_alloc; ++i) {
                    Slot& sp = cl.slots[i];
                    if (sp.pin > 0 || sp.state.load(std::memory_order_acquire) == kLoading) { busy = true; break; }
                }
                if (busy) break;
                for (std::size_t i = first; i < cl.n_alloc; ++i) {
                    Slot& sp = cl.slots[i];
                    if (sp.key >= 0 && static_cast<std::size_t>(sp.key) < where_.size())
                        where_[static_cast<std::size_t>(sp.key)] = -1;
                    sp.key = -1;
                    sp.state.store(kFree, std::memory_order_release);
                    sp.base = nullptr;
                }
                const std::size_t cbytes = (cl.n_alloc - first) * cl.slot_bytes;
                ssd_decommit_va(cl.arena + first * cl.slot_bytes, cbytes);
                cl.n_alloc = first;
                cl.chunk_starts.pop_back();
                cl.chunks = cl.chunk_starts.size();
                cl.free_hint = std::min(cl.free_hint, first);
                if (cl.n_alloc == 0 || cl.evict_hand >= cl.n_alloc) cl.evict_hand = 0;
                ++freed_chunks;
                st_.shrunk_chunks.fetch_add(1, std::memory_order_relaxed);
                if (ssd_available_ram_bytes() >= cfg_.shrink_floor) break;
            }
        }
        return freed_chunks;
    }

private:
    static constexpr int kFree = 0, kLoading = 1, kReady = 2;

    struct Slot {
        uint8_t* base = nullptr;
        int64_t key = -1;
        int pin = 0;
        bool prefetch = false;
        bool prefetch_pin = false;
        uint64_t tick = 0;
        std::atomic<int> state{kFree};
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
        std::atomic<bool> cancel{false};
    };

    struct SizeClass {
        std::size_t plane_off[3] = {};
        std::size_t plane_stride[3] = {};
        std::size_t slot_bytes = 0;
        std::size_t n_max = 0, n_alloc = 0, chunks = 0, free_hint = 0, evict_hand = 0;
        std::size_t arena_bytes = 0;
        uint8_t* arena = nullptr;
        std::unique_ptr<Slot[]> slots;
        std::vector<std::size_t> chunk_starts;
    };

    static void try_mark_ready(Slot& sp) noexcept {
        int want = kLoading;
        if (sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire))
            sp.state.compare_exchange_strong(want, kReady, std::memory_order_acq_rel);
    }

    void finish_slot_locked(SizeClass& cl, Slot& sp) {
        (void) cl;
        if (sp.state.load(std::memory_order_acquire) != kLoading) return;
        if (sp.bad.load(std::memory_order_acquire)) {
            if (sp.key >= 0) where_[static_cast<std::size_t>(sp.key)] = -1;
            sp.key = -1;
            sp.prefetch = false;
            sp.state.store(kFree, std::memory_order_release);
            st_.read_fails.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        sp.state.store(kReady, std::memory_order_release);
    }

    void evict_old_locked(Slot& sp) {
        if (sp.key >= 0) {
            where_[static_cast<std::size_t>(sp.key)] = -1;
            st_.evictions.fetch_add(1, std::memory_order_relaxed);
            sp.key = -1;
        }
    }

    bool grow_class_locked(int c, bool force_min = false) {
        auto& cl = classes_[c];
        if (cl.n_alloc >= cl.n_max) return false;
        const std::size_t chunk_sz = force_min ? std::min<std::size_t>(32, kChunkSlots) : kChunkSlots;
        const std::size_t add = std::min<std::size_t>(chunk_sz, cl.n_max - cl.n_alloc);
        const std::size_t bytes = add * cl.slot_bytes;
        const uint64_t avail = ssd_available_ram_bytes();
        if (!force_min && avail != ~uint64_t{0} && avail < bytes + cfg_.floor_bytes) return false;
        uint8_t* p = cl.arena + cl.n_alloc * cl.slot_bytes;
        if (!ssd_commit_va(p, bytes)) return false;
        const std::size_t start = cl.n_alloc;
        for (std::size_t i = 0; i < add; ++i) cl.slots[start + i].base = p + i * cl.slot_bytes;
        cl.chunk_starts.push_back(start);
        cl.n_alloc += add;
        cl.chunks = cl.chunk_starts.size();
        return true;
    }

    // O(1) 32-sample eviction (Plan 3 S2 fix: avoids O(11,000) full-arena scan).
    int take_slot_locked(int c) {
        auto& cl = classes_[c];
        for (std::size_t i = cl.free_hint; i < cl.n_alloc; ++i) {
            if (cl.slots[i].state.load(std::memory_order_acquire) == kFree) {
                cl.free_hint = i + 1;
                return static_cast<int>(i);
            }
        }
        if (grow_class_locked(c)) return take_slot_locked(c);

        int best = -1;
        uint64_t best_score = ~uint64_t{0};
        const std::size_t samples = std::min<std::size_t>(cl.n_alloc, kEvictSamples);
        for (std::size_t k = 0; k < samples; ++k) {
            const std::size_t i = cl.evict_hand;
            cl.evict_hand = (cl.evict_hand + 1) % cl.n_alloc;
            Slot& sp = cl.slots[i];
            if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {
                try_mark_ready(sp);
                if (sp.state.load(std::memory_order_acquire) == kLoading) finish_slot_locked(cl, sp);
            }
            const int st = sp.state.load(std::memory_order_acquire);
            if (st == kFree) {
                cl.free_hint = std::min(cl.free_hint, i);
                return static_cast<int>(i);
            }
            if (sp.prefetch_pin && clock_ - sp.tick > 200000) {
                // A prefetch whose demand never arrived: drop its reservation so the slot is reusable.
                sp.prefetch_pin = false;
                sp.prefetch = false;
                if (sp.pin > 0) sp.pin--;
            }
            if (sp.pin > 0 || st != kReady) continue;
            const uint64_t h = sp.key >= 0 ? static_cast<uint64_t>(heat_.score(static_cast<std::size_t>(sp.key))) : 0;
            // Combine dual-timescale heat with LRU tie-breaker (lower score evicted first).
            const uint64_t sc = (h << 32) | (sp.tick & 0xffffffffull);
            if (best < 0 || sc < best_score) {
                best = static_cast<int>(i);
                best_score = sc;
            }
        }
        // Fallback linear scan only if all 32 sampled slots were pinned/loading.
        if (best < 0) {
            for (std::size_t i = 0; i < cl.n_alloc; ++i) {
                Slot& sp = cl.slots[i];
                if (sp.pin == 0 && sp.state.load(std::memory_order_acquire) == kReady) {
                    best = static_cast<int>(i);
                    break;
                }
            }
        }
        return best;
    }

    int start_fill_locked(const LayerSpec& ls, std::size_t key, int expert, bool demand,
                          std::vector<DirectIoQueue::Job>& batch) {
        const int s = take_slot_locked(ls.size_class);
        if (s < 0) return -1;
        auto& cl = classes_[ls.size_class];
        Slot& sp = cl.slots[static_cast<std::size_t>(s)];
        evict_old_locked(sp);
        sp.key = static_cast<int64_t>(key);
        sp.pin = demand ? 1 : 0;
        sp.prefetch = !demand;
        sp.tick = ++clock_;
        sp.bad.store(false, std::memory_order_relaxed);
        sp.cancel.store(false, std::memory_order_relaxed);
        sp.left.store(3, std::memory_order_release);
        sp.state.store(kLoading, std::memory_order_release);
        where_[key] = s;

        uint64_t bytes_sum = 0;
        const uint64_t stripe_base = stripe_rr_.fetch_add(1, std::memory_order_relaxed);
        for (int r = 0; r < 3; ++r) {
            const uint64_t off = ls.file_off[r] + static_cast<uint64_t>(expert) * ls.stride[r];
            const uint64_t lead = off % kSsdDirectAlign;
            uint8_t* keep = sp.base + cl.plane_off[r];
            uint8_t* dst = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(keep) - static_cast<uintptr_t>(lead)) &
                ~uintptr_t(kSsdDirectAlign - 1));
            DirectIoQueue::Job j{};
            j.file = pick_file_striped(ls.file_idx[r], stripe_base + static_cast<uint64_t>(r));
            j.off = off;
            j.len = ls.stride[r];
            j.dst = dst;
            j.keep = keep;
            j.exact = false;
            j.left = &sp.left;
            j.bad = &sp.bad;
            j.cancel = demand ? nullptr : &sp.cancel;
            j.tag = static_cast<uint64_t>(key);
            batch.push_back(j);
            bytes_sum += ls.stride[r];
        }
        st_.ssd_bytes_read.fetch_add(bytes_sum, std::memory_order_relaxed);
        return s;
    }

    Config cfg_{};
    std::vector<DirectIoFile> files_;
    std::vector<DirectIoFile> mirror_files_;
    bool has_mirror_ = false;
    std::atomic<uint64_t> stripe_rr_{0};
    std::vector<LayerSpec> layers_;
    std::vector<int> layer_by_block_;
    int n_classes_ = 0;
    int max_block_ = 0, max_expert_ = 0;
    std::array<SizeClass, kMaxClasses> classes_;
    std::vector<int> where_;
    ExpertHeat heat_;
    uint64_t clock_ = 0;
    std::mutex mu_;
    std::unique_ptr<DirectIoQueue> io_;
    std::atomic<bool> frozen_{false};
    bool active_ = false;
    std::chrono::steady_clock::time_point last_shrink_check_{};
    Stats st_;
};

// ---------------------------------------------------------------------------
// SsdPrefillReadAhead (Plan 3 S4):
// Layer-order SSD prompt read-ahead with drive-speed superchunk sizing.
// ---------------------------------------------------------------------------
class SsdPrefillReadAhead {
public:
    /// Plan 3 S4 formula: smallest superchunk (tokens) = gpu_prompt_tps * missing_gb / drive_gbps.
    /// Rounded up to multiple of 1024 and clamped cleanly to [2048, max_cap] (overflow-safe).
    static int recommended_superchunk(double gpu_prompt_tps, double missing_gb, double drive_gbps,
                                      int max_cap = 32768) noexcept {
        const int hi = std::max(2048, max_cap);
        if (missing_gb <= 0.0 || drive_gbps <= 0.1 || gpu_prompt_tps <= 1.0) return std::min(8192, hi);
        const double raw = (gpu_prompt_tps * missing_gb) / drive_gbps;
        if (!(raw > 0.0) || raw >= static_cast<double>(hi)) return hi;
        const double clamped = std::clamp(raw, 2048.0, static_cast<double>(hi));
        const int rounded = (static_cast<int>(clamped) + 1023) & ~1023;
        return std::clamp(rounded, 2048, hi);
    }

    struct Buffer {
        void* data = nullptr;
        std::size_t capacity = 0;
        std::size_t plane_off[3] = {0, 0, 0};
        std::size_t plane_bytes[3] = {0, 0, 0};
        int block = -1;
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
    };

    ~SsdPrefillReadAhead() { release(); }

    bool init(std::size_t max_layer_bytes) {
        release();
        // start_layer places kSsdPlaneSlack before/between/after all 3 aligned planes + trailing guard (5*slack + 3*4K align).
        const std::size_t alloc_sz = static_cast<std::size_t>(
            ssd_align_up(max_layer_bytes + 6 * kSsdPlaneSlack + 16384u));
        for (int s = 0; s < 2; ++s) {
            bufs_[s].data = ssd_alloc_aligned(alloc_sz);
            if (!bufs_[s].data) { release(); return false; }
            bufs_[s].capacity = alloc_sz;
            bufs_[s].block = -1;
            bufs_[s].left.store(0, std::memory_order_relaxed);
            bufs_[s].bad.store(false, std::memory_order_relaxed);
        }
        return true;
    }

    void release() {
        for (int s = 0; s < 2; ++s) {
            if (bufs_[s].data) { ssd_free_aligned(bufs_[s].data, bufs_[s].capacity); bufs_[s].data = nullptr; }
            bufs_[s].capacity = 0;
            bufs_[s].block = -1;
        }
    }

    /// Start reading all 3 planes of `block` in file order into double-buffer `slot` (0 or 1).
    /// P2: When `store` is provided and >= 12.5% of the layer's experts are already ready in RAM,
    /// copies those resident experts directly from RAM and submits coalesced SSD reads ONLY for misses!
    /// Supports Plan 3 S9 optional `mirror_files` to stripe 4 MiB chunks across two NVMe drives.
    bool start_layer(DirectIoQueue& q, int slot, int block, const DirectIoFile* files[3],
                     const uint64_t file_offs[3], const std::size_t plane_bytes[3],
                     const DirectIoFile* mirror_files[3] = nullptr,
                     SsdExpertStore* store = nullptr,
                     std::size_t* skipped_ram_experts_out = nullptr) {
        if (skipped_ram_experts_out) *skipped_ram_experts_out = 0;
        if (slot < 0 || slot > 1 || !bufs_[slot].data) return false;
        auto& b = bufs_[slot];
        while (b.left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        std::size_t total = kSsdPlaneSlack;
        for (int r = 0; r < 3; ++r) {
            b.plane_off[r] = total;
            b.plane_bytes[r] = plane_bytes[r];
            total += static_cast<std::size_t>(ssd_align_up(plane_bytes[r])) + kSsdPlaneSlack;
        }
        if (total + kSsdPlaneSlack > b.capacity) return false;
        b.block = block;
        b.bad.store(false, std::memory_order_relaxed);

        constexpr std::size_t kChunk = 4u << 20;
        std::vector<DirectIoQueue::Job> jobs;
        uint64_t chunk_id = 0;
        const SsdExpertStore::LayerSpec* ls = (store && store->active()) ? store->layer_spec(block) : nullptr;
        std::vector<uint8_t> is_hit;
        std::size_t hit_count = 0;
        if (ls) {
            is_hit.assign(static_cast<std::size_t>(ls->n_expert), 0);
            hit_count = static_cast<std::size_t>(store->ready_mask(block, is_hit.data()));
        }
        if (ls && hit_count > 0 && ssd_prefill_skip_hits_enabled()) {
            // P2: Submit the SSD reads for the misses first (asynchronous), then copy the RAM-resident
            // experts into the staging buffer while the NVMe reads are in flight.  Every hit saves a
            // full expert re-read; the copy overlaps the read wait instead of preceding it.
            void* base_ptrs[3] = {
                static_cast<uint8_t*>(b.data) + b.plane_off[0],
                static_cast<uint8_t*>(b.data) + b.plane_off[1],
                static_cast<uint8_t*>(b.data) + b.plane_off[2]
            };
            for (int r = 0; r < 3; ++r) {
                const DirectIoFile* mf = mirror_files ? mirror_files[r] : nullptr;
                const std::size_t per = ls->stride[r];
                int e = 0;
                while (e < ls->n_expert) {
                    if (is_hit[static_cast<std::size_t>(e)]) { ++e; continue; }
                    int e1 = e + 1;
                    while (e1 < ls->n_expert && !is_hit[static_cast<std::size_t>(e1)]) ++e1;
                    const std::size_t run_off = static_cast<std::size_t>(e) * per;
                    const std::size_t run_len = static_cast<std::size_t>(e1 - e) * per;
                    for (std::size_t pos = 0; pos < run_len; pos += kChunk) {
                        const std::size_t len = std::min(kChunk, run_len - pos);
                        DirectIoQueue::Job j{};
                        j.file = (mf && mf->is_open() && (chunk_id & 1ull)) ? mf : files[r];
                        j.off = file_offs[r] + run_off + pos;
                        j.len = len;
                        j.dst = static_cast<uint8_t*>(b.data) + b.plane_off[r] + run_off + pos;
                        j.exact = true;
                        j.left = &b.left;
                        j.bad = &b.bad;
                        jobs.push_back(j);
                        ++chunk_id;
                    }
                    e = e1;
                }
            }
            b.left.store(static_cast<int>(jobs.size() + hit_count), std::memory_order_release);
            if (!jobs.empty()) q.push(jobs.data(), static_cast<int>(jobs.size()), false);
            std::size_t copied = 0;
            for (int e = 0; e < ls->n_expert; ++e) {
                if (!is_hit[static_cast<std::size_t>(e)]) continue;
                const std::size_t offs[3] = {
                    static_cast<std::size_t>(e) * ls->stride[0],
                    static_cast<std::size_t>(e) * ls->stride[1],
                    static_cast<std::size_t>(e) * ls->stride[2]
                };
                if (store->copy_ready_expert(block, e, base_ptrs, offs)) {
                    ++copied;
                    b.left.fetch_sub(1, std::memory_order_acq_rel);
                    continue;
                }
                // The slot was recycled between the mask scan and the copy: queue its planes as reads.
                // `left` already carries 1 for this expert and three jobs release 3, so add 2 first.
                b.left.fetch_add(2, std::memory_order_acq_rel);
                DirectIoQueue::Job extra[3];
                for (int r = 0; r < 3; ++r) {
                    const std::size_t per = ls->stride[r];
                    const DirectIoFile* mf = mirror_files ? mirror_files[r] : nullptr;
                    DirectIoQueue::Job j{};
                    j.file = (mf && mf->is_open() && (chunk_id & 1ull)) ? mf : files[r];
                    j.off = file_offs[r] + static_cast<uint64_t>(e) * per;
                    j.len = per;
                    j.dst = static_cast<uint8_t*>(b.data) + b.plane_off[r] + static_cast<std::size_t>(e) * per;
                    j.exact = true;
                    j.left = &b.left;
                    j.bad = &b.bad;
                    extra[r] = j;
                    ++chunk_id;
                }
                q.push(extra, 3, false);
            }
            if (skipped_ram_experts_out) *skipped_ram_experts_out = copied;
            return true;
        }
        // No RAM hits: split the layer's tensor planes into 4 MiB chunks to keep QD high on NVMe.
        for (int r = 0; r < 3; ++r) {
            const DirectIoFile* mf = mirror_files ? mirror_files[r] : nullptr;
            for (std::size_t pos = 0; pos < plane_bytes[r]; pos += kChunk) {
                const std::size_t len = std::min(kChunk, plane_bytes[r] - pos);
                DirectIoQueue::Job j{};
                j.file = (mf && mf->is_open() && (chunk_id & 1ull)) ? mf : files[r];
                j.off = file_offs[r] + pos;
                j.len = len;
                j.dst = static_cast<uint8_t*>(b.data) + b.plane_off[r] + pos;
                j.exact = true;
                j.left = &b.left;
                j.bad = &b.bad;
                jobs.push_back(j);
                ++chunk_id;
            }
        }
        b.left.store(static_cast<int>(jobs.size()), std::memory_order_release);
        if (!jobs.empty()) q.push(jobs.data(), static_cast<int>(jobs.size()), false);
        return true;
    }

    /// Plan 3 S4 Version 2: ring-based group Direct-IO read-ahead for 16 GB cards where a 2.2 GB
    /// whole-layer buffer does not fit. P2: Copies experts already resident in RAM (`find_ready`)
    /// directly without re-reading from SSD, and batches Direct-IO ONLY for SSD misses!
    static bool read_group(DirectIoQueue& q, SsdExpertStore& store, int block,
                           const int32_t* want, int n,
                           void* dst_planes[3], const std::size_t dst_stride[3],
                           std::size_t* skipped_ram_out = nullptr) {
        if (skipped_ram_out) *skipped_ram_out = 0;
        if (n <= 0 || !want) return true;
        const auto* ls = store.layer_spec(block);
        if (!ls) return false;
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
        std::vector<DirectIoQueue::Job> jobs;
        jobs.reserve(static_cast<std::size_t>(n) * 3);
        uint64_t seq = 0;
        std::size_t ram_skipped = 0;
        for (int i = 0; i < n; ++i) {
            const int e = want[i];
            if (e < 0 || e >= ls->n_expert) return false;
            const std::size_t offs[3] = {
                static_cast<std::size_t>(i) * dst_stride[0],
                static_cast<std::size_t>(i) * dst_stride[1],
                static_cast<std::size_t>(i) * dst_stride[2]
            };
            if (store.copy_ready_expert(block, e, dst_planes, offs)) {
                ++ram_skipped;
                continue;
            }
            for (int r = 0; r < 3; ++r) {
                const std::size_t per = ls->stride[r];
                if (!dst_planes[r] || per > dst_stride[r]) return false;
                auto* base_dst = static_cast<uint8_t*>(dst_planes[r]);
                DirectIoQueue::Job j{};
                j.file = store.pick_file_striped(ls->file_idx[r], seq++);
                j.off = ls->file_off[r] + static_cast<uint64_t>(e) * per;
                j.len = per;
                j.dst = base_dst + offs[r];
                j.exact = true;
                j.left = &left;
                j.bad = &bad;
                jobs.push_back(j);
            }
        }
        if (skipped_ram_out) *skipped_ram_out = ram_skipped;
        if (jobs.empty()) return true;
        left.store(static_cast<int>(jobs.size()), std::memory_order_release);
        q.push(jobs.data(), static_cast<int>(jobs.size()), false);
        while (left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        return !bad.load(std::memory_order_acquire);
    }

    bool wait_layer(DirectIoQueue& q, int slot, const uint8_t* out_planes[3]) {
        if (slot < 0 || slot > 1 || !bufs_[slot].data) return false;
        auto& b = bufs_[slot];
        while (b.left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        if (b.bad.load(std::memory_order_acquire)) return false;
        for (int r = 0; r < 3; ++r) out_planes[r] = static_cast<const uint8_t*>(b.data) + b.plane_off[r];
        return true;
    }

    int block_in_slot(int slot) const noexcept { return (slot == 0 || slot == 1) ? bufs_[slot].block : -1; }

private:
    Buffer bufs_[2];
};

} // namespace strata::hy4_flash
