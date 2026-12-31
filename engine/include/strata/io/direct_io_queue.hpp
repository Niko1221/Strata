#pragma once
// Cleanroom cross-backend Direct-IO async file & prefill read-ahead queue (ARCH-9).
// Extracted from Hy4.1's unbuffered I/O engine into backend-neutral `strata::io` so
// CUDA, AMD HIP, Intel SYCL, and Apple Metal share one OS I/O implementation with zero
// duplicated Windows IOCP / Linux io_uring / cgroup memory code.
//
// Backends:
//   - Windows: CreateFileA(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) + IOCP (QD=32)
//   - Linux:   O_DIRECT + raw Linux io_uring syscall ring (QD=32, zero liburing dep),
//              automatically falling back to a 16-thread O_DIRECT pread pool (e.g. under
//              container seccomp) and buffered pread on filesystems rejecting O_DIRECT
//              (tmpfs / WSL / 9p).
//   - macOS / other POSIX: pread pool with F_NOCACHE hint where supported.
//
// Features:
//   - Dual-priority demand > prefetch queues with atomic prefetch cancellation and
//     in-flight demand promotion (`promote_demand(tag)`).
//   - `prefetch_cold_ranges()`: single-call OS page-in hint (PrefetchVirtualMemory / MADV_WILLNEED).
//   - `available_ram_bytes()`: self-contained Windows / Linux (cgroup v1 & v2 aware) RAM query.
//   - `SsdPrefillReadAhead`: drive-speed superchunk sizer + double-buffered 4 MiB striped
//     layer read-ahead (supports optional dual-NVMe mirror striping).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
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
#define STRATA_IO_HAVE_IO_URING_HDR 1
#endif
#endif
#endif

namespace strata::io {

inline constexpr std::size_t kDirectAlign = 4096;
inline constexpr std::size_t kPlaneSlack  = 8192;

inline uint64_t align_down(uint64_t off) noexcept {
    return off & ~(uint64_t(kDirectAlign) - 1ull);
}

inline uint64_t align_up(uint64_t n) noexcept {
    return (n + uint64_t(kDirectAlign) - 1ull) & ~(uint64_t(kDirectAlign) - 1ull);
}

inline uint64_t direct_span(uint64_t off, uint64_t len) noexcept {
    if (len == 0) return 0;
    return align_up(off + len) - align_down(off);
}

inline void* alloc_aligned(std::size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const std::size_t sz = static_cast<std::size_t>(align_up(bytes));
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

inline void free_aligned(void* p, std::size_t bytes) noexcept {
    if (!p) return;
#ifdef _WIN32
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, static_cast<std::size_t>(align_up(bytes)));
#endif
}

inline void* reserve_va(std::size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const std::size_t sz = static_cast<std::size_t>(align_up(bytes));
#ifdef _WIN32
    return VirtualAlloc(nullptr, sz, MEM_RESERVE, PAGE_NOACCESS);
#else
    void* p = ::mmap(nullptr, sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

inline bool commit_va(void* p, std::size_t bytes) noexcept {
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

inline void decommit_va(void* p, std::size_t bytes) noexcept {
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

inline void release_va(void* p, std::size_t bytes) noexcept {
    if (!p) return;
#ifdef _WIN32
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, static_cast<std::size_t>(align_up(bytes)));
#endif
}

namespace detail {

inline bool read_u64_file(const std::string& path, uint64_t& out) noexcept {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char buf[64]{};
    const bool got = std::fgets(buf, sizeof(buf), f) != nullptr;
    std::fclose(f);
    if (!got) return false;
    if (std::strncmp(buf, "max", 3) == 0) return false;
    unsigned long long v = 0;
    if (std::sscanf(buf, "%llu", &v) != 1) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

}  // namespace detail

/// Query available host RAM in bytes, clamped by Linux cgroup v1/v2 limits when present.
inline uint64_t available_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullAvailPhys);
    return ~uint64_t{0};
#elif defined(__linux__)
    uint64_t avail = ~uint64_t{0};
    if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail = kb * 1024ull;
                break;
            }
        }
        std::fclose(mf);
    }
    // Check cgroup v2 root memory.max / memory.current + reclaimable clean file cache.
    uint64_t cg_max = 0, cg_cur = 0;
    if (detail::read_u64_file("/sys/fs/cgroup/memory.max", cg_max) &&
        detail::read_u64_file("/sys/fs/cgroup/memory.current", cg_cur) &&
        cg_max > 0 && cg_max < (uint64_t(1) << 60)) {
        uint64_t file_cache = 0, dirty = 0, wb = 0;
        if (std::FILE* sf = std::fopen("/sys/fs/cgroup/memory.stat", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), sf)) {
                unsigned long long v = 0;
                if (std::sscanf(line, "file %llu", &v) == 1) file_cache = v;
                else if (std::sscanf(line, "file_dirty %llu", &v) == 1) dirty = v;
                else if (std::sscanf(line, "file_writeback %llu", &v) == 1) wb = v;
            }
            std::fclose(sf);
        }
        const uint64_t clean = file_cache > (dirty + wb) ? (file_cache - dirty - wb) : 0;
        const uint64_t keep = std::min<uint64_t>(clean / 2, cg_max / 64);
        const uint64_t eff_cur = cg_cur > (clean - keep) ? (cg_cur - (clean - keep)) : 0;
        const uint64_t cg_avail = cg_max > eff_cur ? (cg_max - eff_cur) : 0;
        avail = std::min(avail, cg_avail);
    } else {
        // Fallback: cgroup v1 memory controller limit.
        uint64_t v1_lim = 0, v1_use = 0;
        if (detail::read_u64_file("/sys/fs/cgroup/memory/memory.limit_in_bytes", v1_lim) &&
            detail::read_u64_file("/sys/fs/cgroup/memory/memory.usage_in_bytes", v1_use) &&
            v1_lim > 0 && v1_lim < (uint64_t(1) << 60)) {
            const uint64_t cg_avail = v1_lim > v1_use ? (v1_lim - v1_use) : 0;
            avail = std::min(avail, cg_avail);
        }
    }
    return avail;
#else
    return ~uint64_t{0};
#endif
}

/// Batch OS page-in hint for memory-mapped files (PrefetchVirtualMemory on Win32, MADV_WILLNEED on POSIX).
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
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ranges[i].first) & ~uintptr_t(kDirectAlign - 1);
        const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ranges[i].first) + ranges[i].second + kDirectAlign - 1) &
                             ~uintptr_t(kDirectAlign - 1);
        dst[count].VirtualAddress = reinterpret_cast<void*>(p0);
        dst[count].NumberOfBytes = static_cast<SIZE_T>(p1 - p0);
        ++count;
    }
    if (count > 0) fn(GetCurrentProcess(), static_cast<ULONG_PTR>(count), dst, 0);
#else
    for (std::size_t i = 0; i < n; ++i) {
        if (!ranges[i].first || ranges[i].second == 0) continue;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ranges[i].first) & ~uintptr_t(kDirectAlign - 1);
        const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ranges[i].first) + ranges[i].second + kDirectAlign - 1) &
                             ~uintptr_t(kDirectAlign - 1);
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
                if (size_ >= kDirectAlign) {
                    void* probe = alloc_aligned(kDirectAlign);
                    if (probe) {
                        OVERLAPPED ov{};
                        ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
                        DWORD got = 0;
                        BOOL ok = ReadFile(h_direct_, probe, static_cast<DWORD>(kDirectAlign), &got, &ov);
                        if (!ok && GetLastError() == ERROR_IO_PENDING) {
                            ok = GetOverlappedResult(h_direct_, &ov, &got, TRUE);
                        }
                        if (ov.hEvent) CloseHandle(ov.hEvent);
                        free_aligned(probe, kDirectAlign);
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
#if defined(O_DIRECT)
            fd_direct_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd_direct_ >= 0) {
                if (size_ >= kDirectAlign) {
                    void* probe = alloc_aligned(kDirectAlign);
                    if (probe) {
                        ssize_t r = -1;
                        do { r = ::pread(fd_direct_, probe, kDirectAlign, 0); } while (r < 0 && errno == EINTR);
                        free_aligned(probe, kDirectAlign);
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
#elif defined(F_NOCACHE)
            fd_direct_ = ::open(path.c_str(), O_RDONLY);
            if (fd_direct_ >= 0) {
                if (::fcntl(fd_direct_, F_NOCACHE, 1) == 0) {
                    direct_ok_ = true;
                } else {
                    ::close(fd_direct_);
                    fd_direct_ = -1;
                }
            }
#endif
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

    /// Synchronous sector-aligned direct read into `dst_aligned` (>= direct_span(off, len) bytes).
    bool pread_direct_aligned(void* dst_aligned, uint64_t off, uint64_t len) const noexcept {
        if (!direct_ok_ || len == 0) return false;
        const uint64_t a0 = align_down(off);
        const uint64_t span = direct_span(off, len);
        const uint64_t max_bytes = a0 < size_ ? (size_ - a0) : 0;
        if (max_bytes < (off - a0) + len) return false;
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) return false;
        uint64_t done = 0;
        bool ok = true;
        while (done < span) {
            const uint64_t rem = span - done;
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(rem, 64ull << 20));
            const uint64_t pos = a0 + done;
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ResetEvent(ov.hEvent);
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
        CloseHandle(ov.hEvent);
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

    /// Synchronous buffered read directly into `dst`.
    bool pread_buffered(void* dst, uint64_t off, uint64_t len, bool drop_cache = false) const noexcept {
        if (!is_open() || len == 0 || off + len > size_) return false;
#ifdef _WIN32
        (void) drop_cache;
        OVERLAPPED ov{};
        ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) return false;
        uint64_t done = 0;
        bool ok = true;
        while (done < len) {
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(len - done, 64ull << 20));
            const uint64_t pos = off + done;
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ResetEvent(ov.hEvent);
            DWORD got = 0;
            BOOL r = ReadFile(h_buf_, static_cast<uint8_t*>(dst) + done, want, &got, &ov);
            if (!r && GetLastError() == ERROR_IO_PENDING) {
                r = GetOverlappedResult(h_buf_, &ov, &got, TRUE);
            }
            if (!r || got == 0) { ok = false; break; }
            done += got;
        }
        CloseHandle(ov.hEvent);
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
#if defined(POSIX_FADV_DONTNEED)
        if (drop_cache) {
            (void) ::posix_fadvise(fd_buf_, static_cast<off_t>(align_down(off)),
                                   static_cast<off_t>(direct_span(off, len)), POSIX_FADV_DONTNEED);
        }
#else
        (void) drop_cache;
#endif
        return true;
#endif
    }

private:
    void move_from(DirectIoFile&& o) noexcept {
        path_ = std::move(o.path_);
        size_ = o.size_;
        direct_ok_ = o.direct_ok_;
#ifdef _WIN32
        h_direct_ = o.h_direct_;
        h_buf_ = o.h_buf_;
        o.h_direct_ = INVALID_HANDLE_VALUE;
        o.h_buf_ = INVALID_HANDLE_VALUE;
#else
        fd_direct_ = o.fd_direct_;
        fd_buf_ = o.fd_buf_;
        o.fd_direct_ = -1;
        o.fd_buf_ = -1;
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
// DirectIoQueue: high-QD async unbuffered SSD reader (Win IOCP QD=32 / Linux io_uring QD=32)
// ---------------------------------------------------------------------------
class DirectIoQueue {
public:
    struct Job {
        const DirectIoFile* file = nullptr;
        uint64_t off = 0;
        uint64_t len = 0;
        uint8_t* dst = nullptr;            ///< aligned landing buffer (!exact) or exact target (exact)
        uint8_t* keep = nullptr;           ///< if non-null and !exact: memmove dst+lead -> keep
        bool exact = false;                ///< if true: bounce through aligned buffer into exact dst
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        std::atomic<bool>* cancel = nullptr;
        uint64_t tag = 0;                  ///< optional key for demand promotion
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
#elif defined(STRATA_IO_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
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
#elif defined(STRATA_IO_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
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

    /// Promote any queued low-priority prefetch jobs matching `tag` to the high-priority demand queue.
    int promote_demand(uint64_t tag) {
        int moved = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = q_low_.begin(); it != q_low_.end();) {
                if (it->tag == tag) {
                    Job j = *it;
                    j.cancel = nullptr;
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

    /// Convenience synchronous helper: submit a batch and wait until `left == 0`.
    bool submit_and_wait(const DirectIoFile* file, const uint64_t* offs, const uint64_t* lens,
                         uint8_t* const* dsts, int n, bool low_priority = false) {
        if (n <= 0) return true;
        std::atomic<int> left{n};
        std::atomic<bool> bad{false};
        std::vector<Job> jobs(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            jobs[static_cast<std::size_t>(i)].file = file;
            jobs[static_cast<std::size_t>(i)].off = offs[i];
            jobs[static_cast<std::size_t>(i)].len = lens[i];
            jobs[static_cast<std::size_t>(i)].dst = dsts[i];
            jobs[static_cast<std::size_t>(i)].exact = true;
            jobs[static_cast<std::size_t>(i)].left = &left;
            jobs[static_cast<std::size_t>(i)].bad = &bad;
        }
        push(jobs.data(), n, low_priority);
        while (left.load(std::memory_order_acquire) > 0) wait_any(1000);
        return !bad.load(std::memory_order_acquire);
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
        const uint64_t lead = j.off % kDirectAlign;
        if (j.exact) {
            thread_local void* tl_bounce = nullptr;
            thread_local std::size_t tl_cap = 0;
            const std::size_t need = static_cast<std::size_t>(direct_span(j.off, j.len));
            if (j.file->direct_ok()) {
                if (tl_cap < need) {
                    if (tl_bounce) free_aligned(tl_bounce, tl_cap);
                    tl_cap = std::max<std::size_t>(need, 4u << 20);
                    tl_bounce = alloc_aligned(tl_cap);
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
            (reinterpret_cast<uintptr_t>(j.dst) & (kDirectAlign - 1)) == 0 &&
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
                if (s.bounce) { free_aligned(s.bounce, s.bounce_cap); s.bounce = nullptr; s.bounce_cap = 0; }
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
                const uint64_t lead = s.job.off % kDirectAlign;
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
                    (j.exact || ((reinterpret_cast<uintptr_t>(j.dst) & (kDirectAlign - 1)) == 0));
                HANDLE h = INVALID_HANDLE_VALUE;
                void* target = nullptr;
                DWORD want = 0;
                uint64_t file_pos = 0;
                if (can_direct) {
                    const uint64_t span = direct_span(j.off, j.len);
                    if (j.exact) {
                        if (s.bounce_cap < span) {
                            if (s.bounce) free_aligned(s.bounce, s.bounce_cap);
                            s.bounce_cap = std::max<std::size_t>(static_cast<std::size_t>(span), 2u << 20);
                            s.bounce = alloc_aligned(s.bounce_cap);
                            if (!s.bounce) s.bounce_cap = 0;
                        }
                        target = s.bounce;
                    } else {
                        target = j.dst;
                    }
                    if (target != nullptr && span <= (64ull << 20)) {
                        h = j.file->direct_handle();
                        file_pos = align_down(j.off);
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
                    target = j.exact ? j.dst : (j.keep ? j.keep : (j.dst + (j.off % kDirectAlign)));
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
            const uint64_t lead = sp->used_direct ? (sp->job.off % kDirectAlign) : 0;
            const bool enough = (ok || GetLastError() == ERROR_HANDLE_EOF) &&
                                static_cast<uint64_t>(transferred) >= lead + sp->job.len;
            if (!enough && sp->used_direct) {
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
#elif defined(STRATA_IO_HAVE_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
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
        // Probe one NOP to verify io_uring_enter is allowed by seccomp.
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
                if (s.bounce) { free_aligned(s.bounce, s.bounce_cap); s.bounce = nullptr; s.bounce_cap = 0; }
            }
        };

        for (;;) {
            if (inflight == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_high_.empty() || !q_low_.empty(); });
                if (quit_ && q_high_.empty() && q_low_.empty()) break;
            }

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
                        (j.exact || ((reinterpret_cast<uintptr_t>(j.dst) & (kDirectAlign - 1)) == 0));
                    int fd = -1;
                    void* target = nullptr;
                    uint64_t file_pos = 0;
                    uint32_t want = 0;
                    if (can_direct) {
                        const uint64_t span = direct_span(j.off, j.len);
                        if (j.exact) {
                            if (s.bounce_cap < span) {
                                if (s.bounce) free_aligned(s.bounce, s.bounce_cap);
                                s.bounce_cap = std::max<std::size_t>(static_cast<std::size_t>(span), 2u << 20);
                                s.bounce = alloc_aligned(s.bounce_cap);
                                if (!s.bounce) s.bounce_cap = 0;
                            }
                            target = s.bounce;
                        } else {
                            target = j.dst;
                        }
                        if (target != nullptr && span <= (64ull << 20)) {
                            fd = j.file->direct_fd();
                            file_pos = align_down(j.off);
                            want = static_cast<uint32_t>(span);
                            s.used_direct = true;
                            s.want_span = span;
                        }
                    }
                    if (fd < 0) {
                        fd = j.file->buffered_fd();
                        file_pos = j.off;
                        want = static_cast<uint32_t>(j.len);
                        target = j.exact ? j.dst : (j.keep ? j.keep : (j.dst + (j.off % kDirectAlign)));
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
                const uint64_t lead = s.used_direct ? (s.job.off % kDirectAlign) : 0;
                const bool ok = (res > 0) && (static_cast<uint64_t>(res) >= lead + s.job.len);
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
// SsdPrefillReadAhead: double-buffered layer-major Direct-IO prefill reader
// Shared across CUDA, HIP, SYCL, and Metal for 32K-128K superchunk streaming.
// ---------------------------------------------------------------------------
class SsdPrefillReadAhead {
public:
    /// Recommended superchunk tokens = ceil1024(gpu_prompt_tps * missing_gb / drive_gbps), clamped to [2048, max_cap].
    static int recommended_superchunk(double gpu_prompt_tps, double missing_gb, double drive_gbps,
                                      int max_cap = 32768) noexcept {
        if (missing_gb <= 0.0 || drive_gbps <= 0.1 || gpu_prompt_tps <= 1.0) return std::min(8192, max_cap);
        const double raw = (gpu_prompt_tps * missing_gb) / drive_gbps;
        const int rounded = (static_cast<int>(raw) + 1023) & ~1023;
        return std::clamp(rounded, 2048, std::max(2048, max_cap));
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
        const std::size_t alloc_sz = static_cast<std::size_t>(align_up(max_layer_bytes + 5 * kPlaneSlack));
        for (int s = 0; s < 2; ++s) {
            bufs_[s].data = alloc_aligned(alloc_sz);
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
            if (bufs_[s].data) { free_aligned(bufs_[s].data, bufs_[s].capacity); bufs_[s].data = nullptr; }
            bufs_[s].capacity = 0;
            bufs_[s].block = -1;
        }
    }

    /// Start reading all 3 planes of `block` in 4 MiB chunks (QD >= 16) into double-buffer `slot` (0 or 1).
    /// Supports optional `mirror_files` to stripe chunks across two NVMe drives.
    bool start_layer(DirectIoQueue& q, int slot, int block, const DirectIoFile* files[3],
                     const uint64_t file_offs[3], const std::size_t plane_bytes[3],
                     const DirectIoFile* mirror_files[3] = nullptr) {
        if (slot < 0 || slot > 1 || !bufs_[slot].data) return false;
        auto& b = bufs_[slot];
        while (b.left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        std::size_t total = kPlaneSlack;
        for (int r = 0; r < 3; ++r) {
            b.plane_off[r] = total;
            b.plane_bytes[r] = plane_bytes[r];
            total += static_cast<std::size_t>(align_up(plane_bytes[r])) + kPlaneSlack;
        }
        if (total + kPlaneSlack > b.capacity) return false;
        b.block = block;
        b.bad.store(false, std::memory_order_relaxed);

        constexpr std::size_t kChunk = 4u << 20;
        std::vector<DirectIoQueue::Job> jobs;
        uint64_t chunk_id = 0;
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
        q.push(jobs.data(), static_cast<int>(jobs.size()), false);
        return true;
    }

    /// Ring-based direct read of `n` experts into caller-provided staging buffers (for 12-16 GB cards).
    static bool read_expert_group(DirectIoQueue& q, const DirectIoFile* files[3],
                                  const uint64_t plane_file_offs[3], const std::size_t per_expert_bytes[3],
                                  const int32_t* expert_ids, int n,
                                  void* dst_planes[3], const std::size_t dst_stride[3],
                                  const DirectIoFile* mirror_files[3] = nullptr) {
        if (n <= 0 || !expert_ids) return true;
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
        std::vector<DirectIoQueue::Job> jobs;
        jobs.reserve(static_cast<std::size_t>(n) * 3);
        uint64_t seq = 0;
        for (int r = 0; r < 3; ++r) {
            const std::size_t per = per_expert_bytes[r];
            if (!dst_planes[r] || per > dst_stride[r]) return false;
            auto* base_dst = static_cast<uint8_t*>(dst_planes[r]);
            const DirectIoFile* mf = mirror_files ? mirror_files[r] : nullptr;
            for (int i = 0; i < n; ++i) {
                const int e = expert_ids[i];
                if (e < 0) return false;
                DirectIoQueue::Job j{};
                j.file = (mf && mf->is_open() && ((seq++) & 1ull)) ? mf : files[r];
                j.off = plane_file_offs[r] + static_cast<uint64_t>(e) * per;
                j.len = per;
                j.dst = base_dst + static_cast<std::size_t>(i) * dst_stride[r];
                j.exact = true;
                j.left = &left;
                j.bad = &bad;
                jobs.push_back(j);
            }
        }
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

}  // namespace strata::io
