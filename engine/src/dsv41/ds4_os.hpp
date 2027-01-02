// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_os.hpp - the few OS services maya-ds4 needs, on Linux and on Windows: files read at an offset and
// mapped read-only (the experts read in place), page-cache hints, anonymous host memory on a NUMA node, thread pinning,
// each NUMA node's physical cores, the RAM this process can still get.  (On Windows as src/core/expert_source.cpp
// does it for GLM: no FILE_FLAG_RANDOM_ACCESS - the page cache must keep what it read.)
#pragma once

#if defined(__APPLE__)
#include "ds4_os_apple.h"   // the Linux calls the body uses, on macOS
#endif

#include <algorithm>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>   // (K32QueryWorkingSetEx: kernel32's, no psapi.lib)
#include <timeapi.h>   // (timeBeginPeriod: windows.h with WIN32_LEAN_AND_MEAN does not bring it; winmm.lib below)
#if defined(_MSC_VER)
#pragma comment(lib, "winmm.lib")
#endif
#include "strata/platform/commit.hpp"
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::ds4::os {

/// Windows sleeps in 15.6 ms ticks unless a process asks for finer ones: the CPU lane's service thread naps (sleep_for 20 us)
/// between tokens, and the device's first wait of the next token then waits out the tick.  1 ms for the process's life
/// (Project Maya #358).  Off by default (owner PC, shipped profile, 3 pairs: not faster in every pair); DS4_TIMER_MS=1 turns it on.
/// Elsewhere nothing.
inline void fine_timer() {
#if defined(_WIN32)
    const char* v = std::getenv("DS4_TIMER_MS");
    const int ms = v != nullptr ? std::atoi(v) : 0;
    if (ms > 0) timeBeginPeriod((UINT) ms);
#endif
}

using fd_t = intptr_t;
constexpr fd_t kBadFd = -1;

#if defined(_WIN32)
inline std::wstring wide(const std::string& s) {   // UTF-8 -> UTF-16 (a path with non-ASCII characters)
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) (n > 0 ? n : 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
namespace detail {
/// Per-thread manual-reset event for single overlapped reads (closed when the thread exits).
inline HANDLE thread_overlapped_event() {
    struct Ev {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    return ev.h;
}
}  // namespace detail
#endif

/// A file opened for reading (kBadFd: it could not be).
inline fd_t open_ro(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// The same file opened for unbuffered reads (Linux: O_DIRECT - no page cache, the disk straight into the buffer;
/// kBadFd where the filesystem refuses it, or on Windows, whose unbuffered reads of a mapped file take a slow path)
inline fd_t open_direct(const std::string& path) {
#if defined(_WIN32)
    // FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED: the disk straight into an aligned buffer, any number of reads in flight on
    // one handle (DS4_WIN_DIRECT=0: none, the page cache's buffered reads as before)
    static const bool off = [] {
        const char* v = std::getenv("DS4_WIN_DIRECT");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (off) return kBadFd;
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return kBadFd;
#if defined(__APPLE__)
    // (O_DIRECT is 0 here: without F_NOCACHE these reads went through the unified buffer cache at 3.4 GB/s; the disk does 10-18 GB/s
    // unbuffered, and the experts' pages no longer push the CPU lane's hot ones out of the cache)
    if (std::getenv("DS4_MAC_BUFFERED_READS") == nullptr) fcntl(fd, F_NOCACHE, 1);
#endif
    return (fd_t) fd;
#endif
}
/// [off, off + n) through an unbuffered descriptor into dst, a kDirectAlign-aligned buffer of at least
/// direct_span(off, n) bytes: the file read from off rounded down, so the bytes land at dst + (off % kDirectAlign).
/// False if a read fails (the caller reads buffered instead).
constexpr uint64_t kDirectAlign = 4096;
inline uint64_t direct_span(uint64_t off, uint64_t n) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), a1 = (off + n + kDirectAlign - 1) & ~(kDirectAlign - 1);
    return a1 - a0;
}
inline bool pread_direct(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    struct Ev {   // (each thread its own, closed when it ends)
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    {   // DS4_READ_SPLIT (default 1): a read of 2 MB or more goes out as that many overlapped reads at once (a deeper queue for one
        // expert matrix; on a file with no view the drive does 6.5 GB/s at a queue of 4 against 3.4 at 1)
        static const int split = std::getenv("DS4_READ_SPLIT") ? std::max(1, std::min(16, std::atoi(std::getenv("DS4_READ_SPLIT")))) : 1;
        if (split > 1 && need >= (2ull << 20) && need < (1ull << 30)) {
            const uint64_t seg = (((need + split - 1) / split) + kDirectAlign - 1) & ~(kDirectAlign - 1);
            struct SOv { OVERLAPPED ov; HANDLE h; uint64_t len; };
            SOv o[16];
            int cnt = 0;
            bool okk = true;
            for (uint64_t at = 0; at < need && cnt < 16; at += seg, ++cnt) {
                o[cnt].ov = OVERLAPPED{};
                o[cnt].len = std::min(seg, need - at);
                o[cnt].h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                const uint64_t fat = a0 + at;
                o[cnt].ov.Offset = (DWORD) (fat & 0xffffffffu);
                o[cnt].ov.OffsetHigh = (DWORD) (fat >> 32);
                o[cnt].ov.hEvent = o[cnt].h;
                if (!ReadFile((HANDLE) f, p + at, (DWORD) o[cnt].len, nullptr, &o[cnt].ov) && GetLastError() != ERROR_IO_PENDING) okk = false;
            }
            uint64_t total = 0;
            for (int i = 0; i < cnt; ++i) {
                DWORD r = 0;
                if (!GetOverlappedResult((HANDLE) f, &o[i].ov, &r, TRUE) && GetLastError() != ERROR_HANDLE_EOF) okk = false;
                total += r;
                if (r != o[i].len && i + 1 < cnt) okk = false;   // (only the last segment may be short, at the file's end)
                CloseHandle(o[i].h);
            }
            return okk && total >= want;
        }
    }
    uint64_t got = 0;
    while (got < need) {
        const DWORD ask = (DWORD) std::min<uint64_t>(need - got, 1ull << 30);   // (a multiple of 4096)
        OVERLAPPED ov{};
        const uint64_t at = a0 + got;
        ov.Offset = (DWORD) (at & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (at >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD r = 0;
        if (!ReadFile((HANDLE) f, p + got, ask, nullptr, &ov)) {
            const DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) break;
            if (e != ERROR_IO_PENDING) return false;
        }
        if (!GetOverlappedResult((HANDLE) f, &ov, &r, TRUE)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            return false;
        }
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += r;
        if (r % kDirectAlign != 0) break;
    }
    return got >= want;
#else
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = ::pread((int) f, p + got, (size_t) std::min<uint64_t>(need - got, 1ull << 30), (off_t) (a0 + got));
        if (r < 0) return false;
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
#endif
}
/// Windows: the file opened for overlapped unbuffered random reads (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
/// FILE_FLAG_RANDOM_ACCESS), for a file no view of this process maps - unbuffered reads of a mapped file take a slow
/// path there (open_direct); kBadFd elsewhere.
inline fd_t open_unbuffered(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                           nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    (void) path;
    return kBadFd;
#endif
}
/// File opened for overlapped random buffered reads (Windows: FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS so
/// arbitrary Engram batches fly to the drive in parallel without sequential read-ahead thrashing; POSIX: O_RDONLY).
inline fd_t open_overlapped_random(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// [off, off + n) through open_unbuffered's handle into buf, kDirectAlign-aligned and at least direct_span(off, n)
/// bytes: the bytes land at buf + off % kDirectAlign.  Safe on overlapped handles (including handles bound to an IOCP).
inline bool pread_unbuffered(fd_t f, void* buf, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    if (f == kBadFd) return false;
    if (n == 0) return true;
    HANDLE ev = detail::thread_overlapped_event();
    if (ev == nullptr) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), span = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) buf;
    uint64_t got_total = 0;
    while (got_total < span) {
        const DWORD ask = (DWORD) std::min<uint64_t>(span - got_total, 1ull << 30);
        const uint64_t at = a0 + got_total;
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (at & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (at >> 32);
        // Low bit set: prevents posting a stray packet if `f` is bound to an IOCP.
        ov.hEvent = (HANDLE) ((uintptr_t) ev | 1u);
        ResetEvent(ev);
        DWORD r = 0;
        if (!ReadFile((HANDLE) f, p + got_total, ask, &r, &ov)) {
            const DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) break;
            if (e != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult((HANDLE) f, &ov, &r, TRUE)) {
                if (GetLastError() == ERROR_HANDLE_EOF) break;
                return false;
            }
        }
        if (r == 0) break;
        got_total += r;
        if (r % kDirectAlign != 0) break;
    }
    return got_total >= want;
#else
    (void) f, (void) buf, (void) n, (void) off;
    return false;
#endif
}
/// The same file opened for reads from many threads at once (Windows runs the reads of a synchronous handle one at a
/// time, so an overlapped one; Linux: a plain descriptor, pread is concurrent anyway)
inline fd_t open_par(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// n bytes at off through open_par's handle (any thread, concurrently)
inline bool pread_par(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    struct Ev {   // (each thread its own, closed when it ends)
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const DWORD want = (DWORD) std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, want, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) return false;
        if (!GetOverlappedResult((HANDLE) f, &ov, &got, TRUE) || got == 0) return false;
        p += got, off += got, n -= got;
    }
    return true;
#else
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread((int) f, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
        if (r <= 0) return false;
        p += r, off += (uint64_t) r, n -= (uint64_t) r;
    }
    return true;
#endif
}
/// `from` renamed to `to`, replacing `to` if it exists (rename(2) does; Windows' rename fails on an existing file, so
/// MoveFileExW with MOVEFILE_REPLACE_EXISTING)
inline bool replace_file(const std::string& from, const std::string& to) {
#if defined(_WIN32)
    return MoveFileExW(wide(from).c_str(), wide(to).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}
inline void close_fd(fd_t f) {
    if (f == kBadFd) return;
#if defined(_WIN32)
    CloseHandle((HANDLE) f);
#else
    ::close((int) f);
#endif
}
inline uint64_t file_size(fd_t f) {
#if defined(_WIN32)
    LARGE_INTEGER sz{};
    return GetFileSizeEx((HANDLE) f, &sz) ? (uint64_t) sz.QuadPart : 0;
#else
    struct stat sb;
    return ::fstat((int) f, &sb) == 0 && sb.st_size > 0 ? (uint64_t) sb.st_size : 0;
#endif
}
/// n bytes at offset off into dst (any thread, concurrently); false if the file ends first or a read fails.
/// On Windows, safe on both synchronous and FILE_FLAG_OVERLAPPED handles (including handles bound to an IOCP).
inline bool pread_full(fd_t f, void* dst, uint64_t n, uint64_t off) {
    if (f == kBadFd) return false;
    if (n == 0) return true;
    uint8_t* p = (uint8_t*) dst;
#if defined(_WIN32)
    HANDLE ev = detail::thread_overlapped_event();
    if (ev == nullptr) return false;
#endif
    while (n > 0) {
        const uint64_t want = std::min<uint64_t>(n, 1ull << 30);
#if defined(_WIN32)
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        ov.hEvent = (HANDLE) ((uintptr_t) ev | 1u);
        ResetEvent(ev);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, (DWORD) want, &got, &ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult((HANDLE) f, &ov, &got, TRUE)) return false;
        }
        if (got == 0) return false;
        const uint64_t r = got;
#else
        const ssize_t rr = ::pread((int) f, p, (size_t) want, (off_t) off);
        if (rr <= 0) return false;
        const uint64_t r = (uint64_t) rr;
#endif
        p += r, off += r, n -= r;
    }
    return true;
}

/// One read request inside a parallel overlapped batch (`OverlappedBatchIO::execute` / `pread_batch_overlapped`).
struct BatchReadReq {
    fd_t fd = kBadFd;         // handle opened with open_overlapped_random / open_unbuffered (Windows) or open_ro
    uint64_t off = 0;         // byte offset in file
    uint32_t len = 0;         // exact bytes to read into dst
    void* dst = nullptr;      // destination buffer
    bool unbuffered = false;  // true if fd has FILE_FLAG_NO_BUFFERING (reads via 4 KiB-aligned slab)
    uint32_t tag = 0;         // caller-owned metadata, untouched by the engine
    uint8_t ok = 0;           // output: 1 if all `len` bytes were read, 0 on failure
};

/// Zero-allocation reusable parallel overlapped batch reader backed by a Windows I/O Completion Port (IOCP).
/// Supports arbitrary batch sizes (including > MAXIMUM_WAIT_OBJECTS = 64) via sliding-window pipelining and
/// batched `GetQueuedCompletionStatusEx` reaping, handling both buffered and 4 KiB-aligned unbuffered reads.
/// Not thread-safe per instance: keep one instance per worker thread alongside that thread's file handles.
class OverlappedBatchIO {
public:
    static constexpr uint32_t kDefaultMaxInFlight = 128;
    static constexpr uint32_t kSlabBytes = 4 * (uint32_t) kDirectAlign;   // 16 KiB per in-flight slot

    explicit OverlappedBatchIO(uint32_t max_in_flight = kDefaultMaxInFlight) {
#if defined(_WIN32)
        max_in_flight_ = std::max<uint32_t>(1u, std::min<uint32_t>(max_in_flight, 512u));
        slots_.resize(max_in_flight_);
        free_slots_.reserve(max_in_flight_);
        entries_.resize(max_in_flight_);
#else
        (void) max_in_flight;
#endif
    }
    ~OverlappedBatchIO() {
#if defined(_WIN32)
        if (iocp_ != nullptr) CloseHandle(iocp_);
        if (slab_arena_ != nullptr) VirtualFree(slab_arena_, 0, MEM_RELEASE);
#endif
    }
    OverlappedBatchIO(const OverlappedBatchIO&) = delete;
    OverlappedBatchIO& operator=(const OverlappedBatchIO&) = delete;

    /// Call before closing an `fd` that was passed to `execute()` so OS handle-value reuse cannot confuse tracking.
    void unbind(fd_t fd) {
#if defined(_WIN32)
        for (size_t i = 0; i < bound_.size(); ++i) {
            if (bound_[i].fd == fd) {
                bound_[i] = bound_.back();
                bound_.pop_back();
                return;
            }
        }
#else
        (void) fd;
#endif
    }
    /// Clear all tracked handles (call before closing a worker's handles).
    void reset_handles() {
#if defined(_WIN32)
        bound_.clear();
#endif
    }

    /// Execute `count` read requests in parallel. Sets `reqs[i].ok` to 1 on full read, 0 on failure.
    /// Returns the number of requests that succeeded.
    size_t execute(BatchReadReq* reqs, size_t count) {
        if (count == 0) return 0;
        for (size_t i = 0; i < count; ++i) reqs[i].ok = 0;
#if defined(_WIN32)
        if (iocp_ == nullptr) {
            iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
            if (iocp_ == nullptr) return execute_fallback(reqs, count);
        }

        free_slots_.clear();
        for (uint32_t i = 0; i < max_in_flight_; ++i) {
            slots_[i].active = false;
            free_slots_.push_back(max_in_flight_ - 1u - i);
        }

        size_t next = 0, in_flight = 0, ok_count = 0;
        while (next < count || in_flight > 0) {
            while (next < count && !free_slots_.empty()) {
                const uint32_t ri = (uint32_t) next++;
                BatchReadReq& req = reqs[ri];
                if (req.len == 0) {
                    req.ok = 1;
                    ++ok_count;
                    continue;
                }
                if (req.fd == kBadFd || req.dst == nullptr) continue;

                const bool use_unbuf = req.unbuffered;
                if (use_unbuf) {
                    const uint64_t sp = direct_span(req.off, req.len);
                    if (sp > kSlabBytes || !ensure_slabs()) {
                        if (pread_unbuffered_alloc(req.fd, req.dst, req.len, req.off)) {
                            req.ok = 1;
                            ++ok_count;
                        }
                        continue;
                    }
                }

                const BoundFd bf = bind_handle(req.fd);
                if (!bf.iocp_ok) {
                    const bool ok = use_unbuf ? pread_unbuffered_alloc(req.fd, req.dst, req.len, req.off)
                                              : pread_full(req.fd, req.dst, req.len, req.off);
                    if (ok) {
                        req.ok = 1;
                        ++ok_count;
                    }
                    continue;
                }

                const uint32_t si = free_slots_.back();
                free_slots_.pop_back();
                Slot& s = slots_[si];
                s.req_idx = ri;
                s.fd = req.fd;
                s.slab = use_unbuf ? (slab_arena_ + (size_t) si * kSlabBytes) : nullptr;
                s.unbuffered = use_unbuf;
                s.skip_on_success = bf.skip_on_success;
                if (use_unbuf) {
                    s.a0 = req.off & ~(kDirectAlign - 1);
                    s.span = direct_span(req.off, req.len);
                    s.lead = (uint32_t) (req.off - s.a0);
                    s.want = (uint64_t) s.lead + req.len;
                } else {
                    s.a0 = req.off;
                    s.span = req.len;
                    s.lead = 0;
                    s.want = req.len;
                }
                s.got = 0;
                s.active = false;

                const IssueRes ir = issue_slot_io(s, req);
                if (ir == IssueRes::Pending) {
                    s.active = true;
                    ++in_flight;
                } else {
                    if (ir == IssueRes::DoneOk) {
                        req.ok = 1;
                        ++ok_count;
                    }
                    free_slots_.push_back(si);
                }
            }

            if (in_flight == 0) break;

            ULONG removed = 0;
            const ULONG want_max = (ULONG) std::min<size_t>(in_flight, entries_.size());
            if (!GetQueuedCompletionStatusEx(iocp_, entries_.data(), want_max, &removed, INFINITE, FALSE)) {
                // Cancel and drain any in-flight kernel IRPs before returning so OVERLAPPED/dst memory stays valid.
                for (Slot& s : slots_) {
                    if (!s.active) continue;
                    CancelIoEx((HANDLE) s.fd, &s.ov);
                    DWORD dummy = 0;
                    GetOverlappedResult((HANDLE) s.fd, &s.ov, &dummy, TRUE);
                    s.active = false;
                }
                break;
            }

            for (ULONG k = 0; k < removed; ++k) {
                Slot* sp = reinterpret_cast<Slot*>(entries_[k].lpOverlapped);
                if (sp == nullptr) continue;
                const uint32_t si = (uint32_t) (sp - slots_.data());
                BatchReadReq& req = reqs[sp->req_idx];
                sp->active = false;
                --in_flight;

                DWORD got_now = 0;
                const BOOL gor = GetOverlappedResult((HANDLE) sp->fd, &sp->ov, &got_now, FALSE);
                if (!gor) {
                    if (GetLastError() == ERROR_HANDLE_EOF && sp->got >= sp->want) {
                        if (sp->unbuffered) std::memcpy(req.dst, sp->slab + sp->lead, req.len);
                        req.ok = 1;
                        ++ok_count;
                    }
                    free_slots_.push_back(si);
                    continue;
                }
                if (got_now == 0) {
                    if (sp->got >= sp->want) {
                        if (sp->unbuffered) std::memcpy(req.dst, sp->slab + sp->lead, req.len);
                        req.ok = 1;
                        ++ok_count;
                    }
                    free_slots_.push_back(si);
                    continue;
                }

                sp->got += got_now;
                if (sp->got >= sp->want) {
                    if (sp->unbuffered) std::memcpy(req.dst, sp->slab + sp->lead, req.len);
                    req.ok = 1;
                    ++ok_count;
                    free_slots_.push_back(si);
                    continue;
                }
                if (sp->unbuffered && (got_now % kDirectAlign != 0)) {
                    // Unbuffered partial sector indicates EOF before reaching `want`.
                    free_slots_.push_back(si);
                    continue;
                }

                // Short read before EOF: re-issue remaining bytes in the same slot.
                const IssueRes ir = issue_slot_io(*sp, req);
                if (ir == IssueRes::Pending) {
                    sp->active = true;
                    ++in_flight;
                } else {
                    if (ir == IssueRes::DoneOk) {
                        req.ok = 1;
                        ++ok_count;
                    }
                    free_slots_.push_back(si);
                }
            }
        }
        return ok_count;
#else
        return execute_fallback(reqs, count);
#endif
    }

private:
    static size_t execute_fallback(BatchReadReq* reqs, size_t count) {
        size_t ok_count = 0;
        for (size_t i = 0; i < count; ++i) {
            BatchReadReq& r = reqs[i];
            if (r.len == 0) {
                r.ok = 1;
                ++ok_count;
                continue;
            }
            if (r.fd == kBadFd || r.dst == nullptr) continue;
#if defined(_WIN32)
            const bool ok = r.unbuffered ? pread_unbuffered_alloc(r.fd, r.dst, r.len, r.off)
                                         : pread_full(r.fd, r.dst, r.len, r.off);
#else
            const bool ok = pread_full(r.fd, r.dst, r.len, r.off);
#endif
            if (ok) {
                r.ok = 1;
                ++ok_count;
            }
        }
        return ok_count;
    }

#if defined(_WIN32)
    struct Slot {
        OVERLAPPED ov{};          // must stay first so reinterpret_cast<Slot*>(lpOverlapped) is exact
        uint32_t req_idx = 0;
        fd_t fd = kBadFd;
        uint8_t* slab = nullptr;
        uint64_t a0 = 0;
        uint64_t span = 0;
        uint64_t want = 0;
        uint64_t got = 0;
        uint32_t lead = 0;
        bool unbuffered = false;
        bool skip_on_success = false;
        bool active = false;
    };
    static_assert(offsetof(Slot, ov) == 0, "OVERLAPPED must be at offset 0 of Slot");

    struct BoundFd {
        fd_t fd = kBadFd;
        bool skip_on_success = false;
        bool iocp_ok = false;
    };

    enum class IssueRes { Pending, DoneOk, DoneFail };

    static bool pread_unbuffered_alloc(fd_t fd, void* dst, uint32_t len, uint64_t off) {
        const uint64_t sp = direct_span(off, len);
        uint8_t* tmp = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) sp, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (tmp == nullptr) return false;
        const bool ok = pread_unbuffered(fd, tmp, len, off);
        if (ok) std::memcpy(dst, tmp + (off & (kDirectAlign - 1)), len);
        VirtualFree(tmp, 0, MEM_RELEASE);
        return ok;
    }

    bool ensure_slabs() {
        if (slab_arena_ != nullptr) return true;
        const size_t bytes = (size_t) max_in_flight_ * kSlabBytes;
        slab_arena_ = (uint8_t*) VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        return slab_arena_ != nullptr;
    }

    BoundFd bind_handle(fd_t fd) {
        for (const BoundFd& b : bound_) {
            if (b.fd == fd) return b;
        }
        BoundFd b;
        b.fd = fd;
        if (CreateIoCompletionPort((HANDLE) fd, iocp_, (ULONG_PTR) fd, 0) != nullptr) {
            b.iocp_ok = true;
            b.skip_on_success = (SetFileCompletionNotificationModes((HANDLE) fd, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS) != 0);
        }
        bound_.push_back(b);
        return b;
    }

    static IssueRes issue_slot_io(Slot& s, BatchReadReq& req) {
        while (s.got < s.span) {
            const uint64_t at = s.a0 + s.got;
            const DWORD ask = (DWORD) std::min<uint64_t>(s.span - s.got, 1ull << 30);
            uint8_t* buf = s.unbuffered ? (s.slab + s.got) : ((uint8_t*) req.dst + s.got);
            s.ov = OVERLAPPED{};
            s.ov.Offset = (DWORD) (at & 0xffffffffu);
            s.ov.OffsetHigh = (DWORD) (at >> 32);
            const BOOL ok = ReadFile((HANDLE) s.fd, buf, ask, nullptr, &s.ov);
            if (ok) {
                if (!s.skip_on_success) return IssueRes::Pending;
                DWORD got_now = 0;
                if (!GetOverlappedResult((HANDLE) s.fd, &s.ov, &got_now, FALSE)) {
                    if (GetLastError() == ERROR_HANDLE_EOF && s.got >= s.want) {
                        if (s.unbuffered) std::memcpy(req.dst, s.slab + s.lead, req.len);
                        return IssueRes::DoneOk;
                    }
                    return IssueRes::DoneFail;
                }
                if (got_now == 0) {
                    if (s.got >= s.want) {
                        if (s.unbuffered) std::memcpy(req.dst, s.slab + s.lead, req.len);
                        return IssueRes::DoneOk;
                    }
                    return IssueRes::DoneFail;
                }
                s.got += got_now;
                if (s.got >= s.want) {
                    if (s.unbuffered) std::memcpy(req.dst, s.slab + s.lead, req.len);
                    return IssueRes::DoneOk;
                }
                if (s.unbuffered && (got_now % kDirectAlign != 0)) return IssueRes::DoneFail;
                continue;
            }
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) return IssueRes::Pending;
            if (err == ERROR_HANDLE_EOF) {
                if (s.got >= s.want) {
                    if (s.unbuffered) std::memcpy(req.dst, s.slab + s.lead, req.len);
                    return IssueRes::DoneOk;
                }
                return IssueRes::DoneFail;
            }
            return IssueRes::DoneFail;
        }
        if (s.unbuffered) std::memcpy(req.dst, s.slab + s.lead, req.len);
        return IssueRes::DoneOk;
    }

    HANDLE iocp_ = nullptr;
    uint32_t max_in_flight_ = kDefaultMaxInFlight;
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_slots_;
    std::vector<OVERLAPPED_ENTRY> entries_;
    uint8_t* slab_arena_ = nullptr;
    std::vector<BoundFd> bound_;
#endif
};

/// Execute a batch of overlapped reads through a reusable `OverlappedBatchIO` engine.
inline size_t pread_batch_overlapped(OverlappedBatchIO& io, BatchReadReq* reqs, size_t count) {
    return io.execute(reqs, count);
}
/// The whole file mapped read-only (nullptr: it could not be).
inline void* map_ro(fd_t f, uint64_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    HANDLE m = CreateFileMappingW((HANDLE) f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) return nullptr;
    void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);   // (the view keeps the mapping)
    return v;
#else
    void* p = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, (int) f, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}
inline void unmap(void* p, uint64_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    UnmapViewOfFile(p);
#else
    ::munmap(p, (size_t) bytes);
#endif
}
/// A hint that [off, off + n) of the file is needed soon (need) or not again soon (!need); nothing where the OS has
/// no such hint for a file (Windows' page cache reads ahead on its own).
inline void advise(fd_t f, uint64_t off, uint64_t n, bool need) {
#if defined(_WIN32)
    (void) f, (void) off, (void) n, (void) need;
#else
    posix_fadvise((int) f, (off_t) off, (off_t) n, need ? POSIX_FADV_WILLNEED : POSIX_FADV_DONTNEED);
#endif
}

/// Ranges of a file's mapping about to be read: the OS reads them in now, with large requests side by side, instead of
/// a page fault at a time later (Windows: PrefetchVirtualMemory - cold expert-sized pieces came in 5x faster on an NVMe;
/// Linux: madvise WILLNEED, the kernel's read-ahead of the whole range).  Best effort: a failure changes nothing.
inline void prefetch(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> r(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        r[i].VirtualAddress = const_cast<void*>(ranges[i].first);
        r[i].NumberOfBytes = ranges[i].second;
    }
    PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) r.size(), r.data(), 0);
#else
    const uintptr_t pg = 4096;
    for (const auto& x : ranges) {
        const uintptr_t a = (uintptr_t) x.first, b = a & ~(pg - 1);
        madvise((void*) b, x.second + (a - b), MADV_WILLNEED);
    }
#endif
}

/// Whether every page of [p, p + n) of a file's mapping is in the page cache (Linux mincore; elsewhere false: the
/// caller reads buffered anyway, which the cache serves)
inline bool resident(const void* p, size_t n) {
#if defined(_WIN32)
    (void) p, (void) n;
    return false;
#else
    const uintptr_t pg = 4096, a = (uintptr_t) p, b = a & ~(pg - 1);
    const size_t len = n + (a - b), np = (len + pg - 1) / pg;
    thread_local std::vector<unsigned char> v;
    if (v.size() < np) v.resize(np);
    if (mincore((void*) b, len, v.data()) != 0) return false;
    for (size_t i = 0; i < np; ++i)
        if ((v[i] & 1) == 0) return false;
    return true;
#endif
}

/// Whether a range of a file's mapping looks resident, so that prefetch() would only cost CPU time (it walks every page:
/// ~50 ns a 4 KiB page on Windows - 0.34 ms for a 6.3 MB expert matrix on a Strix Halo): `samples` pages spread over
/// it all resident (Linux: mincore, the page cache; Windows: QueryWorkingSetEx, the process's working set - a page on
/// the standby list counts as not resident, and prefetch() is what brings those back cheaply).  An expert's pages are
/// read together, so they come and go together: a wrong "yes" costs page faults, a wrong "no" a prefetch.
inline bool resident_sampled(const void* p, size_t bytes, int samples = 8) {
    if (bytes == 0) return true;
    const uintptr_t pg = 4096, a = (uintptr_t) p, span = bytes - 1;
    samples = std::max(1, std::min(samples, 16));
#if defined(_WIN32)
    PSAPI_WORKING_SET_EX_INFORMATION w[16] = {};
    for (int i = 0; i < samples; ++i)
        w[i].VirtualAddress = (PVOID) ((a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1));
    if (!K32QueryWorkingSetEx(GetCurrentProcess(), w, (DWORD) (samples * sizeof w[0]))) return false;
    for (int i = 0; i < samples; ++i)
        if (!w[i].VirtualAttributes.Valid) return false;
    return true;
#else
    for (int i = 0; i < samples; ++i) {
        unsigned char v = 0;
        const uintptr_t at = (a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1);
        if (mincore((void*) at, pg, &v) != 0 || !(v & 1)) return false;
    }
    return true;
#endif
}
/// prefetch() of the ranges that do not look resident (resident_sampled) - on Windows, where PrefetchVirtualMemory walks
/// every page of a resident range (0.34 ms a 6.3 MB expert matrix on a Strix Halo); Linux's madvise(WILLNEED) on cached
/// pages costs ~1 us a matrix (a Core i5-12600T), less than the residency check (2.5 us): every range there
inline void prefetch_cold(const std::vector<std::pair<const void*, size_t>>& ranges) {
#if defined(_WIN32)
    static const bool all = [] {   // (DS4_PF_ALL=1: every range, as before)
        const char* v = std::getenv("DS4_PF_ALL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (all) return prefetch(ranges);
    std::vector<std::pair<const void*, size_t>> cold;
    for (const auto& x : ranges)
        if (!resident_sampled(x.first, x.second)) cold.push_back(x);
    prefetch(cold);
#else
    prefetch(ranges);
#endif
}

/// Whether [p, p + n) of a file's mapping is in RAM now: every page (Linux, one mincore), sampled pages of the working
/// set (Windows; a page on the standby list counts as not in RAM)
inline bool in_ram(const void* p, size_t n) {
#if defined(_WIN32)
    return resident_sampled(p, n, 8);
#else
    return resident(p, n);
#endif
}

/// (a test of DISK_SKIP_AUTO's switch back) this process's file mappings out of RAM: Linux - its pages unmapped
/// (madvise DONTNEED) and the files' cached pages dropped (posix_fadvise DONTNEED; clean pages, no root needed);
/// Windows - the mapped views out of the working set (VirtualUnlock of unlocked pages), then the rest of it
inline void drop_cached(const std::vector<std::pair<uint8_t*, size_t>>& maps, const std::vector<fd_t>& fds) {
#if defined(_WIN32)
    (void) fds;
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) VirtualUnlock((LPVOID) m.first, m.second);
    K32EmptyWorkingSet(GetCurrentProcess());
#else
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) madvise((void*) m.first, m.second, MADV_DONTNEED);
    for (fd_t f : fds)
        if (f != kBadFd) posix_fadvise((int) f, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

/// Bytes free in the kernel's explicit huge-page pool (HugePages_Free x Hugepagesize); 0 elsewhere or when unreadable.
/// (MemAvailable does not count a reserved pool, so a budget that must see it - the copy arena on DS4_COPY_HUGETLB -
/// adds this.)
inline uint64_t huge_free_bytes() {
#if defined(_WIN32)
    return 0;
#else
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    uint64_t pages = 0, size_kb = 0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long v = 0;
        if (std::sscanf(line, "HugePages_Free: %llu", &v) == 1) pages = v;
        else if (std::sscanf(line, "Hugepagesize: %llu kB", &v) == 1) size_kb = v;
    }
    std::fclose(f);
    return pages * size_kb * 1024ull;
#endif
}

/// Anonymous memory on explicit 2 MB huge pages (MAP_HUGETLB, from the kernel's pool - reserve it first, e.g.
/// `sysctl vm.nr_hugepages=N`): rounded up to a whole number of huge pages, `*got` its size.  nullptr: the pool is empty
/// or the kernel cannot.  (Unlike THP, a pin of this memory keeps 2 MB pages: a DMA from it does not need 4 KB
/// translations, which is what DS4_COPY_PIN's registered arena wanted.)
inline void* huge_alloc(size_t bytes, size_t* got = nullptr) {
#if defined(_WIN32) || defined(__APPLE__)   // (macOS has no MAP_HUGETLB)
    (void) bytes, (void) got;
    return nullptr;
#else
    const size_t hp = (size_t) 2 << 20;
    const size_t hb = (bytes + hp - 1) / hp * hp;
    void* m = ::mmap(nullptr, hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (got != nullptr) *got = hb;
    return m;
#endif
}

/// Anonymous memory on NUMA node `node` of `nodes` (node < 0 or nodes < 2: wherever the first touch puts it), on huge
/// pages where the OS gives them; nullptr if it cannot be had.
inline void* anon_alloc(size_t bytes, int node, int nodes) {
#if defined(_WIN32)
    if (node >= 0 && nodes > 1)
        return VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                  (DWORD) node);
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Skip MADV_HUGEPAGE when Linux THP defrag is [madvise]/[always]/[defer+madvise]: on long-uptime servers
    // with fragmented RAM, MADV_HUGEPAGE triggers synchronous kernel compaction across all copy threads
    // (dropping 80 GB load from ~5 GB/s down to ~40 MB/s). Allow opt-in via STRATA_DS4_THP=1.
    static const bool thp_madvise_ok = [] {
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
    if (thp_madvise_ok) madvise(m, bytes, MADV_HUGEPAGE);
#elif defined(MADV_HUGEPAGE)
    madvise(m, bytes, MADV_HUGEPAGE);
#endif
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, m, bytes, 2 /* MPOL_BIND */, mask, 256, 0);
    }
    return m;
#endif
}
/// An address range of `bytes` reserved (no memory behind it yet), and pieces of it made real: the store's arena is one range so a
/// kernel can tell its pointers by [lo, hi).  nullptr: it could not be had.
inline void* range_reserve(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
#endif
}
inline bool range_commit(void* p, size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return ::mprotect(p, bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}
/// A committed piece of a reserved range given back to the system (its address range stays reserved)
inline void range_decommit(void* p, size_t bytes) {
#if defined(_WIN32)
    VirtualFree(p, bytes, MEM_DECOMMIT);
#else
    ::madvise(p, bytes, MADV_DONTNEED);
    ::mprotect(p, bytes, PROT_NONE);
#endif
}
inline void range_release(void* p, size_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}
inline void anon_free(void* p, size_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}

/// Per-NUMA-node memory & 1 GiB HugeTLB inventory (Linux /sys/devices/system/node).
struct NumaNodeMem {
    int node = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t avail_bytes = 0;   // MemFree + reclaimable FilePages (excluding Shmem/Unevictable) + SReclaimable
    uint64_t free_huge1g = 0;   // free 1 GiB HugeTLB pages on this node
};

/// Discover online NUMA nodes and live per-node RAM / 1 GiB hugepage availability (< 0.1 ms).
/// Excludes non-reclaimable Shmem and Unevictable bytes from Linux node FilePages.
inline std::vector<NumaNodeMem> numa_node_mem() {
    std::vector<NumaNodeMem> out;
#if defined(__linux__)
    std::vector<int> ids;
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
                for (unsigned long nd = a; nd <= b && nd < 256ul; ++nd) ids.push_back((int) nd);
            }
        }
        std::fclose(nf);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (int nd : ids) {
        NumaNodeMem m{};
        m.node = nd;
        char path[160] = {};
        std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", nd);
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256] = {};
            uint64_t file_p = 0, srecl = 0, shmem_b = 0, unev_b = 0;
            while (std::fgets(line, (int) sizeof(line), f)) {
                unsigned long long kb = 0;
                const char* colon = std::strchr(line, ':');
                if (colon == nullptr) continue;
                if (std::strstr(line, " MemTotal:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    m.total_bytes = (uint64_t) kb << 10;
                else if (std::strstr(line, " MemFree:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    m.free_bytes = (uint64_t) kb << 10;
                else if (std::strstr(line, " FilePages:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    file_p = (uint64_t) kb << 10;
                else if (std::strstr(line, " SReclaimable:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    srecl = (uint64_t) kb << 10;
                else if (std::strstr(line, " Shmem:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    shmem_b = (uint64_t) kb << 10;
                else if (std::strstr(line, " Unevictable:") && std::sscanf(colon + 1, "%llu", &kb) == 1)
                    unev_b = (uint64_t) kb << 10;
            }
            std::fclose(f);
            const uint64_t non_recl = shmem_b + unev_b;
            const uint64_t recl_file = file_p > non_recl ? (file_p - non_recl) : 0ull;
            const uint64_t est = m.free_bytes + recl_file + srecl;
            m.avail_bytes = m.total_bytes > 0 ? std::min(m.total_bytes, est) : est;
        }
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/node/node%d/hugepages/hugepages-1048576kB/free_hugepages", nd);
        if (std::FILE* hf = std::fopen(path, "r")) {
            unsigned long long n1g = 0;
            if (std::fscanf(hf, "%llu", &n1g) == 1) m.free_huge1g = (uint64_t) n1g;
            std::fclose(hf);
        }
        out.push_back(m);
    }
#endif
    return out;
}

/// One contiguous sub-range mbind slice produced by water-fill asymmetric NUMA equalization.
struct NumaPlanSlice {
    size_t off = 0;
    size_t len = 0;
    unsigned long mask[4] = {0, 0, 0, 0};
    int mode = 3;      // 2 = MPOL_BIND (single node), 3 = MPOL_INTERLEAVE (multi-node)
    int n_nodes = 0;
};

/// Compute headroom-equalizing mbind slices across a single contiguous [0, map_len) VMA on asymmetric or symmetric
/// multi-socket NUMA systems (e.g., 128 GiB Node 0 / 192 GiB Node 1 -> binds excess 64 GiB to Node 1, interleaves
/// the rest 50/50 so both sockets keep equal post-load free RAM). Pure algorithm (zero syscalls).
inline std::vector<NumaPlanSlice> plan_asymmetric_numa(const std::vector<NumaNodeMem>& nodes,
                                                       size_t map_len, size_t align, bool huge1g = false) {
    std::vector<NumaPlanSlice> plan;
    if (map_len == 0 || nodes.empty()) return plan;
    const size_t al = align == 0 ? (size_t) 4096 : align;

    struct Cand {
        int node;
        uint64_t cap;
    };
    std::vector<Cand> active;
    active.reserve(nodes.size());
    for (const NumaNodeMem& nm : nodes) {
        if (nm.node < 0 || nm.node >= 256) continue;
        const uint64_t c = huge1g ? (nm.free_huge1g << 30) : nm.avail_bytes;
        if (c > 0) active.push_back({nm.node, c});
    }
    if (active.empty()) {
        for (const NumaNodeMem& nm : nodes) {
            if (nm.node >= 0 && nm.node < 256) active.push_back({nm.node, 1ull});
        }
    }
    if (active.empty()) return plan;

    auto make_slice = [&](size_t off, size_t len, size_t count) -> NumaPlanSlice {
        NumaPlanSlice sl{};
        sl.off = off;
        sl.len = len;
        sl.n_nodes = (int) count;
        sl.mode = (count <= 1) ? 2 /* MPOL_BIND */ : 3 /* MPOL_INTERLEAVE */;
        for (size_t i = 0; i < count; ++i) {
            const int nd = active[i].node;
            sl.mask[nd / 64] |= 1ul << (nd % 64);
        }
        return sl;
    };

    if (active.size() == 1) {
        plan.push_back(make_slice(0, map_len, 1));
        return plan;
    }

    std::sort(active.begin(), active.end(), [](const Cand& a, const Cand& b) {
        return a.cap != b.cap ? (a.cap > b.cap) : (a.node < b.node);
    });
    const uint64_t max_c = active.front().cap;
    const uint64_t min_c = active.back().cap;
    // Within 5% on normal RAM -> symmetric interleave across all nodes (1 single slice).
    if (!huge1g && max_c <= min_c + (min_c / 20ull)) {
        plan.push_back(make_slice(0, map_len, active.size()));
        return plan;
    }

    size_t pos = 0;
    size_t rem = map_len;
    for (size_t k = 1; k < active.size() && rem > 0; ++k) {
        if (active[k - 1].cap <= active[k].cap) continue;
        const uint64_t delta_each = active[k - 1].cap - active[k].cap;
        const uint64_t span = (delta_each > (std::numeric_limits<uint64_t>::max() / (uint64_t) k))
                                  ? std::numeric_limits<uint64_t>::max()
                                  : delta_each * (uint64_t) k;
        size_t take = (span >= (uint64_t) rem) ? rem : (size_t) span;
        if (take < rem) take = (take / al) * al;
        if (take == 0) continue;
        plan.push_back(make_slice(pos, take, k));
        pos += take;
        rem -= take;
    }
    if (rem > 0) {
        plan.push_back(make_slice(pos, rem, active.size()));
    }
    return plan;
}

/// The calling thread, or `t`, on logical CPU `cpu` (Windows: the first 64 CPUs, processor group 0).
inline void pin_self(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof set, &set);
#endif
}
inline void pin_thread(std::thread& t, int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) SetThreadAffinityMask((HANDLE) t.native_handle(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
#endif
}

/// A physical core: the logical CPUs of it this process may run on (the first one first), and its efficiency class
/// (Windows' EfficiencyClass - higher is faster; Linux: 1 for a hybrid Intel CPU's performance cores, 0 otherwise).
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};

#if defined(_WIN32)
/// Each NUMA node's physical cores (their logical CPUs the process's affinity allows), processor group 0 - Windows'
/// answer to /sys/devices/system/node; empty if the OS does not say.
inline std::vector<std::vector<Core>> node_core_threads() {
    std::vector<std::vector<Core>> nodes;
    auto query = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        buf.resize(len);
        return len > 0 && GetLogicalProcessorInformationEx(rel, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len);
    };
    std::vector<uint8_t> nb, cb;
    if (!query(RelationNumaNode, nb) || !query(RelationProcessorCore, cb)) return nodes;
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const KAFFINITY allowed = GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0
                                  ? (KAFFINITY) proc_mask : ~(KAFFINITY) 0;
    std::vector<KAFFINITY> masks;
    for (size_t o = 0; o < nb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (nb.data() + o);
        if (e->NumaNode.GroupMask.Group == 0) masks.push_back(e->NumaNode.GroupMask.Mask);
        o += e->Size;
    }
    nodes.resize(masks.size());
    for (size_t o = 0; o < cb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (cb.data() + o);
        if (e->Processor.GroupCount > 0 && e->Processor.GroupMask[0].Group == 0) {
            const KAFFINITY m = e->Processor.GroupMask[0].Mask & allowed;
            Core c;
            c.eff = (int) e->Processor.EfficiencyClass;
            for (int b = 0; b < 64; ++b)
                if ((m >> b) & 1) c.cpus.push_back(b);
            for (size_t n = 0; n < masks.size() && !c.cpus.empty(); ++n)
                if ((masks[n] >> c.cpus[0]) & 1) nodes[n].push_back(c);
        }
        o += e->Size;
    }
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const std::vector<Core>& v) { return v.empty(); }),
                nodes.end());
    for (auto& v : nodes)
        std::sort(v.begin(), v.end(), [](const Core& a, const Core& b) { return a.cpus[0] < b.cpus[0]; });
    return nodes;
}
/// Each NUMA node's physical cores as the first logical CPU of each (smt: every logical CPU of a core), the shape the
/// engine's thread placement takes.
inline std::vector<std::vector<int>> node_cores(bool smt = false) {
    std::vector<std::vector<int>> out;
    for (const auto& node : node_core_threads()) {
        std::vector<int> v;
        for (const Core& c : node) {
            if (smt) v.insert(v.end(), c.cpus.begin(), c.cpus.end());
            else v.push_back(c.cpus[0]);
        }
        out.push_back(std::move(v));
    }
    return out;
}
/// The RAM this process can still get (~0: not known).
inline uint64_t ram_avail() {
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s) ? (uint64_t) s.ullAvailPhys : ~uint64_t{0};
}
#endif

/// Windows' commit (RAM + page file, what every private allocation is charged to - on an integrated GPU the GPU's
/// own allocations too): the limit, what this process can still commit, the RAM; all ~0 where there is no such limit
/// (Linux overcommits; its RAM is ram_avail's business).
struct Commit {
    uint64_t limit = ~uint64_t{0}, avail = ~uint64_t{0}, ram = ~uint64_t{0};
};
inline Commit commit() {
    Commit c;
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) {
        c.limit = (uint64_t) s.ullTotalPageFile;
        // (+ what a page file Windows manages may still grow by)
        c.avail = (uint64_t) s.ullAvailPageFile + strata::platform::commit_growth((uint64_t) s.ullTotalPhys);
        c.ram = (uint64_t) s.ullTotalPhys;
    }
#endif
    return c;
}

}  // namespace strata::ds4::os
