// src/hy4flash_gguf/engram_io.cpp - deterministic async Engram SSD prefetcher (Windows
// FILE_FLAG_OVERLAPPED + IOCP, Linux pread), 4 KiB page coalescing, bounded clock row cache,
// layer-priority scheduling (1 -> 11 -> 21 -> 31), and strict Hy4.1 Shard-2 SHA-256 lock.
#include "strata/hy4flash_gguf/engram_io.hpp"
#include "strata/hy4flash_gguf/engram_prefetch_v2.hpp"

#include "strata/hy4flash_gguf/host_memory.hpp"
#include "strata/hy4flash_gguf/ssd_store.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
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
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash {
namespace {

// ------------------------------------------------------------------ FIPS 180-4 SHA-256 (cleanroom, zero deps)
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t bits = 0;
    uint8_t buf[64]{};
    std::size_t fill = 0;

    static inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) blk[4 * i] << 24) | ((uint32_t) blk[4 * i + 1] << 16) |
                   ((uint32_t) blk[4 * i + 2] << 8) | (uint32_t) blk[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, std::size_t n) {
        bits += (uint64_t) n * 8ull;
        if (fill > 0) {
            const std::size_t take = std::min(n, 64 - fill);
            std::memcpy(buf + fill, data, take);
            fill += take;
            data += take;
            n -= take;
            if (fill == 64) { compress(buf); fill = 0; }
        }
        while (n >= 64) { compress(data); data += 64; n -= 64; }
        if (n > 0) { std::memcpy(buf, data, n); fill = n; }
    }

    std::string hex() {
        uint8_t pad[64]{};
        pad[0] = 0x80;
        const std::size_t pad_len = (fill < 56) ? (56 - fill) : (120 - fill);
        uint8_t len_be[8];
        const uint64_t total_bits = bits;
        for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t) ((total_bits >> (56 - 8 * i)) & 0xffu);
        update(pad, pad_len);
        update(len_be, 8);
        static const char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                out[8 * i + j] = kHex[(h[i] >> (28 - 4 * j)) & 0xfu];
        return out;
    }
};

// ARCH-2: Global telemetry accumulators for the sharded RAM-aware RowClockCacheV2.
std::atomic<std::size_t> g_engram_v2_cap_rows{0};
std::atomic<uint64_t> g_engram_v2_hits{0};
std::atomic<uint64_t> g_engram_v2_misses{0};
std::atomic<uint64_t> g_engram_v2_evictions{0};

constexpr uint64_t kPageBytes = 4096ULL;
// P3 / D3: Raise Windows overlapped I/O queue depth 64 -> 256 for high-IOPS NVMe Engram prefetch.
constexpr int kMaxOverlappedInflight = 256;

struct PageRun {
    uint64_t page_off = 0;
    uint32_t byte_len = 0;
};

struct RowDest {
    uint64_t row_id = 0;
    uint64_t file_off = 0;
    std::size_t dst_index = 0;
};

/// Build sorted, coalesced 4 KiB page reads for all missed rows (merging adjacent pages up to 64 KiB).
void build_coalesced_pages(const std::vector<RowDest>& misses, uint32_t row_bytes, std::vector<PageRun>& runs) {
    runs.clear();
    if (misses.empty()) return;
    std::vector<uint64_t> pages;
    pages.reserve(misses.size() * 2);
    for (const RowDest& m : misses) {
        const uint64_t p0 = (m.file_off / kPageBytes) * kPageBytes;
        const uint64_t p1 = ((m.file_off + row_bytes - 1) / kPageBytes) * kPageBytes;
        pages.push_back(p0);
        if (p1 != p0) pages.push_back(p1);
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    for (uint64_t p : pages) {
        if (!runs.empty() && p == runs.back().page_off + runs.back().byte_len &&
            runs.back().byte_len + kPageBytes <= 65536u) {
            runs.back().byte_len += (uint32_t) kPageBytes;
        } else {
            runs.push_back({p, (uint32_t) kPageBytes});
        }
    }
}

#ifdef _WIN32
bool read_runs_win_overlapped(HANDLE hFile, HANDLE hIocp, const std::vector<PageRun>& runs,
                              std::vector<uint8_t>& flat_buf, std::vector<std::size_t>& run_offs,
                              bool skip_iocp_on_sync, std::string& err) {
    run_offs.resize(runs.size());
    if (runs.empty()) {
        flat_buf.clear();
        return true;
    }
    std::size_t total_bytes = 0;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        run_offs[i] = total_bytes;
        total_bytes += runs[i].byte_len;
    }
    flat_buf.resize(total_bytes);

    struct Slot {
        OVERLAPPED ov{};
        std::size_t run_idx = 0;
        bool active = false;
    };
    static_assert(offsetof(Slot, ov) == 0, "Slot::ov must be at offset 0 for OVERLAPPED* cast");
    const std::size_t max_live = std::min<std::size_t>(runs.size(), kMaxOverlappedInflight);
    std::vector<Slot> slots(max_live);
    std::size_t next_submit = 0, inflight = 0;
    bool failed = false;

    auto cancel_active = [&]() {
        for (auto& sl : slots) {
            if (sl.active) {
                (void) CancelIoEx(hFile, &sl.ov);
            }
        }
    };
    auto record_error = [&](std::string msg) {
        if (!failed) {
            failed = true;
            err = std::move(msg);
            cancel_active();
        }
    };

    auto submit_one = [&](std::size_t slot_id) -> bool {
        while (!failed && next_submit < runs.size()) {
            const std::size_t ri = next_submit++;
            uint8_t* dst = flat_buf.data() + run_offs[ri];
            Slot& s = slots[slot_id];
            std::memset(&s.ov, 0, sizeof(s.ov));
            s.ov.Offset = (DWORD) (runs[ri].page_off & 0xffffffffull);
            s.ov.OffsetHigh = (DWORD) (runs[ri].page_off >> 32);
            s.run_idx = ri;
            s.active = true;
            DWORD got = 0;
            const BOOL ok = ReadFile(hFile, dst, runs[ri].byte_len, &got, &s.ov);
            if (ok) {
                if (skip_iocp_on_sync) {
                    if (got < runs[ri].byte_len)
                        std::memset(dst + got, 0, runs[ri].byte_len - got);
                    s.active = false;
                    continue;
                }
                ++inflight;
                return true;
            }
            const DWORD gle = GetLastError();
            if (gle == ERROR_IO_PENDING) {
                ++inflight;
                return true;
            }
            s.active = false;
            if (gle == ERROR_HANDLE_EOF) {
                std::memset(dst, 0, runs[ri].byte_len);
                continue;
            }
            record_error("EngramRows(Win overlapped): ReadFile failed (err=" + std::to_string(gle) + ")");
            return false;
        }
        return !failed;
    };

    for (std::size_t s = 0; s < max_live && !failed; ++s) {
        if (!submit_one(s)) break;
    }

    OVERLAPPED_ENTRY entries[64];
    while (inflight > 0) {
        ULONG removed = 0;
        if (!GetQueuedCompletionStatusEx(hIocp, entries, 64, &removed, INFINITE, FALSE)) {
            const DWORD gle = GetLastError();
            record_error("EngramRows(Win IOCP): GetQueuedCompletionStatusEx failed (err=" + std::to_string(gle) + ")");
            // hFile uses FILE_SKIP_SET_EVENT_ON_HANDLE with ov.hEvent == nullptr, so never pass bWait=TRUE.
            for (auto& sl : slots) {
                if (sl.active) {
                    DWORD dummy = 0;
                    while (!GetOverlappedResult(hFile, &sl.ov, &dummy, FALSE) &&
                           GetLastError() == ERROR_IO_INCOMPLETE) {
                        Sleep(1);
                    }
                    sl.active = false;
                    if (inflight > 0) --inflight;
                }
            }
            break;
        }
        for (ULONG k = 0; k < removed; ++k) {
            if (entries[k].lpOverlapped == nullptr) continue;
            const auto* slot_ptr = reinterpret_cast<const Slot*>(entries[k].lpOverlapped);
            if (slot_ptr < slots.data() || slot_ptr >= slots.data() + slots.size()) continue;
            const std::size_t sid = (std::size_t) (slot_ptr - slots.data());
            const std::size_t ri = slots[sid].run_idx;
            slots[sid].active = false;
            if (inflight > 0) --inflight;
            DWORD got = 0;
            const BOOL entry_ok = GetOverlappedResult(hFile, entries[k].lpOverlapped, &got, FALSE);
            if (!entry_ok) {
                const DWORD io_err = GetLastError();
                if (io_err == ERROR_HANDLE_EOF) {
                    if (!failed) {
                        const DWORD transferred = (got < runs[ri].byte_len) ? got : runs[ri].byte_len;
                        if (transferred < runs[ri].byte_len) {
                            std::memset(flat_buf.data() + run_offs[ri] + transferred, 0,
                                        runs[ri].byte_len - transferred);
                        }
                    }
                } else {
                    record_error("EngramRows(Win IOCP): overlapped read failed (err=" + std::to_string(io_err) + ")");
                }
            } else if (!failed) {
                const DWORD transferred = (got < runs[ri].byte_len) ? got : runs[ri].byte_len;
                if (transferred < runs[ri].byte_len) {
                    // Tail page at EOF is zero-padded safely.
                    std::memset(flat_buf.data() + run_offs[ri] + transferred, 0,
                                runs[ri].byte_len - transferred);
                }
            }
            if (!failed && next_submit < runs.size()) {
                (void) submit_one(sid);
            }
        }
    }
    return !failed;
}
#else
// P3 / D3: Persistent multi-thread POSIX pread pool (16-32 concurrent NVMe reads instead of QD=1 loop!).
struct PosixPreadPool {
    int n_threads = 0;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t epoch = 0;
    int active_fd = -1;
    const std::vector<PageRun>* active_runs = nullptr;
    std::vector<std::vector<uint8_t>>* active_bufs = nullptr;
    std::atomic<std::size_t> next_run{0};
    std::atomic<int> first_errno{0};
    int remaining = 0;

    PosixPreadPool() {
        const char* env = std::getenv("STRATA_HY4_FLASH_ENGRAM_IO_THREADS");
        int want = env ? std::atoi(env) : 16;
        if (want < 1) want = 1;
        if (want > 32) want = 32;
        n_threads = want;
        if (n_threads > 1) {
            workers.reserve((std::size_t) n_threads);
            for (int t = 0; t < n_threads; ++t) {
                workers.emplace_back([this] { loop(); });
            }
        }
    }

    ~PosixPreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++epoch;
        }
        cv_go.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    static bool read_one(int fd, const PageRun& run, std::vector<uint8_t>& buf, int& err_out) {
        buf.resize(run.byte_len);
        std::size_t done = 0;
        while (done < run.byte_len) {
            const ssize_t n = ::pread(fd, buf.data() + done, run.byte_len - done,
                                      (off_t) (run.page_off + done));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) {
                err_out = errno;
                return false;
            }
            if (n == 0) {
                std::memset(buf.data() + done, 0, run.byte_len - done);
                break;
            }
            done += (std::size_t) n;
        }
        return true;
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            int fd = -1;
            const std::vector<PageRun>* runs = nullptr;
            std::vector<std::vector<uint8_t>>* bufs = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_go.wait(lk, [&] { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
                fd = active_fd;
                runs = active_runs;
                bufs = active_bufs;
            }
            if (runs != nullptr && bufs != nullptr) {
                const std::size_t total = runs->size();
                for (;;) {
                    const std::size_t idx = next_run.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    if (first_errno.load(std::memory_order_relaxed) != 0) break;
                    int eno = 0;
                    if (!read_one(fd, (*runs)[idx], (*bufs)[idx], eno)) {
                        int zero = 0;
                        first_errno.compare_exchange_strong(zero, eno, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--remaining == 0) cv_done.notify_one();
            }
        }
    }

    bool read_all(int fd, const std::vector<PageRun>& runs,
                  std::vector<std::vector<uint8_t>>& bufs, std::string& err) {
        bufs.resize(runs.size());
        if (runs.empty()) return true;
        if (workers.empty() || runs.size() <= 2) {
            for (std::size_t i = 0; i < runs.size(); ++i) {
                int eno = 0;
                if (!read_one(fd, runs[i], bufs[i], eno)) {
                    err = "EngramRows(POSIX pread): read failed (errno=" + std::to_string(eno) + ")";
                    return false;
                }
            }
            return true;
        }
        // Pre-allocate buffers on calling thread so worker threads only issue concurrent pread() syscalls.
        for (std::size_t i = 0; i < runs.size(); ++i) bufs[i].resize(runs[i].byte_len);
        std::unique_lock<std::mutex> lk(mu);
        active_fd = fd;
        active_runs = &runs;
        active_bufs = &bufs;
        next_run.store(0, std::memory_order_relaxed);
        first_errno.store(0, std::memory_order_relaxed);
        remaining = static_cast<int>(workers.size());
        ++epoch;
        cv_go.notify_all();
        cv_done.wait(lk, [&] { return remaining == 0; });
        active_runs = nullptr;
        active_bufs = nullptr;
        const int eno = first_errno.load(std::memory_order_relaxed);
        if (eno != 0) {
            err = "EngramRows(POSIX parallel pread): read failed (errno=" + std::to_string(eno) + ")";
            return false;
        }
        return true;
    }
};

PosixPreadPool& posix_pread_pool() {
    static PosixPreadPool pool;
    return pool;
}

bool read_runs_posix_pread(int fd, const std::vector<PageRun>& runs,
                           std::vector<std::vector<uint8_t>>& bufs, std::string& err) {
    return posix_pread_pool().read_all(fd, runs, bufs, err);
}
#endif

}  // namespace

EngramIo engram_io_mode() {
    static const EngramIo mode = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_ENGRAM_IO")) {
            if (std::strcmp(v, "direct") == 0) return EngramIo::Direct;
            if (std::strcmp(v, "mmap") == 0) return EngramIo::Mmap;
            if (std::strcmp(v, "async") == 0 || std::strcmp(v, "ssd") == 0) return EngramIo::AsyncSsd;
        }
        // When the host has ample RAM (>= 80 GiB), mmap hits the OS page cache directly
        // (~2.3 ms/tok vs ~9.5 ms/tok for synchronous IOCP AsyncSsd in async decode).
        uint64_t total_ram = 0;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) total_ram = (uint64_t) ms.ullTotalPhys;
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page_sz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_sz > 0) total_ram = (uint64_t) pages * (uint64_t) page_sz;
#endif
        if (total_ram >= (uint64_t(80) << 30)) return EngramIo::Mmap;
        // Otherwise prefer overlapped AsyncSsd: avoids page-cache thrash on smaller-RAM hosts
        // and overlaps cold SSD preads across layers 1->11->21->31 without stalling decode.
        return EngramIo::AsyncSsd;
    }();
    return mode;
}

bool verify_engram_shard2(const std::string& path, bool full_sha256, std::string& err) {
    if (const char* e = std::getenv("STRATA_HY4_FLASH_VERIFY_SHARD2")) {
        if (std::atoi(e) != 0) full_sha256 = true;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "verify_engram_shard2: cannot open " + path;
        return false;
    }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const uint64_t file_size = (uint64_t) _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    const uint64_t file_size = (uint64_t) ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    if (file_size < 192) {
        std::fclose(f);
        err = "verify_engram_shard2: file too small (" + std::to_string(file_size) + " B)";
        return false;
    }
    uint8_t hdr[192]{};
    if (std::fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || std::memcmp(hdr, "GGUF", 4) != 0) {
        std::fclose(f);
        err = "verify_engram_shard2: invalid GGUF magic in " + path;
        return false;
    }
    // Check non-zero payload samples (catches sparse zero placeholders immediately).
    if (file_size >= 4096) {
        uint8_t probe[4096]{};
        bool any_nonzero = false;
        const uint64_t offsets[3] = {192, file_size / 2, file_size - 4096};
        for (uint64_t off : offsets) {
#ifdef _WIN32
            _fseeki64(f, (long long) off, SEEK_SET);
#else
            fseeko(f, (off_t) off, SEEK_SET);
#endif
            const std::size_t got = std::fread(probe, 1, sizeof(probe), f);
            for (std::size_t i = 0; i < got; ++i)
                if (probe[i] != 0) { any_nonzero = true; break; }
        }
        if (!any_nonzero) {
            std::fclose(f);
            err = "verify_engram_shard2: payload appears all-zero (sparse placeholder) in " + path;
            return false;
        }
    }

    if (full_sha256) {
#ifdef _WIN32
        _fseeki64(f, 0, SEEK_SET);
#else
        fseeko(f, 0, SEEK_SET);
#endif
        Sha256 sha;
        std::vector<uint8_t> buf(4u << 20);
        for (;;) {
            const std::size_t n = std::fread(buf.data(), 1, buf.size(), f);
            if (n == 0) break;
            sha.update(buf.data(), n);
        }
        const std::string digest = sha.hex();
        std::fclose(f);
        if (digest == kHy40Shard2Sha256) {
            err = "verify_engram_shard2: REJECTED Hy4.0 Shard-2 (" + digest +
                  ") — byte length matches Hy4.1 but Engram weights are incompatible! Download Hy4.1 Shard-2 (" +
                  std::string(kHy41Shard2Sha256) + ")";
            return false;
        }
        if (file_size == kHy41Shard2Bytes && digest != kHy41Shard2Sha256) {
            err = "verify_engram_shard2: SHA-256 mismatch for " + path + " (got " + digest + ", expected " +
                  std::string(kHy41Shard2Sha256) + ")";
            return false;
        }
        std::fprintf(stderr, "HY4_FLASH_ENGRAM_SHA256 verified OK (%s)\n", digest.c_str());
        return true;
    }

    std::fclose(f);
    return true;
}

struct EngramRows::Impl {
    // Legacy Direct PleReader path
    ngram::PleReader reader;
    bool use_ple = false;

    // AsyncSsd deterministic prefetcher state
    bool async_open = false;
    std::string path;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    std::vector<uint32_t> ids32;

    RowClockCacheV2 row_cache;

    // Plan 3 S7: optional shared DirectIoQueue from SsdExpertStore (avoids 2 readers fighting on 1 NVMe).
    std::atomic<DirectIoQueue*> shared_io{nullptr};
    DirectIoFile shared_file;
    std::mutex shared_file_mu;

#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hIocp = nullptr;
    bool skip_iocp_on_sync = false;
    std::vector<uint8_t> io_scratch;
    std::vector<std::size_t> run_offs;
#else
    int fd = -1;
#endif

    struct Ticket {
        int slot = 0;
        uint64_t gen = 0;
        std::vector<int64_t> ids;
        uint8_t* out = nullptr;
        std::function<void(const uint8_t*)> on_ready;
        volatile uint32_t* ready_flag = nullptr;
        volatile uint32_t* error_flag = nullptr;
        uint32_t ready_epoch = 0;
        bool in_worker = false;
        bool done = true;
        bool ok = true;
        std::string err;
    };

    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::array<Ticket, kMaxPrioritySlots> slots{};
    std::deque<int> queue;  // priority-ordered slot indices
    std::atomic<uint64_t> generation{1};
    bool worker_busy = false;
    bool quit = false;
    std::thread worker;

    void close_handles() {
#ifdef _WIN32
        if (hIocp != nullptr) { CloseHandle(hIocp); hIocp = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            queue.clear();
        }
        cv_work.notify_all();
        if (worker.joinable()) worker.join();
        close_handles();
        async_open = false;
    }

    bool execute_gather(const int64_t* ids, std::size_t n, uint8_t* out, uint64_t expected_gen, std::string& err) {
        if (n == 0) return true;
        std::vector<RowDest> misses;
        misses.reserve(n);
        {
            for (std::size_t i = 0; i < n; ++i) {
                const int64_t id = ids[i];
                uint8_t* dst = out + i * row_bytes;
                if (id < 0 || (uint64_t) id >= n_rows) {
                    std::memset(dst, 0, row_bytes);
                    continue;
                }
                if (row_cache.lookup_copy((uint64_t) id, dst)) {
                    g_engram_v2_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    g_engram_v2_misses.fetch_add(1, std::memory_order_relaxed);
                    misses.push_back({(uint64_t) id, table_offset + (uint64_t) id * row_bytes, i});
                }
            }
        }
        if (misses.empty()) return true;
        if (expected_gen != 0 && generation.load(std::memory_order_acquire) != expected_gen) return true;

        std::vector<PageRun> runs;
        build_coalesced_pages(misses, row_bytes, runs);
        std::vector<std::vector<uint8_t>> bufs;
        DirectIoQueue* sq = shared_io.load(std::memory_order_acquire);
        bool read_via_shared = false;
        if (sq != nullptr && !runs.empty()) {
            bool sf_ok = false;
            {
                std::lock_guard<std::mutex> lk(shared_file_mu);
                if (!shared_file.is_open() && !path.empty()) shared_file.open(path, true);
                sf_ok = shared_file.is_open();
            }
            if (sf_ok) {
                bufs.resize(runs.size());
                std::atomic<int> left{static_cast<int>(runs.size())};
                std::atomic<bool> bad{false};
                std::vector<DirectIoQueue::Job> jobs(runs.size());
                for (std::size_t i = 0; i < runs.size(); ++i) {
                    bufs[i].resize(runs[i].byte_len);
                    jobs[i].file = &shared_file;
                    jobs[i].off = runs[i].page_off;
                    jobs[i].len = runs[i].byte_len;
                    jobs[i].dst = bufs[i].data();
                    jobs[i].exact = true;
                    jobs[i].left = &left;
                    jobs[i].bad = &bad;
                }
                sq->push(jobs.data(), static_cast<int>(jobs.size()), false);
                while (left.load(std::memory_order_acquire) > 0) sq->wait_any(500);
                if (!bad.load(std::memory_order_acquire)) read_via_shared = true;
            }
        }
        bool use_flat = false;
        if (!read_via_shared) {
#ifdef _WIN32
            if (!read_runs_win_overlapped(hFile, hIocp, runs, io_scratch, run_offs, skip_iocp_on_sync, err)) return false;
            use_flat = true;
#else
            if (!read_runs_posix_pread(fd, runs, bufs, err)) return false;
#endif
        }
        if (expected_gen != 0 && generation.load(std::memory_order_acquire) != expected_gen) return true;

        // Scatter coalesced page bytes into destination rows and populate the sharded clock cache.
        const uint64_t ev_before = row_cache.evictions();
        for (const RowDest& m : misses) {
            uint8_t* dst = out + m.dst_index * row_bytes;
            std::size_t copied = 0;
            uint64_t cur_off = m.file_off;
            while (copied < row_bytes) {
                // Binary search run containing cur_off
                auto it = std::upper_bound(
                    runs.begin(), runs.end(), cur_off,
                    [](uint64_t off, const PageRun& r) { return off < r.page_off; });
                if (it == runs.begin()) {
                    err = "EngramRows: internal page coalescing lookup failed";
                    return false;
                }
                --it;
                const std::size_t idx = (std::size_t) (it - runs.begin());
                const uint64_t rel = cur_off - it->page_off;
                const std::size_t avail = (std::size_t) it->byte_len - (std::size_t) rel;
                const std::size_t take = std::min(avail, (std::size_t) row_bytes - copied);
#ifdef _WIN32
                const uint8_t* run_ptr = use_flat ? (io_scratch.data() + run_offs[idx]) : bufs[idx].data();
#else
                (void) use_flat;
                const uint8_t* run_ptr = bufs[idx].data();
#endif
                std::memcpy(dst + copied, run_ptr + rel, take);
                copied += take;
                cur_off += take;
            }
            row_cache.insert(m.row_id, dst);
        }
        const uint64_t ev_after = row_cache.evictions();
        if (ev_after > ev_before) g_engram_v2_evictions.fetch_add(ev_after - ev_before, std::memory_order_relaxed);
        return true;
    }

    void worker_loop() {
        for (;;) {
            int slot_idx = -1;
            uint64_t gen = 0;
            std::vector<int64_t> ids;
            uint8_t* out = nullptr;
            std::function<void(const uint8_t*)> on_ready;
            volatile uint32_t* ready_flag = nullptr;
            volatile uint32_t* error_flag = nullptr;
            uint32_t ready_epoch = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return quit || !queue.empty(); });
                if (quit) return;
                // Always pick the lowest slot index (1 -> 11 -> 21 -> 31 priority order).
                auto best_it = std::min_element(queue.begin(), queue.end());
                slot_idx = *best_it;
                queue.erase(best_it);
                Ticket& tk = slots[(std::size_t) slot_idx];
                gen = tk.gen;
                ids = tk.ids;
                out = tk.out;
                on_ready = std::move(tk.on_ready);
                ready_flag = tk.ready_flag;
                error_flag = tk.error_flag;
                ready_epoch = tk.ready_epoch;
                tk.in_worker = true;
                worker_busy = true;
            }
            std::string e;
            const bool ok = execute_gather(ids.data(), ids.size(), out, gen, e);
            const bool stale = (generation.load(std::memory_order_acquire) != gen);
            if (!stale) {
                if (ok && on_ready) on_ready(out);
                std::atomic_thread_fence(std::memory_order_release);
                if (ok && ready_flag != nullptr) *ready_flag = ready_epoch;
                else if (!ok && error_flag != nullptr) *error_flag = 1u;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                Ticket& tk = slots[(std::size_t) slot_idx];
                tk.in_worker = false;
                if (tk.gen == gen) {
                    tk.ok = ok;
                    tk.err = std::move(e);
                    tk.done = true;
                }
                worker_busy = false;
            }
            cv_done.notify_all();
        }
    }

    ~Impl() { stop_worker(); }
};

EngramRows::EngramRows() : impl_(new Impl) {}
EngramRows::~EngramRows() { delete impl_; }

bool EngramRows::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t row_bytes,
                      std::string& err, bool verify_full_sha256) {
    if (is_open()) return true;
    if (n_rows == 0 || row_bytes == 0) {
        err = "EngramRows: invalid table geometry";
        return false;
    }
    if (!verify_engram_shard2(path, verify_full_sha256, err)) return false;

    const EngramIo mode = engram_io_mode();
    if (mode == EngramIo::Direct) {
        if (n_rows > (uint64_t) std::numeric_limits<uint32_t>::max() || row_bytes > ngram::PAGE) {
            err = "EngramRows(Direct): geometry outside PleReader limits";
            return false;
        }
        const kernels::PleIoOptions io{};
        if (!impl_->reader.open(path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                row_bytes))
            return false;
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->use_ple = true;
        impl_->n_rows = n_rows;
        impl_->row_bytes = row_bytes;
        return true;
    }

    // AsyncSsd: Windows FILE_FLAG_OVERLAPPED + IOCP / Linux pread with 4 KiB page coalescing + clock row cache.
#ifdef _WIN32
    impl_->hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->hFile == INVALID_HANDLE_VALUE) {
        err = "EngramRows: CreateFileA failed on " + path;
        return false;
    }
    impl_->hIocp = CreateIoCompletionPort(impl_->hFile, nullptr, 1, 1);
    if (impl_->hIocp == nullptr) {
        impl_->close_handles();
        err = "EngramRows: CreateIoCompletionPort failed";
        return false;
    }
    const BOOL skip_ok = SetFileCompletionNotificationModes(
        impl_->hFile, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE);
    impl_->skip_iocp_on_sync = (skip_ok != 0);
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd < 0) {
        err = "EngramRows: open failed on " + path;
        return false;
    }
#if defined(POSIX_FADV_RANDOM)
    ::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#endif
    impl_->path = path;
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->row_bytes = row_bytes;
    HostMemory hm{};
    const uint64_t avail_ram = (host_available_memory(hm) && hm.available > 0) ? hm.available : (32ull << 30);
    const EngramRowCachePlan cplan = plan_engram_row_cache(avail_ram, 0ull, row_bytes);
    impl_->row_cache.init(cplan.rows, row_bytes);
    g_engram_v2_cap_rows.store(cplan.rows, std::memory_order_relaxed);
    impl_->quit = false;
    impl_->use_ple = false;
    impl_->async_open = true;
    impl_->worker = std::thread([this] { impl_->worker_loop(); });
    std::fprintf(stderr,
                 "HY4_FLASH_ENGRAM_ASYNC_SSD opened (%s, rows=%llu, row_bytes=%u, cache_v2=%zu rows [%s, %.1f MiB])\n",
                 path.c_str(), (unsigned long long) n_rows, row_bytes, cplan.rows, cplan.tier_label,
                 static_cast<double>(cplan.total_bytes) / (1024.0 * 1024.0));
    return true;
}

bool EngramRows::is_open() const {
    return impl_->use_ple ? impl_->reader.is_open() : impl_->async_open;
}

void EngramRows::close() {
    if (impl_->use_ple) {
        impl_->reader.close();
        impl_->use_ple = false;
    }
    if (impl_->async_open) impl_->stop_worker();
}

bool EngramRows::gather(const int64_t* ids, std::size_t n, uint8_t* out, std::string& err) {
    if (!is_open()) {
        err = "EngramRows: not open";
        return false;
    }
    if (n == 0) return true;
    if (ids == nullptr || out == nullptr) {
        err = "EngramRows: null rows or destination";
        return false;
    }
    if (impl_->use_ple) {
        impl_->ids32.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const int64_t id = ids[i];
            impl_->ids32[i] = id >= 0 && (uint64_t) id < impl_->n_rows ? (uint32_t) id : (uint32_t) impl_->n_rows;
        }
        const ngram::PleReader::Ticket t = impl_->reader.issue(impl_->ids32.data(), n, out);
        return impl_->reader.collect(t, err);
    }
    if (impl_->async_open) drain_worker();
    return impl_->execute_gather(ids, n, out, 0, err);
}

bool EngramRows::prefetch_layer(int slot, const int64_t* ids, std::size_t n, uint8_t* out, std::string& err) {
    return prefetch_layer_signal(slot, ids, n, out, nullptr, nullptr, nullptr, 0u, err);
}

bool EngramRows::prefetch_layer_signal(int slot, const int64_t* ids, std::size_t n, uint8_t* out,
                                       std::function<void(const uint8_t*)> on_ready,
                                       volatile uint32_t* ready_flag, volatile uint32_t* error_flag,
                                       uint32_t ready_epoch, std::string& err) {
    if (!is_open()) {
        err = "EngramRows::prefetch_layer: not open";
        return false;
    }
    if (slot < 0 || slot >= kMaxPrioritySlots) {
        err = "EngramRows::prefetch_layer: invalid slot " + std::to_string(slot);
        return false;
    }
    if (impl_->use_ple) {
        const bool ok = gather(ids, n, out, err);
        if (ok && on_ready) on_ready(out);
        std::atomic_thread_fence(std::memory_order_release);
        if (ok && ready_flag != nullptr) *ready_flag = ready_epoch;
        else if (!ok && error_flag != nullptr) *error_flag = 1u;
        return ok;
    }
    const uint64_t gen = impl_->generation.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        Impl::Ticket& tk = impl_->slots[(std::size_t) slot];
        tk.slot = slot;
        tk.gen = gen;
        tk.ids.assign(ids, ids + n);
        tk.out = out;
        tk.on_ready = std::move(on_ready);
        tk.ready_flag = ready_flag;
        tk.error_flag = error_flag;
        tk.ready_epoch = ready_epoch;
        tk.done = false;
        tk.ok = true;
        tk.err.clear();
        impl_->queue.push_back(slot);
    }
    impl_->cv_work.notify_one();
    return true;
}

bool EngramRows::wait_layer(int slot, std::string& err) {
    if (!is_open() || impl_->use_ple) return true;
    if (slot < 0 || slot >= kMaxPrioritySlots) {
        err = "EngramRows::wait_layer: invalid slot";
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return impl_->slots[(std::size_t) slot].done || impl_->quit; });
    const Impl::Ticket& tk = impl_->slots[(std::size_t) slot];
    if (!tk.ok) {
        err = tk.err;
        return false;
    }
    return true;
}

void EngramRows::cancel_all() {
    if (!impl_->async_open) return;
    impl_->generation.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.clear();
        for (auto& tk : impl_->slots) {
            if (!tk.in_worker) {
                tk.on_ready = nullptr;
                tk.ready_flag = nullptr;
                tk.error_flag = nullptr;
                tk.done = true;
                tk.ok = true;
            }
        }
    }
    impl_->cv_done.notify_all();
}

void EngramRows::drain_worker() {
    if (!impl_->async_open) return;
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return (!impl_->worker_busy && impl_->queue.empty()) || impl_->quit; });
}

void EngramRows::attach_shared_queue(DirectIoQueue* q) {
    if (!impl_) return;
    impl_->shared_io.store(q, std::memory_order_release);
}

const ngram::ReaderStats* EngramRows::stats() const {
    return (impl_->use_ple && impl_->reader.is_open()) ? &impl_->reader.stats() : nullptr;
}

EngramRows::CacheV2Stats EngramRows::global_cache_v2_stats() noexcept {
    return CacheV2Stats{
        g_engram_v2_cap_rows.load(std::memory_order_relaxed),
        g_engram_v2_hits.load(std::memory_order_relaxed),
        g_engram_v2_misses.load(std::memory_order_relaxed),
        g_engram_v2_evictions.load(std::memory_order_relaxed),
    };
}

}  // namespace strata::hy4_flash
