#pragma once
// ngram_table_sm120.cuh — brings an n-gram table from its file into pinned memory quickly, and can deliver single rows from the first moment on.
//
//   PinnedTable t;
//   t.start(path, data_start, table_bytes, row_bytes, /*threads*/ 8);          // returns at once
//   server.start(t.reader(), t.row_count(), row_bytes, max_rows);              // RowServer (ngram_fetch_sm120.cuh) answers steps meanwhile
//   if (t.ready()) use the graph with launch_fetch(..., FetchArgs::table = t.rows(), table_rows = t.row_count());  else the graph with launch_post() + kStaged
//   Before a token is shown: server.may_release(position), see WITH THE HOST THREAD in ngram_fetch_sm120.cuh. A row that cannot be read ends up there.
//   t.error()  after ready() stayed false: what went wrong. The host-thread graph then stays the way to go; it needs no pinned table.
//
// WHY LIKE THIS. Memory that is already filled and lies in large pages can be pinned quickly: 20 GB took 1.0 s and 0.4 s on two machines (2.1 s and 1.3 s
// with 4 KB pages), while cudaHostAlloc of 41 GB took 32 s on the first of them. Pinning from several threads at once was slower.
// So: large pages, fill them with several threads, then one cudaHostRegister in the background. Do not count on the speed: on a third machine, with
// little free memory, 41 GB needed 99 s to read and 16 s to pin. That is why steps can be served from the first moment on.
// Only the request for large pages, the page-aligned allocation and the release of the file cache are specific to Linux. Everywhere else ordinary aligned
// memory and standard C++ file reads do the same work; that path compiles, but it has not been run on Windows, and Windows may limit how much can be pinned.

#include "ngram_fetch_sm120.cuh"
#include "sm120_common.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::cuda::sm120_v3::ngram {

class PinnedTable {
  public:
    static constexpr std::size_t kChunk = static_cast<std::size_t>(16) << 20;
    PinnedTable() = default;
    PinnedTable(const PinnedTable&) = delete;
    PinnedTable& operator=(const PinnedTable&) = delete;
    ~PinnedTable() { stop(); }

    // data_start: where row 0 lies in the file. pin = false: load only, for tests and for machines that must not pin.
    cudaError_t start(const std::string& path, std::size_t data_start, std::size_t bytes, int row_bytes, int threads, int device = 0, bool pin = true) {
        path_ = path;
        start_ = data_start;
        bytes_ = bytes;
        row_bytes_ = row_bytes;
        single_.open(path, std::ios::binary);
        if (!single_ || threads < 1 || row_bytes < 1) return cudaErrorInvalidValue;
        room_ = (bytes + kAlign - 1) / kAlign * kAlign;
        if (!allocate()) return cudaErrorMemoryAllocation;
        chunks_ = std::vector<std::atomic<bool>>((bytes + kChunk - 1) / kChunk);
        for (auto& c : chunks_) c.store(false);
        halt_.store(false);
        worker_ = std::thread([this, threads, device, pin] {
            std::atomic<std::size_t> next{0};
            std::vector<std::thread> pool;
            for (int i = 0; i < threads; ++i) pool.emplace_back([this, &next] { load(next); });
            for (auto& t : pool) t.join();
            if (halt_.load() || error_.load() != 0) return;
            loaded_.store(true);
            if (!pin) return;
            int e = static_cast<int>(cudaSetDevice(device));
            if (e == 0) e = static_cast<int>(cudaHostRegister(base_, room_, cudaHostRegisterMapped));
            void* seen = nullptr;
            if (e == 0) {
                registered_ = true;
                e = static_cast<int>(cudaHostGetDevicePointer(&seen, base_, 0));
            }
            if (e != 0) {
                error_.store(e);
                return;
            }
            device_rows_ = static_cast<const std::uint8_t*>(seen);
            ready_.store(true, std::memory_order_release);
        });
        return cudaSuccess;
    }
    bool loaded() const { return loaded_.load(); }                       // every row comes from memory
    bool ready() const { return ready_.load(std::memory_order_acquire); }  // pinned: the GPU may read rows()
    const std::uint8_t* rows() const { return device_rows_; }            // device address of row 0
    std::uint64_t row_count() const { return row_bytes_ > 0 ? bytes_ / static_cast<std::size_t>(row_bytes_) : 0; }
    cudaError_t error() const { return static_cast<cudaError_t>(error_.load()); }
    RowReader reader() {
        return [this](std::uint64_t row, std::uint8_t* to) { return copy_row(row, to); };
    }
    // For one host thread at a time. From memory if that part of the file has arrived, else from the file.
    bool copy_row(std::uint64_t row, std::uint8_t* to) {
        if (row >= row_count()) return false;
        const std::size_t at = static_cast<std::size_t>(row) * static_cast<std::size_t>(row_bytes_), n = static_cast<std::size_t>(row_bytes_);
        if (chunks_[at / kChunk].load(std::memory_order_acquire) && chunks_[(at + n - 1) / kChunk].load(std::memory_order_acquire)) {
            std::memcpy(to, base_ + at, n);
            return true;
        }
        single_.clear();
        single_.seekg(static_cast<std::streamoff>(start_ + at));
        single_.read(reinterpret_cast<char*>(to), static_cast<std::streamsize>(n));
        return static_cast<std::size_t>(single_.gcount()) == n;
    }
    // Neither a graph that reads rows() nor a RowServer that uses reader() may be running.
    void stop() {
        halt_.store(true);
        if (worker_.joinable()) worker_.join();
        if (registered_) cudaHostUnregister(base_);
        registered_ = false;
        ready_.store(false);
        loaded_.store(false);
        error_.store(0);
        release();
        if (single_.is_open()) single_.close();
    }

  private:
    static constexpr std::size_t kAlign = static_cast<std::size_t>(2) << 20;  // a large page
#if defined(__linux__)
    bool allocate() {
        mapped_ = room_ + kAlign;
        void* p = mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        map_ = p;
        base_ = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
        madvise(base_, room_, MADV_HUGEPAGE);  // only a request: without it everything works, the pinning takes longer
        return true;
    }
    void release() {
        if (map_) munmap(map_, mapped_);
        map_ = nullptr;
        base_ = nullptr;
    }
    void load(std::atomic<std::size_t>& next) {
        const int fd = open(path_.c_str(), O_RDONLY);
        if (fd < 0) error_.store(static_cast<int>(cudaErrorOperatingSystem));
        for (std::size_t c; fd >= 0 && !halt_.load() && error_.load() == 0 && (c = next.fetch_add(1)) < chunks_.size();) {
            const std::size_t at = c * kChunk, n = bytes_ - at < kChunk ? bytes_ - at : kChunk;
            for (std::size_t done = 0; done < n;) {
                const ssize_t got = pread(fd, base_ + at + done, n - done, static_cast<off_t>(start_ + at + done));
                if (got <= 0) {
                    error_.store(static_cast<int>(cudaErrorOperatingSystem));
                    break;
                }
                done += static_cast<std::size_t>(got);
            }
            if (error_.load() != 0) break;
            chunks_[c].store(true, std::memory_order_release);
            posix_fadvise(fd, static_cast<off_t>(start_ + at), static_cast<off_t>(n), POSIX_FADV_DONTNEED);  // or the table would lie in memory twice
        }
        if (fd >= 0) close(fd);
    }
#else
    bool allocate() {
        map_ = std::malloc(room_ + kAlign);
        base_ = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(map_) + kAlign - 1) / kAlign * kAlign);
        return map_ != nullptr;
    }
    void release() {
        std::free(map_);
        map_ = nullptr;
        base_ = nullptr;
    }
    void load(std::atomic<std::size_t>& next) {
        std::ifstream in(path_, std::ios::binary);
        for (std::size_t c; !halt_.load() && error_.load() == 0 && (c = next.fetch_add(1)) < chunks_.size();) {
            const std::size_t at = c * kChunk, n = bytes_ - at < kChunk ? bytes_ - at : kChunk;
            in.seekg(static_cast<std::streamoff>(start_ + at));
            in.read(reinterpret_cast<char*>(base_ + at), static_cast<std::streamsize>(n));
            if (static_cast<std::size_t>(in.gcount()) != n) {
                error_.store(static_cast<int>(cudaErrorOperatingSystem));
                break;
            }
            chunks_[c].store(true, std::memory_order_release);
        }
    }
#endif
    std::string path_;
    std::size_t start_ = 0, bytes_ = 0, room_ = 0;
    int row_bytes_ = 0;
    void* map_ = nullptr;
#if defined(__linux__)
    std::size_t mapped_ = 0;
#endif
    std::uint8_t* base_ = nullptr;
    const std::uint8_t* device_rows_ = nullptr;
    std::ifstream single_;
    std::vector<std::atomic<bool>> chunks_;
    std::atomic<bool> halt_{false}, loaded_{false}, ready_{false};
    std::atomic<int> error_{0};
    bool registered_ = false;
    std::thread worker_;
};

}  // namespace strata::cuda::sm120_v3::ngram
