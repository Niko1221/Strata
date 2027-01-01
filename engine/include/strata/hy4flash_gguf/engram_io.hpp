// Deterministic async Engram SSD prefetcher, 4 KiB page coalescing, clock row cache,
// and strict Hy4.1 Shard-2 SHA-256 identity lock.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::ngram {
struct ReaderStats;
}

namespace strata::hy4_flash {

class DirectIoQueue;

/// Published SHA-256 digests for the 63,360,616,128-byte Engram Shard 2.
/// Hy4.0 and Hy4.1 Shard-2 files have the EXACT same byte length but different payloads;
/// the verifier explicitly rejects Hy4.0 mixups.
inline constexpr const char* kHy41Shard2Sha256 =
    "653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3";
inline constexpr const char* kHy40Shard2Sha256 =
    "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839";
inline constexpr uint64_t kHy41Shard2Bytes = 63360616128ULL;

/// How a step's Engram rows reach the host.
enum class EngramIo {
    Mmap,     ///< through the GGUF mapping (auto-selected only when surplus RAM >= 192 GiB or explicit override).
    Direct,   ///< `strata::ngram::PleReader` O_DIRECT reader.
    AsyncSsd, ///< deterministic async SSD prefetcher (Windows FILE_FLAG_OVERLAPPED + IOCP / Linux pread)
              ///< with 4 KiB page coalescing, clock row cache and layer-priority (1->11->21->31) scheduling.
};

/// Automatic out-of-the-box mode (AsyncSsd by default; auto-promotes to Mmap only if available RAM >= 192 GiB).
/// Optional override via STRATA_HY4_FLASH_ENGRAM_IO=async|direct|mmap.
EngramIo engram_io_mode();

/// Verify Shard-2 identity (fast fingerprint + sparse-file check always; full SHA-256 when `full_sha256` is true
/// or STRATA_HY4_FLASH_VERIFY_SHARD2=1). Rejects Hy4.0 Shard-2 mixups and sparse zero placeholders.
bool verify_engram_shard2(const std::string& path, bool full_sha256, std::string& err);

/// Keep the file, async worker threads, and clock row cache alive across forward passes.
class EngramRows {
public:
    static constexpr int kMaxPrioritySlots = 4;  ///< Hy4.1 Engram layers: 1, 11, 21, 31

    EngramRows();
    ~EngramRows();
    EngramRows(const EngramRows&) = delete;
    EngramRows& operator=(const EngramRows&) = delete;

    /// Open Shard-2 for direct/async SSD reads and verify its identity.
    bool open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t row_bytes,
              std::string& err, bool verify_full_sha256 = false);
    bool is_open() const;
    void close();

    /// Synchronous gather (coalesced 4 KiB pages + clock cache + overlapped/pread).
    bool gather(const int64_t* ids, std::size_t n, uint8_t* out, std::string& err);

    /// Deterministic async prefetch submitted in consumption priority order (slot 0 = layer 1, ..., slot 3 = layer 31).
    /// `out` must remain valid until `wait_layer(slot, err)` returns or `cancel_all()` is called.
    bool prefetch_layer(int slot, const int64_t* ids, std::size_t n, uint8_t* out, std::string& err);

    /// Like prefetch_layer(), plus after raw bytes land in `out`, invokes `on_ready(out)` on the
    /// I/O worker thread (e.g. dequant to pinned mapped memory), issues a release fence, and stores
    /// `*ready_flag = ready_epoch` (or `*error_flag = 1` on I/O failure).
    bool prefetch_layer_signal(int slot, const int64_t* ids, std::size_t n, uint8_t* out,
                               std::function<void(const uint8_t*)> on_ready,
                               volatile uint32_t* ready_flag, volatile uint32_t* error_flag,
                               uint32_t ready_epoch, std::string& err);

    /// Block until the prefetched layer `slot` has completed into its destination buffer.
    bool wait_layer(int slot, std::string& err);

    /// Cancel any in-flight prefetch tickets cleanly (e.g. on speculative draft rewind).
    void cancel_all();

    /// Block until the async I/O worker thread is idle (no queued or executing ticket/callback).
    void drain_worker();

    /// Plan 3 S7: share SsdExpertStore's DirectIoQueue when SSD store is active so Engram
    /// reads and expert misses share one NVMe queue instead of fighting on two readers.
    void attach_shared_queue(DirectIoQueue* q);

    /// The underlying PleReader stats when using Direct mode, or nullptr in AsyncSsd mode.
    const ngram::ReaderStats* stats() const;

    /// ARCH-2 telemetry snapshot of the RAM-aware sharded RowClockCacheV2.
    struct CacheV2Stats {
        std::size_t capacity_rows = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
    };
    static CacheV2Stats global_cache_v2_stats() noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::hy4_flash
