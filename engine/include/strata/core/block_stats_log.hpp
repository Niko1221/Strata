// include/strata/core/block_stats_log.hpp - runtime block access logging for the server indexer (S4).
//
// S4 step 1 (owner plan 2026-12-20, bold-meadow-rudd.md): collects per-request block access events
// (which blocks were loaded/skipped, router choices, attention hits) for the approximating indexer.
// The engines already measure hits/misses via StatsProvider (S3); this module logs them to disk
// for offline scorer training.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// One block access event: a request accessed a block (hit or miss).
struct BlockAccessEvent {
    uint64_t request_id = 0;       // unique per request
    int64_t block_key = 0;         // layer * n_expert + expert (canonical S3 format)
    bool hit = false;              // true: block was resident, false: loaded from SSD/RAM
    uint64_t timestamp_us = 0;     // microseconds since epoch
    int context_pos = 0;           // position in context (token index)
    int request_type = 0;          // 0: decode, 1: prefill, 2: verify
    uint32_t heat = 0;             // BlockStats.heat (uint16 widened) at access time - a scorer feature
};

/// Collects block access events and writes them to a log file for offline training.
/// Not thread-safe: one collector instance belongs to one request thread (the server dispatches single-threaded).
class StatsCollector {
public:
    StatsCollector() = default;
    ~StatsCollector() { flush(); }

    /// Open the log file for appending. Returns false if the file cannot be opened.
    bool open(const std::string& path);

    /// Close the log file and flush pending events.
    void close();

    /// Log a block access event. Events are buffered and flushed periodically or on close().
    void log(const BlockAccessEvent& event);

    /// Flush buffered events to the log file.
    void flush();

    /// Set the flush threshold (number of events before automatic flush). Default: 1000.
    void set_flush_threshold(size_t n) { flush_threshold_ = n; }

    /// Get the number of buffered events.
    size_t buffered_count() const { return buffer_.size(); }

private:
    std::string path_;
    std::vector<BlockAccessEvent> buffer_;
    size_t flush_threshold_ = 1000;
};

}  // namespace strata::core