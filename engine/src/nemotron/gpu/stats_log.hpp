// src/nemotron/gpu/stats_log.hpp - W2 S4-CONTOURS (owner plan 2026-12-20, bold-meadow-rudd.md, item (b)):
// runtime block access logging for the server indexer (S4 step 1). Gate: env STRATA_BLOCK_STATS = log path;
// every expert slot hit/miss in GpuForward::Impl::slot_reserve becomes a core::BlockAccessEvent for the
// offline scorer training (s4_scorer_train). Header-only; the collector itself lives in src/core/block_stats_log.cpp.
//
// Threading contract: StatsCollector is NOT thread-safe (block_stats_log.hpp:27) - one collector belongs to
// one request thread. log_reserve is called only from slot_reserve, the host dispatcher path (stage.cu:8),
// which runs single-threaded on the dispatch thread; do not call it from staging workers.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "strata/core/block_stats_log.hpp"

namespace strata::nemotron {

struct BlockStatsLog {
    /// Log path from env STRATA_BLOCK_STATS; empty string = logging disabled (the default).
    static const std::string& path() {
        static const std::string p = [] {
            const char* e = std::getenv("STRATA_BLOCK_STATS");
            return e != nullptr ? std::string(e) : std::string();
        }();
        return p;
    }

    static bool enabled() { return !path().empty(); }

    /// One hit/miss event for the canonical expert key (layer * n_expert + expert). request_id, context_pos,
    /// request_type and heat stay 0: the stage LRU tracks slot hits/misses only, not per-key heat
    /// (accepted remainder, owner plan 2026-12-20 W2). Events buffer in the collector and flush on
    /// threshold (1000) or at process exit.
    static void log_reserve(int64_t block_key, bool hit) {
        if (!enabled()) return;
        static strata::core::StatsCollector collector;
        static const bool opened = collector.open(path());
        if (!opened) return;
        strata::core::BlockAccessEvent ev;
        ev.block_key = block_key;
        ev.hit = hit;
        ev.timestamp_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        collector.log(ev);
    }
};

}  // namespace strata::nemotron