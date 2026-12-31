// src/core/block_stats_log.cpp - implementation of StatsCollector (S4 step 1).
#include "strata/core/block_stats_log.hpp"

#include <cstdio>

namespace strata::core {

bool StatsCollector::open(const std::string& path) {
    close();  // close any previous file
    path_ = path;
    FILE* f = std::fopen(path.c_str(), "a");  // append mode
    if (!f) return false;
    std::fclose(f);
    return true;
}

void StatsCollector::close() {
    flush();
    path_.clear();
}

void StatsCollector::log(const BlockAccessEvent& event) {
    buffer_.push_back(event);
    if (buffer_.size() >= flush_threshold_) {
        flush();
    }
}

void StatsCollector::flush() {
    if (path_.empty() || buffer_.empty()) return;

    FILE* f = std::fopen(path_.c_str(), "a");
    if (!f) return;

    // Write events as CSV: request_id, block_key, hit, timestamp_us, context_pos, request_type, heat
    for (const auto& e : buffer_) {
        std::fprintf(f, "%llu,%lld,%d,%llu,%d,%d,%u\n",
                     static_cast<unsigned long long>(e.request_id),
                     static_cast<long long>(e.block_key),
                     e.hit ? 1 : 0,
                     static_cast<unsigned long long>(e.timestamp_us),
                     e.context_pos,
                     e.request_type,
                     e.heat);
    }

    std::fclose(f);
    buffer_.clear();
}

}  // namespace strata::core