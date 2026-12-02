// STRATA_CACHE_STATS=1 (LEADS.md Part Y Y3, liedwardtw 74fd8f4b00; off by default, log only): the text a conversation-cache park or restore line adds so a slow
// cached turn can be told apart (restore, park or prompt pass).  Header-only, no GPU: tests/program/cache_stats_test.cpp.
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>

namespace strata::program {

/// "1" = on; unset, empty or anything else = off.
inline bool cache_stats_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// "; 452.1 MB in 41.2 ms (10.98 GB/s)" (MB and GB are 10^6 and 10^9 bytes); empty when off, when the time is not positive or when no bytes moved.
inline std::string cache_stats_text(bool on, std::size_t bytes, double ms) {
    if (!on || ms <= 0.0 || bytes == 0) return std::string();
    char buf[96];
    std::snprintf(buf, sizeof(buf), "; %.1f MB in %.1f ms (%.2f GB/s)", (double) bytes / 1e6, ms, (double) bytes / 1e9 / (ms / 1000.0));
    return buf;
}

}  // namespace strata::program
