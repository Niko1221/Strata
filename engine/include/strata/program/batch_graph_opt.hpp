// include/strata/program/batch_graph_opt.hpp - Host-only planners for opt-in batch CUDA graph controls:
//   STRATA_BATCH_GRAPH_CANON=1       canonical (nrow desc, slot asc) pack order when all active slots fit in win_cap.
//   STRATA_BATCH_GRAPH_MIN_HITS=<N>  frequency-gated capture (1 = immediate capture, default; >1 = eager cold runs).
//   STRATA_BATCH_GRAPH_LIMIT=<N>     configurable LRU cap for captured batch graph pairs (default 64, 0 = unbounded).
//
// Zero CUDA or OS dependencies so unit tests exercise the exact production helpers under ASan+UBSan.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>

namespace strata::program::batch_graph_opt {

inline constexpr size_t kDefaultBatchGraphLimit = 64;
inline constexpr size_t kMinBatchGraphLimit = 16;
inline constexpr size_t kMaxBatchGraphLimit = 512;

inline constexpr uint32_t kDefaultBatchGraphMinHits = 1;
inline constexpr uint32_t kMaxBatchGraphMinHits = 16;
inline constexpr size_t kMaxBatchGraphSeenEntries = 8192;

/// Parse STRATA_BATCH_GRAPH_LIMIT: unset/empty/invalid -> default 64; "0" -> 0 (unbounded); positive N -> [16, 512].
inline size_t resolve_batch_graph_limit(const char* env) {
    if (env == nullptr || env[0] == '\0') return kDefaultBatchGraphLimit;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < 0) return kDefaultBatchGraphLimit;
    if (v == 0) return 0;
    return std::clamp(static_cast<size_t>(v), kMinBatchGraphLimit, kMaxBatchGraphLimit);
}

/// Parse STRATA_BATCH_GRAPH_MIN_HITS: unset/empty/invalid -> default 1 (capture immediately); <=1 -> 1; else [2, 16].
inline uint32_t resolve_batch_graph_min_hits(const char* env) {
    if (env == nullptr || env[0] == '\0') return kDefaultBatchGraphMinHits;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') return kDefaultBatchGraphMinHits;
    if (v <= 1) return 1u;
    return static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kMaxBatchGraphMinHits)));
}

/// Boolean env helper with explicit default when unset/empty.
inline bool env_flag_default(const char* env, bool default_on) {
    if (env == nullptr || env[0] == '\0') return default_on;
    return env[0] != '0';
}

struct CanonSlot {
    int slot = 0;
    int extra = 0;  ///< draft rows (nrow = 1 + extra)
};

/// Canonical batch slot order: descending nrow (extra), tie-broken by ascending slot ID.
inline void sort_canonical_pack(CanonSlot* items, int n) {
    if (items == nullptr || n <= 1) return;
    std::sort(items, items + n, [](const CanonSlot& a, const CanonSlot& b) {
        if (a.extra != b.extra) return a.extra > b.extra;
        return a.slot < b.slot;
    });
}

/// Bounded sighting tracker for STRATA_BATCH_GRAPH_MIN_HITS.
/// Returns true when `key` reaches `min_hits` and should be captured, false to run eagerly.
inline bool note_batch_graph_hit_should_capture(std::map<std::vector<int>, uint32_t>& seen,
                                                const std::vector<int>& key,
                                                uint32_t min_hits,
                                                size_t max_entries = kMaxBatchGraphSeenEntries) {
    if (min_hits <= 1u) return true;
    auto it = seen.find(key);
    if (it != seen.end()) {
        if (it->second < min_hits) ++it->second;
        return it->second >= min_hits;
    }
    if (seen.size() >= max_entries) {
        // Reclaim 1-hit cold entries first; if still full, clear so tracking stays strictly bounded.
        for (auto p = seen.begin(); p != seen.end();) {
            if (p->second <= 1u) p = seen.erase(p);
            else ++p;
        }
        if (seen.size() >= max_entries) seen.clear();
    }
    seen.emplace(key, 1u);
    return false;
}

}  // namespace strata::program::batch_graph_opt
