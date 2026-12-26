#pragma once

#include "strata/core/unified_cache.hpp"
#include <chrono>
#include <cstdio>
#include <vector>

namespace strata::core {

// Optional session policy above the opaque store. The backend supplies a fixed-size
// descriptor, the valid prefix length, and the operations on its live state.
template<class Descriptor>
class UnifiedSessionCache {
    static_assert(std::is_trivially_copyable_v<Descriptor>);
    using Tokens = std::vector<int32_t>;
    struct Index {
        Tokens ids;
        Descriptor state;
    };
    using Store = UnifiedCache<Index>;
    using Clock = std::chrono::steady_clock;
    Store store_;
    uint64_t serial_ = 0;
    size_t minimum_;

    void report(const char* action, size_t count, Clock::time_point start) const {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::fprintf(stderr, "[cache] conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     action, count, ms, store_.size(), store_.resident(), store_.evictions());
    }

public:
    UnifiedSessionCache(size_t ram, size_t minimum, typename Store::Admission admit = {},
                        const std::filesystem::path& directory = {}, size_t disk = 0)
        : store_(ram, std::move(admit)), minimum_(minimum) {
        if (disk && !directory.empty()) {
            std::string error;
            if (!store_.enable_disk(directory, disk, error))
                std::fprintf(stderr, "[cache] SSD cache disabled: %s\n", error.c_str());
        }
    }

    // Delay sizing and capture until after the cheap checks. An image request
    // can reach both the match and prefill hooks for the same live snapshot.
    template<class Measure, class Capture>
    bool park(const Tokens& ids, Descriptor state, Measure measure, Capture capture) {
        if (ids.empty() || ids.size() < minimum_) return false;
        bool duplicate = false;
        store_.visit([&](uint64_t, const Index& entry) {
            duplicate = entry.ids == ids;
            return false;
        });
        if (duplicate) return false;
        const auto start = Clock::now();
        const size_t metadata = sizeof(Index) + ids.size() * sizeof(int32_t);
        const bool saved = store_.put(++serial_, metadata, measure(), [&](Index& entry, uint8_t* dst) {
            entry.ids = ids;
            entry.state = state;
            return capture(dst);
        });
        if (saved) report("parked", ids.size(), start);
        return saved;
    }

    // The matcher enforces backend-specific compatibility. Only switch for a
    // meaningful gain. Keep branches sharing less than half of a snapshot.
    template<class Match, class Park, class Restore>
    bool resume(size_t live_size, size_t live_match, Match match, Park park_live, Restore restore) {
        size_t best = live_match;
        uint64_t key = 0;
        store_.visit([&](uint64_t candidate, const Index& entry) {
            const auto n = match(entry.ids, entry.state);
            if (n > 0 && size_t(n) > best && size_t(n) - live_match >= minimum_) {
                best = size_t(n);
                key = candidate;
            }
            return true;
        });
        const auto start = Clock::now();
        auto next = key ? store_.get(key) : typename Store::Handle{};
        if (!next) {
            if (live_match * 2 < live_size) park_live();
            return false;
        }
        // Keep the allocation charged, even if the mapping is consumed.
        if (best * 2 >= next.index->ids.size()) store_.erase(key);
        park_live();
        restore(next.index->ids, next.index->state, next.data.get());
        report("restored", next.index->ids.size(), start);
        return true;
    }
};
} // namespace strata::core
