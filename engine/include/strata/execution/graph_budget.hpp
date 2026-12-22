// SPDX-License-Identifier: MIT
// include/strata/execution/graph_budget.hpp - Pure C++17 LRU graph-bank residency policy.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero virtual dispatch, zero getenv/setenv,
// zero mutable global or thread_local state.
// Enforces a strict byte budget across captured execution graphs using LRU eviction.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace strata::execution {

struct GraphKey {
    int width_bucket = 1;
    std::uint32_t flags = 0;
    std::uint64_t layout_hash = 0;

    bool operator==(const GraphKey& other) const noexcept {
        return width_bucket == other.width_bucket &&
               flags == other.flags &&
               layout_hash == other.layout_hash;
    }

    bool operator!=(const GraphKey& other) const noexcept {
        return !(*this == other);
    }
};

struct GraphKeyHash {
    std::size_t operator()(const GraphKey& k) const noexcept {
        std::uint64_t h = k.layout_hash;
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.width_bucket)) * 0x9E3779B97F4A7C15ULL;
        h ^= (static_cast<std::uint64_t>(k.flags) << 32) | static_cast<std::uint64_t>(k.flags);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        h ^= (h >> 31);
        return static_cast<std::size_t>(h);
    }
};

enum class GraphAction : std::uint8_t {
    hit = 0,
    capture = 1,
    reject_over_budget = 2,
};

struct GraphAcquireResult {
    GraphAction action = GraphAction::hit;
    std::vector<GraphKey> evicted{};
    std::size_t resident_bytes = 0;
};

class GraphBankPolicy {
public:
    explicit GraphBankPolicy(std::size_t budget_bytes) noexcept
        : budget_bytes_(budget_bytes) {}

    GraphAcquireResult acquire(const GraphKey& key, std::size_t est_bytes) {
        GraphAcquireResult res{};

        const auto it = index_.find(key);
        if (it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            ++hits_;
            res.action = GraphAction::hit;
            res.resident_bytes = resident_bytes_;
            return res;
        }

        if (est_bytes > budget_bytes_) {
            ++rejects_;
            res.action = GraphAction::reject_over_budget;
            res.resident_bytes = resident_bytes_;
            return res;
        }

        while (!lru_.empty() && est_bytes > (budget_bytes_ - resident_bytes_)) {
            const Entry& oldest = lru_.back();
            resident_bytes_ -= oldest.bytes;
            res.evicted.push_back(oldest.key);
            index_.erase(oldest.key);
            lru_.pop_back();
            ++evictions_;
        }

        lru_.push_front(Entry{key, est_bytes});
        index_.emplace(key, lru_.begin());
        resident_bytes_ += est_bytes;
        ++captures_;

        res.action = GraphAction::capture;
        res.resident_bytes = resident_bytes_;
        return res;
    }

    void clear() noexcept {
        index_.clear();
        lru_.clear();
        resident_bytes_ = 0;
    }

    bool contains(const GraphKey& key) const noexcept {
        return index_.find(key) != index_.end();
    }

    std::size_t budget_bytes() const noexcept { return budget_bytes_; }
    std::size_t resident_bytes() const noexcept { return resident_bytes_; }
    std::size_t size() const noexcept { return lru_.size(); }
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint64_t captures() const noexcept { return captures_; }
    std::uint64_t evictions() const noexcept { return evictions_; }
    std::uint64_t rejects() const noexcept { return rejects_; }

private:
    struct Entry {
        GraphKey key{};
        std::size_t bytes = 0;
    };

    std::size_t budget_bytes_ = 0;
    std::size_t resident_bytes_ = 0;
    std::list<Entry> lru_{};
    std::unordered_map<GraphKey, typename std::list<Entry>::iterator, GraphKeyHash> index_{};
    std::uint64_t hits_ = 0;
    std::uint64_t captures_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t rejects_ = 0;
};

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
