#pragma once
// engine/src/glimmer/glimmer_slot_cache.hpp
// Cleanroom Host-RAM LRU Conversation Slot Cache (--slot-cache-mib, #11341 / #11286) for Muse-Glimmer 1.5.
//
// Parks evicted/switched conversation KV states (13 global NoPE layers + 39 SWA ring tail layers)
// in pageable host RAM within a strict byte budget, allowing sub-10ms bit-exact KV restoration
// when alternating between multiple conversations without re-prefilling.
//
// Pure C++20 header (zero CUDA dependency) so host unit tests and CUDA/HIP/Metal/SYCL engines share
// the exact same matching, SWA-coverage safety, prefix-upgrade dedup, and LRU eviction invariants.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace strata::glimmer {

struct ParkedSlotKey {
    int32_t global_kv_mode = 0;
    int32_t swa_kv_mode = 0;
    int32_t sw_win = 0;
    bool kv_headmajor = false;
    bool tp_active = false;
    int32_t n_global_layers = 0;
    int32_t n_swa_layers = 0;
    int32_t max_ctx = 0;
    int32_t n_kv_local = 0;

    bool operator==(const ParkedSlotKey& o) const noexcept {
        return global_kv_mode == o.global_kv_mode &&
               swa_kv_mode == o.swa_kv_mode &&
               sw_win == o.sw_win &&
               kv_headmajor == o.kv_headmajor &&
               tp_active == o.tp_active &&
               n_global_layers == o.n_global_layers &&
               n_swa_layers == o.n_swa_layers &&
               max_ctx == o.max_ctx &&
               n_kv_local == o.n_kv_local;
    }
};

// One parked conversation snapshot in host RAM.
// Global KV layout: [n_global_layers][kv_len * global_row_bytes] (token-major rows 0..kv_len-1),
//                   or when kv_headmajor: [n_global_layers][n_kv_local][kv_len * head_dim * 2].
// SWA KV layout:    [n_swa_layers][swa_rows * swa_row_bytes], linearized chronologically for
//                   positions [swa_oldest .. swa_oldest + swa_rows - 1], where swa_oldest + swa_rows == kv_len.
struct ParkedSlotEntry {
    // Snapshots can fill the entire cache. Restore directly from the list node.
    ParkedSlotEntry() = default;
    ParkedSlotEntry(ParkedSlotEntry&&) = default;
    ParkedSlotEntry& operator=(ParkedSlotEntry&&) = default;

    uint64_t lru_tick = 0;
    ParkedSlotKey key{};
    std::vector<int32_t> tokens;
    int32_t kv_len = 0;
    int32_t swa_oldest = 0;
    int32_t swa_rows = 0;
    size_t global_row_bytes = 0;
    size_t swa_row_bytes = 0;
    // Rank 0 (or single GPU) payload
    std::vector<uint8_t> global_k;
    std::vector<uint8_t> global_v;
    std::vector<uint8_t> swa_k;
    std::vector<uint8_t> swa_v;
    // Optional rank 1 payload when tp_active == true (dual-GPU TP=2)
    std::vector<uint8_t> tp1_global_k;
    std::vector<uint8_t> tp1_global_v;
    std::vector<uint8_t> tp1_swa_k;
    std::vector<uint8_t> tp1_swa_v;

    size_t bytes() const noexcept {
        return sizeof(*this) + tokens.size() * sizeof(int32_t) +
               global_k.size() + global_v.size() + swa_k.size() + swa_v.size() +
               tp1_global_k.size() + tp1_global_v.size() + tp1_swa_k.size() + tp1_swa_v.size();
    }

    // Exact prefix match length against `prompt_ids`, clamped to leave >= 1 uncached tail token
    // (and optional multimodal span boundary `clamp_fn`) while strictly guaranteeing intact SWA
    // window coverage [max(0, matched + 1 - target_sw_win), matched).
    int match_prefix(const std::vector<int32_t>& prompt_ids, const ParkedSlotKey& want_key,
                     int target_sw_win,
                     const std::function<int(int)>& clamp_fn = nullptr) const noexcept {
        if (!(key == want_key)) return 0;
        if (kv_len <= 0 || prompt_ids.size() <= 1 || tokens.empty()) return 0;
        const int lim = std::min<int>(
            kv_len,
            std::min<int>(static_cast<int>(tokens.size()), static_cast<int>(prompt_ids.size()) - 1));
        int matched = 0;
        while (matched < lim && tokens[static_cast<size_t>(matched)] == prompt_ids[static_cast<size_t>(matched)]) {
            ++matched;
        }
        if (clamp_fn) matched = std::clamp(clamp_fn(matched), 0, lim);
        if (matched <= 0) return 0;
        if (target_sw_win > 0 && key.n_swa_layers > 0) {
            const int64_t need_earliest = std::max<int64_t>(0, static_cast<int64_t>(matched) + 1 - target_sw_win);
            if (static_cast<int64_t>(swa_oldest) > need_earliest ||
                static_cast<int64_t>(swa_oldest) + static_cast<int64_t>(swa_rows) < matched) {
                return 0;
            }
        }
        return matched;
    }
};

struct HostSlotCacheStats {
    uint64_t parks = 0;
    uint64_t upgrades = 0;
    uint64_t skipped_too_large = 0;
    uint64_t evictions = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t restored_tokens = 0;
};

class HostSlotCache {
public:
    HostSlotCache() = default;
    explicit HostSlotCache(size_t budget_bytes) : budget_bytes_(budget_bytes) {}

    void set_budget_bytes(size_t budget_bytes) {
        clear();
        budget_bytes_ = budget_bytes;
    }

    void set_budget_mib(int mib) {
        set_budget_bytes(mib > 0 ? (static_cast<size_t>(mib) * 1024ULL * 1024ULL) : 0ULL);
    }

    bool enabled() const noexcept { return budget_bytes_ > 0; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }
    size_t used_bytes() const noexcept { return used_bytes_; }
    size_t entry_count() const noexcept { return entries_.size(); }
    const HostSlotCacheStats& stats() const noexcept { return stats_; }

    void clear() {
        entries_.clear();
        used_bytes_ = 0;
    }

    // Make room before allocating any snapshot buffers. A pending restore pins
    // the MRU node returned by find_best_match, including during prefix upgrades.
    template <class Snapshot>
    bool park(const ParkedSlotKey& key, std::span<const int32_t> ids,
              size_t global_bytes, size_t swa_bytes, const ParkedSlotEntry* restoring,
              Snapshot&& snapshot) {
        if (!enabled() || ids.empty() || (global_bytes == 0 && swa_bytes == 0)) return false;
        if (restoring && (entries_.empty() || restoring != &entries_.front())) return false;
        const size_t available = budget_bytes_ - (restoring ? restoring->bytes() : 0);
        const size_t metadata = sizeof(ParkedSlotEntry) + ids.size_bytes();
        const size_t copies = key.tp_active ? 4 : 2; // K and V per rank
        if (metadata > available || global_bytes > (available - metadata) / copies ||
            swa_bytes > (available - metadata) / copies - global_bytes) {
            ++stats_.skipped_too_large;
            return false;
        }
        const size_t need = metadata + (global_bytes + swa_bytes) * copies;

        // Remove ancestors of this conversation before evicting unrelated chats.
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (&*it != restoring && it->key == key && it->tokens.size() <= ids.size() &&
                std::equal(it->tokens.begin(), it->tokens.end(), ids.begin())) {
                used_bytes_ -= it->bytes();
                it = entries_.erase(it);
                ++stats_.upgrades;
            } else {
                ++it;
            }
        }

        // The fit check above guarantees that eviction stops before the pinned front.
        while (used_bytes_ > budget_bytes_ - need) {
            used_bytes_ -= entries_.back().bytes();
            entries_.pop_back();
            ++stats_.evictions;
        }

        try {
            ParkedSlotEntry entry;
            entry.key = key;
            entry.tokens.assign(ids.begin(), ids.end());
            entry.kv_len = static_cast<int32_t>(ids.size());
            entry.global_k.resize(global_bytes);
            entry.global_v.resize(global_bytes);
            entry.swa_k.resize(swa_bytes);
            entry.swa_v.resize(swa_bytes);
            if (key.tp_active) {
                entry.tp1_global_k.resize(global_bytes);
                entry.tp1_global_v.resize(global_bytes);
                entry.tp1_swa_k.resize(swa_bytes);
                entry.tp1_swa_v.resize(swa_bytes);
            }
            snapshot(entry);
            entries_.push_front(std::move(entry));
        } catch (const std::bad_alloc&) {
            return false;
        }
        entries_.front().lru_tick = ++tick_;
        used_bytes_ += need;
        ++stats_.parks;
        return true;
    }

    // Find the parked entry with the longest valid prefix match (> 0).
    // The pointer survives a subsequent park if passed as its restoring argument.
    const ParkedSlotEntry* find_best_match(const std::vector<int32_t>& prompt_ids,
                                           const ParkedSlotKey& want_key,
                                           int target_sw_win,
                                           int* out_matched = nullptr,
                                           const std::function<int(int)>& clamp_fn = nullptr) {
        if (out_matched) *out_matched = 0;
        if (!enabled() || entries_.empty()) return nullptr;
        auto best_it = entries_.end();
        int best_m = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const int m = it->match_prefix(prompt_ids, want_key, target_sw_win, clamp_fn);
            if (m > best_m) {
                best_m = m;
                best_it = it;
            }
        }
        if (best_it == entries_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        best_it->lru_tick = ++tick_;
        if (best_it != entries_.begin()) {
            entries_.splice(entries_.begin(), entries_, best_it);
        }
        if (out_matched) *out_matched = best_m;
        ++stats_.hits;
        stats_.restored_tokens += static_cast<uint64_t>(best_m);
        return &entries_.front();
    }

private:
    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    uint64_t tick_ = 0;
    std::list<ParkedSlotEntry> entries_;
    HostSlotCacheStats stats_{};
};

}  // namespace strata::glimmer
