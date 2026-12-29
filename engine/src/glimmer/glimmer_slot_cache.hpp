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
#include <list>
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

    size_t payload_bytes() const noexcept {
        return global_k.size() + global_v.size() + swa_k.size() + swa_v.size() +
               tp1_global_k.size() + tp1_global_v.size() + tp1_swa_k.size() + tp1_swa_v.size();
    }

    // Exact prefix match length against `prompt_ids`, clamped to leave >= 1 uncached tail token
    // and strictly guaranteeing intact SWA window coverage [max(0, matched + 1 - target_sw_win), matched).
    int match_prefix(const std::vector<int32_t>& prompt_ids, const ParkedSlotKey& want_key,
                     int target_sw_win) const noexcept {
        if (!(key == want_key)) return 0;
        if (kv_len <= 0 || prompt_ids.size() <= 1 || tokens.empty()) return 0;
        const int lim = std::min<int>(
            kv_len,
            std::min<int>(static_cast<int>(tokens.size()), static_cast<int>(prompt_ids.size()) - 1));
        int matched = 0;
        while (matched < lim && tokens[static_cast<size_t>(matched)] == prompt_ids[static_cast<size_t>(matched)]) {
            ++matched;
        }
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

    // Park a conversation snapshot into host RAM within budget_bytes_.
    // Deduplicates strict-prefix ancestors of the same conversation (replacing Turn 1 with Turn 2)
    // and LRU-evicts oldest entries until the new entry fits.
    bool park(ParkedSlotEntry&& entry) {
        if (!enabled() || entry.kv_len <= 0 || entry.tokens.empty()) return false;
        const size_t need = entry.payload_bytes();
        if (need == 0 || need > budget_bytes_) {
            ++stats_.skipped_too_large;
            return false;
        }

        // Replace any existing entry that is a prefix of this newer snapshot (or identical to it).
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (is_same_or_prefix(*it, entry)) {
                used_bytes_ = (used_bytes_ >= it->payload_bytes()) ? (used_bytes_ - it->payload_bytes()) : 0;
                it = entries_.erase(it);
                ++stats_.upgrades;
            } else {
                ++it;
            }
        }

        // LRU evict from the back until `used_bytes_ + need <= budget_bytes_`.
        while (!entries_.empty() && used_bytes_ + need > budget_bytes_) {
            const size_t b = entries_.back().payload_bytes();
            used_bytes_ = (used_bytes_ >= b) ? (used_bytes_ - b) : 0;
            entries_.pop_back();
            ++stats_.evictions;
        }
        if (used_bytes_ + need > budget_bytes_) {
            ++stats_.skipped_too_large;
            return false;
        }

        entry.lru_tick = ++tick_;
        used_bytes_ += need;
        entries_.push_front(std::move(entry));
        ++stats_.parks;
        return true;
    }

    // Find the parked entry with the longest valid prefix match (> 0).
    // Promotes the matched entry to MRU front and returns a pointer (valid until next mutation).
    const ParkedSlotEntry* find_best_match(const std::vector<int32_t>& prompt_ids,
                                           const ParkedSlotKey& want_key,
                                           int target_sw_win,
                                           int* out_matched = nullptr) {
        if (out_matched) *out_matched = 0;
        if (!enabled() || entries_.empty()) return nullptr;
        auto best_it = entries_.end();
        int best_m = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const int m = it->match_prefix(prompt_ids, want_key, target_sw_win);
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

    // True when a request that reuses only `reused` tokens of a live conversation of `live_len` tokens gives up enough of it
    // that it has to be parked first. The next turn of a conversation gives up nothing, or the few tokens a client wrote
    // differently. Another chat behind the same system prompt reuses that prompt and gives up all the rest.
    static bool leaves_conversation(int live_len, int reused) noexcept {
        constexpr int kMaxRereadTokens = 4096;
        return live_len - reused > std::min(reused, kMaxRereadTokens);
    }

private:
    static bool is_same_or_prefix(const ParkedSlotEntry& older, const ParkedSlotEntry& newer) noexcept {
        if (!(older.key == newer.key)) return false;
        if (older.kv_len > newer.kv_len) return false;
        if (older.tokens.size() > newer.tokens.size()) return false;
        if (older.kv_len <= 0) return false;
        const int cmp_len = std::min<int>(older.kv_len, static_cast<int>(older.tokens.size()));
        for (int i = 0; i < cmp_len; ++i) {
            if (older.tokens[static_cast<size_t>(i)] != newer.tokens[static_cast<size_t>(i)]) return false;
        }
        return true;
    }

    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    uint64_t tick_ = 0;
    std::list<ParkedSlotEntry> entries_;
    HostSlotCacheStats stats_{};
};

}  // namespace strata::glimmer
