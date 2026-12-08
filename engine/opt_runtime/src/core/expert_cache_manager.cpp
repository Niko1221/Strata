#include "strata/opt/expert_cache_manager.hpp"

#include <algorithm>
#include <limits>

namespace strata::opt {

ExpertCacheManager::ExpertCacheManager(uint32_t capacity_slots, double decay)
    : capacity_slots_(capacity_slots), decay_(std::clamp(decay, 0.5, 0.9999)) {}

void ExpertCacheManager::reset(uint32_t capacity_slots) {
    if (capacity_slots > 0) capacity_slots_ = capacity_slots;
    slots_.clear();
}

void ExpertCacheManager::preload(const std::vector<ExpertKey>& experts, bool pinned) {
    for (const auto& k : experts) {
        if (slots_.size() >= capacity_slots_) break;
        if (slots_.count(k) > 0) continue;
        CacheSlotInfo info;
        info.key = k;
        info.score = 1.0;
        info.last_used_step = 0;
        info.hit_count = 0;
        info.pinned = pinned;
        slots_.emplace(k, info);
    }
}

bool ExpertCacheManager::is_resident(const ExpertKey& key) const noexcept {
    return slots_.find(key) != slots_.end();
}

void ExpertCacheManager::touch(const ExpertKey& key, uint64_t step_index) {
    auto it = slots_.find(key);
    if (it == slots_.end()) return;
    it->second.score += 1.0;
    it->second.last_used_step = step_index;
    ++it->second.hit_count;
}

void ExpertCacheManager::decay_all() {
    for (auto& [k, info] : slots_) {
        info.score *= decay_;
    }
}

bool ExpertCacheManager::admit_if_space(const ExpertKey& key, uint64_t step_index) {
    if (slots_.count(key) > 0) {
        touch(key, step_index);
        return true;
    }
    if (slots_.size() >= capacity_slots_) return false;
    CacheSlotInfo info;
    info.key = key;
    info.score = 1.0;
    info.last_used_step = step_index;
    info.hit_count = 1;
    info.pinned = false;
    slots_.emplace(key, info);
    return true;
}

bool ExpertCacheManager::apply_swap(const CacheSwapAction& swap, uint64_t step_index) {
    if (slots_.count(swap.admit_key) > 0) {
        touch(swap.admit_key, step_index);
        return false;
    }
    if (slots_.size() < capacity_slots_) {
        return admit_if_space(swap.admit_key, step_index);
    }
    auto it = slots_.find(swap.evict_key);
    if (it == slots_.end() || it->second.pinned) {
        auto fallback = select_eviction_candidate();
        if (!fallback.has_value()) return false;
        it = slots_.find(*fallback);
        if (it == slots_.end()) return false;
    }
    slots_.erase(it);
    CacheSlotInfo info;
    info.key = swap.admit_key;
    info.score = 1.25;
    info.last_used_step = step_index;
    info.hit_count = 1;
    info.pinned = false;
    slots_.emplace(swap.admit_key, info);
    return true;
}

std::optional<ExpertKey> ExpertCacheManager::select_eviction_candidate() const {
    bool found = false;
    ExpertKey best_key{};
    double best_score = std::numeric_limits<double>::max();
    uint64_t oldest_step = std::numeric_limits<uint64_t>::max();

    for (const auto& [k, info] : slots_) {
        if (info.pinned) continue;
        if (!found || info.score < best_score ||
            (info.score == best_score && info.last_used_step < oldest_step)) {
            found = true;
            best_key = k;
            best_score = info.score;
            oldest_step = info.last_used_step;
        }
    }
    if (!found) return std::nullopt;
    return best_key;
}

void ExpertCacheManager::sync_to_state(RuntimeState& state) const {
    state.vram_cache_capacity_slots = capacity_slots_;
    state.resident_experts.clear();
    state.cache_metadata.clear();
    state.resident_experts.reserve(slots_.size());
    state.cache_metadata.reserve(slots_.size());
    for (const auto& [k, info] : slots_) {
        state.resident_experts.insert(k);
        state.cache_metadata.emplace(k, info);
    }
}

}  // namespace strata::opt
