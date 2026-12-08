#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

class ExpertCacheManager {
public:
    explicit ExpertCacheManager(uint32_t capacity_slots = 512, double decay = 0.95);

    void reset(uint32_t capacity_slots = 0);
    void preload(const std::vector<ExpertKey>& experts, bool pinned = false);

    bool is_resident(const ExpertKey& key) const noexcept;
    void touch(const ExpertKey& key, uint64_t step_index);
    void decay_all();

    bool admit_if_space(const ExpertKey& key, uint64_t step_index);
    bool apply_swap(const CacheSwapAction& swap, uint64_t step_index);
    std::optional<ExpertKey> select_eviction_candidate() const;

    uint32_t size() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    uint32_t capacity() const noexcept { return capacity_slots_; }
    double decay() const noexcept { return decay_; }

    void sync_to_state(RuntimeState& state) const;

private:
    uint32_t capacity_slots_ = 512;
    double decay_ = 0.95;
    std::unordered_map<ExpertKey, CacheSlotInfo, ExpertKeyHash> slots_;
};

}  // namespace strata::opt
