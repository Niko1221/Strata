// Unit tests for Metal NemoChonk conversation-cache park admission, prefix
// pruning, and LRU eviction (no GPU required).
#undef NDEBUG
#include "nc_conv_cache_plan.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using strata::nemochonk_metal::ConvCacheSlotView;
using strata::nemochonk_metal::plan_metal_conv_park;

static void test_oversized_replacement_preserves_older_prefix() {
    // Reproduces the ordering bug discussed in #11832: when a longer snapshot
    // exceeds conv_cache_bytes, the matching older prefix must stay cached.
    std::vector<ConvCacheSlotView> slots = {
        {600, 1, false, true},   // older matching prefix
        {400, 2, false, false},  // unrelated conversation
    };
    auto plan = plan_metal_conv_park(slots, 1500, 1280, 12);
    assert(!plan.admit);
    assert(plan.lru_evictions == 0);
    assert(!plan.drop[0]);
    assert(!plan.drop[1]);
}

static void test_protected_plus_new_over_budget_preserves_all_slots() {
    // When restoring a protected snapshot, if protect + need > max_bytes,
    // do not evict unrelated conversations before bailing out.
    std::vector<ConvCacheSlotView> slots = {
        {700, 5, true, false},   // protected snapshot being restored
        {250, 1, false, false},  // older unrelated conversation
        {200, 2, false, true},   // matching older prefix
    };
    auto plan = plan_metal_conv_park(slots, 700, 1280, 12);
    assert(!plan.admit);
    assert(plan.lru_evictions == 0);
    assert(!plan.drop[0]);
    assert(!plan.drop[1]);
    assert(!plan.drop[2]);
}

static void test_protected_single_slot_cap_preserves_slot() {
    std::vector<ConvCacheSlotView> slots = {
        {300, 1, true, false},
    };
    auto plan = plan_metal_conv_park(slots, 300, 1280, 1);
    assert(!plan.admit);
    assert(plan.lru_evictions == 0);
    assert(!plan.drop[0]);
}

static void test_fitting_replacement_drops_superseded_prefix_without_eviction() {
    std::vector<ConvCacheSlotView> slots = {
        {600, 1, false, true},   // older matching prefix
        {400, 2, false, false},  // unrelated conversation
    };
    auto plan = plan_metal_conv_park(slots, 800, 1280, 12);
    assert(plan.admit);
    assert(plan.lru_evictions == 0);
    assert(plan.drop[0]);
    assert(!plan.drop[1]);
}

static void test_lru_eviction_keeps_protected_slot_and_counts_evictions() {
    std::vector<ConvCacheSlotView> slots = {
        {500, 1, true, false},   // protected even though oldest
        {300, 2, false, false},  // oldest unprotected -> evict first
        {300, 3, false, false},  // second oldest unprotected -> keep (500+300+400=1200 <= 1280)
    };
    auto plan = plan_metal_conv_park(slots, 400, 1280, 12);
    assert(plan.admit);
    assert(plan.lru_evictions == 1);
    assert(!plan.drop[0]);
    assert(plan.drop[1]);
    assert(!plan.drop[2]);
}

static void test_slot_limit_evicts_lru_unprotected() {
    std::vector<ConvCacheSlotView> slots = {
        {100, 10, true, false},
        {100, 2, false, false},
        {100, 5, false, false},
    };
    auto plan = plan_metal_conv_park(slots, 100, 1280, 3);
    assert(plan.admit);
    assert(plan.lru_evictions == 1);
    assert(!plan.drop[0]);
    assert(plan.drop[1]);
    assert(!plan.drop[2]);
}

int main() {
    test_oversized_replacement_preserves_older_prefix();
    test_protected_plus_new_over_budget_preserves_all_slots();
    test_protected_single_slot_cap_preserves_slot();
    test_fitting_replacement_drops_superseded_prefix_without_eviction();
    test_lru_eviction_keeps_protected_slot_and_counts_evictions();
    test_slot_limit_evicts_lru_unprotected();
    std::printf("test_metal_conv_cache_plan: 6/6 passed\n");
    return 0;
}
