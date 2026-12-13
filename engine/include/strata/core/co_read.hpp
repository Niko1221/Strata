#pragma once

#include <algorithm>
#include <vector>

namespace strata::core {

template<class Request>
bool co_read_contains(const std::vector<const Request*>& followers, int slot) {
    return std::any_of(followers.begin(), followers.end(), [slot](const Request* r) { return r->slot == slot; });
}

template<class Request, class Slots>
std::vector<const Request*> co_read_followers(const std::vector<Request>& requests, const Slots& slots, int lead) {
    std::vector<const Request*> followers;
    for (const Request& r : requests) {
        if (r.slot < 0 || r.slot >= (int) slots.size() || r.slot == lead ||
            slots[r.slot].active || slots[r.slot].partial || co_read_contains(followers, r.slot))
            continue;
        followers.push_back(&r);
    }
    return followers;
}

template<class Slot, class Request>
bool slot_kv_reclaimable(const Slot& slot, int index, int skip, const std::vector<const Request*>* followers) {
    return index != skip && !slot.active && !slot.cached && !slot.co_pending &&
           (!followers || !co_read_contains(*followers, index));
}

}  // namespace strata::core
