#pragma once
#include <algorithm>
#include <set>
#include <utility>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

// The map has a hole [lo,top) owned by K/V. Never move device pointers.
struct ReservePlacement {
    std::vector<int32_t> slots;
    int64_t lo = 0, top = 0, size = 0;
    bool valid = false;

    bool save(const std::vector<int32_t>& current, int64_t low, int64_t high, int64_t capacity) {
        if (valid) return true;  // A second resize must not replace the first map.
        if (low < 0 || high < low || capacity < high || !capacity ||
            static_cast<size_t>(capacity) > current.size()) return false;
        std::vector<unsigned char> used(static_cast<size_t>(capacity));
        int64_t count = 0;
        for (auto s : current) {
            if (s < 0) continue;
            if (s >= capacity || (s >= low && s < high) || used[s]) return false;
            used[s] = 1;
            ++count;
        }
        if (count != capacity - (high - low)) return false;
        slots = current;
        lo = low;
        top = high;
        size = capacity;
        valid = true;
        return true;
    }

    bool matches(size_t n, int64_t low, int64_t high, int64_t capacity) const {
        return valid && slots.size() == n && lo == low && top == high && size == capacity;
    }

    // Keep the saved membership, not its old permutation. Only the saved
    // slots are legal destinations, so no address inside the K/V gap is used.
    // Process larger blobs first. A current owner is displaced only if every
    // remaining slot that fits is already occupied by another wanted ID.
    template<typename Bytes, typename Room>
    bool reuse_live(const std::vector<int32_t>& live, Bytes bytes, Room room) {
        if (!valid || live.size() != slots.size()) return false;
        using Slot = std::pair<uint64_t, int32_t>;
        std::vector<unsigned char> used(static_cast<size_t>(size));
        std::vector<std::pair<uint64_t, size_t>> order;
        std::set<Slot> free_slots, held;
        auto plan = slots;
        for (size_t i = 0; i < slots.size(); ++i) {
            const int32_t s = live[i];
            if (s >= 0 && (s >= size || (s >= lo && s < top) || used[s]++)) return false;
            if (slots[i] < 0) continue;
            const uint64_t n = bytes(i);
            if (!n || n > room(slots[i])) return false;
            order.emplace_back(n, i);
            if (s >= 0 && n <= room(s)) held.emplace(room(s), s);
        }
        for (const int32_t s : slots) {
            if (s >= 0 && !held.count({room(s), s})) free_slots.emplace(room(s), s);
        }
        std::sort(order.rbegin(), order.rend());
        for (const auto& [n, i] : order) {
            const int32_t s = live[i];
            if (s >= 0 && held.erase({room(s), s})) {
                plan[i] = s;
                continue;
            }
            auto it = free_slots.lower_bound({n, 0});
            if (it != free_slots.end()) {
                plan[i] = it->second;
                free_slots.erase(it);
            } else {
                auto victim = held.lower_bound({n, 0});
                if (victim == held.end()) return false;
                plan[i] = victim->second;
                held.erase(victim);
            }
        }
        if (!free_slots.empty() || !held.empty()) return false;
        slots.swap(plan);
        return true;
    }

    // The target map is complete. A changed owner must not point at any
    // slot that can be overwritten, including cycles of two or more slots.
    template<typename Copy, typename Sync, typename Publish>
    bool restore(std::vector<int32_t>& live, int32_t absent, Copy copy, Sync sync, Publish publish) const {
        if (!valid || live.size() != slots.size()) return false;
        for (size_t i = 0; i < slots.size(); ++i)
            if (live[i] != slots[i]) live[i] = absent;
        if (!publish()) return false;
        bool ok = true;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i] < 0 || slots[i] == live[i]) continue;
            if (!copy(i, slots[i])) { ok = false; break; }
        }
        if (!sync() || !ok) return false;
        // host_res.data() is retained by the decoder.
        for (size_t i = 0; i < slots.size(); ++i) live[i] = slots[i];
        return publish();
    }
};
} // namespace strata::core
