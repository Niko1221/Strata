// One block of host RAM, taken once at start, that holds the K/V of parked conversations.
// Parking then never asks the OS for memory: no page faults, no compaction stall, no OOM kill in the middle of a chat.
// First fit over a handful of blocks (--conversation-cache-slots, 12 by default). Single-threaded, like the serve loop.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>

struct NcxParkArena {
    static constexpr size_t ALIGN = 4096;
    uint8_t* base = nullptr;
    size_t size = 0;
    std::map<size_t, size_t> used;  // offset -> bytes

    bool on() const { return base != nullptr; }
    static size_t rounded(size_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }
    // Offset of the first gap of at least n bytes, or SIZE_MAX.
    size_t find(size_t n) const {
        n = rounded(n);
        size_t at = 0;
        for (const auto& u : used) {
            if (u.first - at >= n) return at;
            at = u.first + u.second;
        }
        return size - at >= n ? at : SIZE_MAX;
    }
    bool fits(size_t n) const { return !on() || find(n) != SIZE_MAX; }
    uint8_t* take(size_t n) {
        const size_t at = n ? find(n) : SIZE_MAX;
        if (at == SIZE_MAX) return nullptr;
        used.emplace(at, rounded(n));
        return base + at;
    }
    void give(const uint8_t* p) { used.erase((size_t)(p - base)); }
};
