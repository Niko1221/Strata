// Spare embedding workspace may retain immutable expert panels across
// prompts. These pointers are hints only. The CPU/GPU assignment and the
// verifier's cache table are independent of this workspace.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill::q4s_prompt {
inline constexpr size_t MiB = 1024 * 1024;
inline constexpr size_t bank_bytes = 44 * MiB;
inline constexpr size_t layers = 40;
inline constexpr size_t experts = 256;

struct Region {
    uint8_t* address = nullptr;
    size_t bytes = 0;
    uint8_t* take(size_t size) {
        if (!address || !size || size > bytes) return nullptr;
        auto* next = address;
        address += size;
        bytes -= size;
        return next;
    }
};

// Only full 64-row blocks after the largest live batch may hold weights.
// Allocation rows can exceed the route count in the last prompt chunk.
inline Region batch_tail(float* base, size_t capacity, size_t width, size_t routes, size_t live) {
    if (!base || routes > capacity || live > routes) return {};
    const size_t spare = (routes - live) / 64 * 64;
    return {reinterpret_cast<uint8_t*>(base + (routes - spare) * width), spare * width * sizeof(float)};
}

class PromptSlots {
    struct Layer {
        Region tail;
        std::array<Region, experts> slots{};
        std::vector<Region> holes;

        // A promotion into the serving cache leaves a redundant panel.
        // Recycle only within the same layer, before any of its DMA starts.
        void release(int expert) {
            auto& slot = slots[expert];
            if (slot.address) holes.push_back(slot);
            slot = {};
        }
        Region allocate(size_t bytes) {
            auto best = holes.end();
            for (auto it = holes.begin(); it != holes.end(); ++it)
                if (it->bytes >= bytes && (best == holes.end() || it->bytes < best->bytes)) best = it;
            if (best != holes.end()) {
                // Even two E8P projections take over 768 KiB here.
                if (best->bytes - bytes >= 768 * 1024) return {best->take(bytes), bytes};
                Region slot = *best;
                *best = holes.back();
                holes.pop_back();
                return slot;
            }
            if (auto* ptr = tail.take(bytes)) return {ptr, bytes};
            return {};
        }
    };

    std::array<size_t, layers> demand_{};
    std::vector<Layer> data_;
    Region primary_{};
    uint8_t* banks_ = nullptr;
    bool measured_ = false;

    void partition() {
        // Protect every layer against starvation. On subsequent prompts
        // favor layers where the previous DMA exceeded the attention window.
        std::array<size_t, layers> weight{};
        size_t total = 0;
        for (size_t i = 0; i < layers; ++i) {
            const size_t hidden = 64 * MiB;
            weight[i] = measured_ ? 4 * MiB + (demand_[i] > hidden ? demand_[i] - hidden : 0) : 1;
            total += weight[i];
        }
        data_.clear();
        data_.resize(layers);
        Region free = primary_;
        for (size_t i = 0; i < layers; ++i) {
            const size_t quota = (weight[i] * primary_.bytes / total) & ~size_t(255);
            data_[i].tail = {free.take(quota), quota};
        }
    }

public:
    void reset() {
        demand_.fill(0);
        data_.clear();
        measured_ = false;
        primary_ = {};
        banks_ = nullptr;
    }
    // Both banks and the retained panels must stay outside the live prompt layout.
    // The caller also excludes the decode HC image from persistent storage.
    void begin(uint8_t* banks, Region primary) {
        if (!banks || !primary.address || !primary.bytes) {
            reset();
            return;
        }
        const bool changed = banks != banks_ || primary.address != primary_.address || primary.bytes != primary_.bytes;
        if (changed) {
            reset();
            primary_ = primary;
            banks_ = banks;
            partition();
        } else if (!measured_ && std::all_of(demand_.begin(), demand_.end(), [](size_t n) { return n > 0; })) {
            measured_ = true;
            partition();
        }
    }
    bool active() const { return banks_ != nullptr; }
    Region bank(int layer) const { return {banks_ + (layer & 1) * bank_bytes, bank_bytes}; }
    void observe(int layer, size_t bytes) { demand_[layer] = std::max<size_t>(1, bytes); }
    void release(int layer, int expert) { data_[layer].release(expert); }
    const uint8_t* find(int layer, int expert) const { return data_[layer].slots[expert].address; }
    uint8_t* reserve(int layer, int expert, size_t bytes) {
        auto& state = data_[layer];
        if (!bytes || (bytes & 255) || state.slots[expert].address) return nullptr;
        state.slots[expert] = state.allocate(bytes);
        return state.slots[expert].address;
    }
};
} // namespace strata::prefill::q4s_prompt
