// SPDX-License-Identifier: MIT
// xe2_stream_core.hpp - experts that do not fit into VRAM: which ones are there, and how they change places while the GPU keeps running.  No SYCL here; that side is in xe2_stream.hpp.
//
// Every expert is in the RAM of the computer (USM host memory, already in the form that the kernel reads).  `slots` of them are in VRAM as well.  The table of the layer (Moe3Expert) points to the
// copy in VRAM if there is one, and else to RAM: the kernel then reads the weights over PCIe while it computes.  So every expert can be used at any time, nobody waits for a copy, and the step of
// the chain stays the same recorded list.
// In the background the experts that are used most move into VRAM.  A swap takes three stages, and at each of them every pointer that a running step may hold leads to the right weights:
//   1. the one that leaves:  its table entry points to RAM again, written between two steps in the queue of the chain
//   2. when that is done, all steps that could still read its slot are done too:  the new one is copied into the slot, by the copy engine, next to the running steps
//   3. when the copy is done:  the table entry of the new one points to the slot
#pragma once
#include "xe2_sync.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::xe2 {

/// how often each expert was used lately: a count that halves every `half` steps
class ExpertHeat {
public:
    ExpertHeat(int n, float half) : seen_(n, 0), at_(n, 0), heat_(n, 0.0f), rate_(-1.0f / half) {}
    /// seen[e]: number of the last step that used expert e (1, 2, ...; 0: never).  now: number of the last step.  used: gets the experts that are new in it
    void update(const uint32_t* seen, uint32_t now, std::vector<int>& used) {
        used.clear(); now_ = now; for (int e = 0; e < (int) seen_.size(); ++e) if (seen[e] != seen_[e]) { heat_[e] = value(e, seen[e]) + 1.0f; at_[e] = seen[e]; seen_[e] = seen[e]; used.push_back(e); }
    }
    float now(int e) const { return value(e, now_); }
private:
    float value(int e, uint32_t t) const { return heat_[e] == 0.0f ? 0.0f : heat_[e] * std::exp2((float) (int32_t) (t - at_[e]) * rate_); }
    std::vector<uint32_t> seen_, at_; std::vector<float> heat_; float rate_; uint32_t now_ = 0;
};

/// Which expert is in which slot, and the swaps that are on their way.  Gpu does the work and tells when something is done:
///   uint64_t point(int expert, int slot)      table entry of the expert -> slot, or -> RAM if slot is negative.  In order with the steps of the chain
///   uint64_t copy(int slot, int expert)       RAM -> slot, next to the chain
///   bool done(uint64_t ticket)                is that finished?
template <class Gpu> class ExpertCache {
public:
    /// experts: of all layers together.  half: steps after which a use counts half.  gain: how much hotter a newcomer has to be than the one it replaces
    ExpertCache(Gpu& gpu, int experts, int slots, float half = 512.0f, float gain = 1.2f) : gpu_(gpu), heat_(experts, half), slot_of_(experts, -1), owner_(slots, -1), busy_(experts, 0), gain_(gain) {}
    /// at the start, before the first step: experts first .. go to the free slots.  Wait for the returned tickets
    std::vector<uint64_t> fill(const std::vector<int>& experts) {
        std::vector<uint64_t> t; size_t i = 0; for (int s = 0; s < (int) owner_.size() && i < experts.size(); ++s) if (owner_[s] < 0) { const int e = experts[i++]; owner_[s] = e; slot_of_[e] = s; t.push_back(gpu_.copy(s, e)); t.push_back(gpu_.point(e, s)); } return t;
    }
    /// once per step, between two steps.  seen, now: see ExpertHeat.  most: swaps that may be on their way at the same time; they share PCIe with the reads of the kernel
    void pump(const uint32_t* seen, uint32_t now, int most = 64) {
        for (size_t i = 0; i < moves_.size();) {                         // the swaps that are on their way
            Move& m = moves_[i];
            if (!gpu_.done(m.ticket)) { ++i; continue; }
            if (m.stage == 1) { m.ticket = gpu_.copy(m.slot, m.in); m.stage = 2; ++i; }
            else { gpu_.point(m.in, m.slot); slot_of_[m.in] = m.slot; owner_[m.slot] = m.in; busy_[m.in] = 0; ++swaps_; moves_[i] = moves_.back(); moves_.pop_back(); }
        }
        heat_.update(seen, now, used_); for (int e : used_) { slot_of_[e] >= 0 ? ++hits_ : ++misses_; }
        if ((int) moves_.size() >= most) return;
        used_.erase(std::remove_if(used_.begin(), used_.end(), [&](int e) { return slot_of_[e] >= 0 || busy_[e]; }), used_.end()); if (used_.empty()) return;
        std::sort(used_.begin(), used_.end(), [&](int a, int b) { const float x = heat_.now(a), y = heat_.now(b); return x > y || (x == y && a < b); });
        for (int e : used_) {
            if ((int) moves_.size() >= most) break;
            const int s = coldest(heat_.now(e)); if (s < 0) break;       // the others are colder still
            const int out = owner_[s]; owner_[s] = kReserved; busy_[e] = 1; if (out >= 0) { slot_of_[out] = -1; moves_.push_back({s, e, 1, gpu_.point(out, -1)}); } else moves_.push_back({s, e, 2, gpu_.copy(s, e)});
        }
    }
    int slot_of(int expert) const { return slot_of_[expert]; }           // where the table points to after everything that was submitted so far; negative: RAM
    size_t hits() const { return hits_; } size_t misses() const { return misses_; } size_t swaps() const { return swaps_; } int on_the_way() const { return (int) moves_.size(); }
private:
    static constexpr int kReserved = -2;
    struct Move { int slot, in, stage; uint64_t ticket; };
    /// a slot whose expert is clearly colder than `heat`: the coldest of 32 slots in a row, going round.  Looking at all of them every time would cost more than it brings
    int coldest(float heat) {
        int best = -1; float low = heat / gain_; const int n = (int) owner_.size();
        for (int i = 0; i < std::min(32, n); ++i) { const int s = hand_; hand_ = hand_ + 1 == n ? 0 : hand_ + 1; if (owner_[s] == -1) return s; if (owner_[s] < 0) continue; const float h = heat_.now(owner_[s]); if (h < low) low = h, best = s; }
        return best;
    }
    Gpu& gpu_; ExpertHeat heat_; std::vector<int> slot_of_, owner_; std::vector<uint8_t> busy_; std::vector<Move> moves_; std::vector<int> used_; float gain_; int hand_ = 0; size_t hits_ = 0, misses_ = 0, swaps_ = 0;
};

// ---------------------------------------------------------------------------------------------------- which experts did the step use?
struct UsageArgs {
    const int32_t *ids, *offsets;                                        // [layers][entries], [layers][entries + 1]: the lists that the router has written for each layer
    const int32_t* step;                                                 // device memory: a number that is one larger in every step, such as StepHead::steps behind step_accept
    uint32_t* seen;                                                      // [layers][experts]: gets that number for every expert that was used
    int layers, experts, entries, tokens;                                // entries: room per layer in the lists.  tokens: M * top, the last offset
};
/// for engines without a StepHead: a step number that a launch of one thread moves on, in front of note_usage
XE2_FN void tick_thread(int32_t* step) { sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(step), es::simd<int32_t, 1>(sync::ld<int32_t, 1>(reinterpret_cast<const uint8_t*>(step))[0] + 1)); sync::fence_out(); }
/// thread `layer` of a.layers threads
XE2_FN void note_usage_thread(const UsageArgs& a, int layer) {
    const int now = sync::ld<int32_t, 1>(reinterpret_cast<const uint8_t*>(a.step))[0]; const uint8_t *id = reinterpret_cast<const uint8_t*>(a.ids + (size_t) layer * a.entries), *off = reinterpret_cast<const uint8_t*>(a.offsets + (size_t) layer * (a.entries + 1)); uint32_t* const seen = a.seen + (size_t) layer * a.experts;
    for (int n = 0; n < a.entries && (int) sync::ld<int32_t, 1>(off + n * 4)[0] < a.tokens; ++n) sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(seen + (int) sync::ld<int32_t, 1>(id + n * 4)[0]), es::simd<uint32_t, 1>((uint32_t) now));
    sync::fence_out();
}

}  // namespace strata::xe2
