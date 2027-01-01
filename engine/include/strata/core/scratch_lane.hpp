// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/scratch_lane.hpp - which of two prompt units on one card the calling thread works for.
//
// A scratch buffer that exists once per device is safe while the device reads its prompt on one stream.  With
// STRATA_PP_TWIN two units read two chunks of a prompt on the same card at the same time, each on a stream of its own,
// so every such buffer the GPU WRITES (and every event the two would record) needs one copy per unit.  The tables are
// 64 wide and a machine has far fewer than 32 cards: the second unit (lane 1) takes slot dev + 32.  The lane belongs to
// the host thread, as the second unit runs on a thread of its own (Prefill::run_impl sets it).  Lane 0 is the default:
// every index is what it was.  Tables that only remember a card's properties keep the device as their index.
#pragma once
#define STRATA_SCRATCH_LANE_HPP 1

namespace strata::core {

constexpr int kScratchLaneStride = 32;

inline int& scratch_lane_ref() {
    static thread_local int lane = 0;
    return lane;
}
inline int scratch_lane() { return scratch_lane_ref(); }

/// The slot of device `dev` in a per-device table of `slots` entries, for the calling thread's lane.
inline int scratch_slot(int dev, int slots = 64) {
    const int s = dev + kScratchLaneStride * scratch_lane();
    return dev >= 0 && dev < kScratchLaneStride && s < slots ? s : dev;
}

/// The calling thread's lane while alive.
class ScratchLane {
public:
    explicit ScratchLane(int lane) : before_(scratch_lane()) { scratch_lane_ref() = lane; }
    ~ScratchLane() { scratch_lane_ref() = before_; }
    ScratchLane(const ScratchLane&) = delete;
    ScratchLane& operator=(const ScratchLane&) = delete;

private:
    int before_;
};

}  // namespace strata::core
