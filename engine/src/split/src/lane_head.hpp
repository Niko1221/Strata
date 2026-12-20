#pragma once
#include <cstdint>

namespace lane_head {
constexpr int max_cards = 4;  // STRATA_SPLIT_CARDS
constexpr int top = 16;
inline int owner(int lane, int owners) { return lane % owners; }

// Preserve original draft order for ties. Candidate index is the final tie
// breaker for repeated invalid entries (e.g. an exhausted local selector).
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool before(float a, int slot_a, int i, float b, int slot_b, int j) {
    if (a != a) return b != b && i < j;
    if (b != b) return true;
    if (a != b) return a > b;
    return slot_a == slot_b ? i < j : slot_a < slot_b;
}

// Host-side descriptor, consumed while recording the graph.
struct Outputs { void* stream; float* values; int32_t* tokens; const int32_t* vocab; };
}  // namespace lane_head
