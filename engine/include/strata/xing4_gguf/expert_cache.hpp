// Xing4.0-29B-A4B's per-layer expert cache layout and automatic slot count, as rules with a test.
//
// The routed experts live in one arena per routed layer: gate, up and down for `slots` experts, each section
// 256-byte aligned.  The grouped kernels address an expert as `arena + slot * stride` (with `up_at` / `down_at`
// for the other two sections), so the slot count changes the arena's size, never the arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::xing4_0 {

struct ExpertArenaLayout {
    std::size_t gate_one = 0;   ///< one expert's rows in gate/up/down, in the arena's quantised bytes
    std::size_t up_one = 0;
    std::size_t down_one = 0;
    std::size_t up_at = 0;      ///< byte offset of the up section inside the arena
    std::size_t down_at = 0;
    std::size_t arena_bytes = 0;
    int slots = 0;
};

struct ExpertSlotOffset {
    std::size_t gate = 0;
    std::size_t up = 0;
    std::size_t down = 0;
};

inline std::size_t align_256(std::size_t n) { return (n + 255u) & ~std::size_t(255u); }

inline ExpertArenaLayout expert_arena_layout(std::size_t gate_one, std::size_t up_one, std::size_t down_one,
                                             int slots) {
    ExpertArenaLayout l;
    l.gate_one = gate_one;
    l.up_one = up_one;
    l.down_one = down_one;
    l.up_at = align_256(gate_one * (std::size_t) slots);
    l.down_at = align_256(l.up_at + up_one * (std::size_t) slots);
    l.arena_bytes = align_256(l.down_at + down_one * (std::size_t) slots);
    l.slots = slots;
    return l;
}

/// The three byte offsets the grouped kernels read for `slot` (0 <= slot < layout.slots).
inline ExpertSlotOffset expert_slot_offset(const ExpertArenaLayout& l, int slot) {
    ExpertSlotOffset o;
    o.gate = (std::size_t) slot * l.gate_one;
    o.up = l.up_at + (std::size_t) slot * l.up_one;
    o.down = l.down_at + (std::size_t) slot * l.down_one;
    return o;
}

/// Automatic slots per routed layer from the VRAM free after the non-expert weights.  `reserve_bytes` is what
/// must stay free (prompt arena + safety), and `slot_bytes_per_layer * routed_layers` is one slot for every
/// layer.  Clamped to [min_slots, max_slots] as the automatic plan requires; 0 when it cannot be computed.
inline int auto_expert_cache_slots(std::uint64_t free_bytes, std::uint64_t reserve_bytes,
                                   std::uint64_t slot_bytes_per_layer, int routed_layers, int min_slots = 32,
                                   int max_slots = 64) {
    if (slot_bytes_per_layer == 0 || routed_layers <= 0 || min_slots < 1 || max_slots < min_slots) return 0;
    const std::uint64_t bytes_per_slot = slot_bytes_per_layer * (std::uint64_t) routed_layers;
    const std::uint64_t room = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0;
    std::uint64_t slots = room / bytes_per_slot;
    if (slots < (std::uint64_t) min_slots) slots = (std::uint64_t) min_slots;
    if (slots > (std::uint64_t) max_slots) slots = (std::uint64_t) max_slots;
    return (int) slots;
}

}  // namespace strata::xing4_0
