#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "strata/kernels/native_router.hpp"

namespace strata::kernels::qwen4_dispatch {

// One SIMD32 subgroup per token. The resident verifier has at most eight
// tokens and chooses eight distinct experts from 256 for each token.
struct Picks {
    uint32_t first, last;

    unsigned id(unsigned rank) const {
        return ((rank < 4 ? first : last) >> (8 * (rank % 4))) & 255;
    }
};

struct Tile {
    Picks picks[8];
};

inline float sum_columns(sycl::sub_group sg, float local) {
#pragma unroll
    for (int distance = 16; distance; distance /= 2)
        local += sycl::permute_group_by_xor(sg, local, distance);
    return local;
}

// Nonnegative probabilities are ordered by their FP32 bits. Add one
// so a zero probability still outranks an already selected expert.
inline Picks select(sycl::sub_group sg, const float* logits, int32_t* ids, float* weights) {
    const unsigned lane = sg.get_local_linear_id();
    float score[8];
    float peak = logits[lane];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        score[j] = logits[32 * j + lane];
        peak = sycl::fmax(peak, score[j]);
    }
    peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>{});
    float total = 0;
#pragma unroll
    for (auto& value : score) {
        value = sycl::native::exp(value - peak);
        total += value;
    }
    const float scale = 1.0f / sum_columns(sg, total);
    uint32_t key[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const uint32_t bits = sycl::bit_cast<uint32_t>(score[j] * scale);
        key[j] = bits + 1;
    }

    Picks picked{};
    float mass = 0, own = 0;
    int32_t expert = 0;
#pragma unroll
    for (unsigned rank = 0; rank < 8; ++rank) {
        uint32_t best = 0;
#pragma unroll
        for (const auto x : key) best = sycl::max(best, x);
        const auto win = sycl::reduce_over_group(sg, best, sycl::maximum<uint32_t>{});
        // Take the lowest expert index among all ties, including ties
        // created by rounding when the probabilities were normalized.
        unsigned candidate = 256;
#pragma unroll
        for (int j = 7; j >= 0; --j)
            if (key[j] == win) candidate = 32 * j + lane;
        const unsigned id = sycl::reduce_over_group(sg, candidate, sycl::minimum<unsigned>{});
        const float p = sycl::bit_cast<float>(win - 1);
        (rank < 4 ? picked.first : picked.last) |= id << (8 * (rank % 4));
        // Sum in the original expert columns, including when a single
        // column supplies several of the winners.
        if ((id & 31) == lane) mass += p;
        if (rank == lane) {
            own = p;
            expert = int32_t(id);
        }
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            if (id == 32 * j + lane) key[j] = 0;
    }
    const float inv = 1.0f / sycl::fmax(sum_columns(sg, mass), 0x1p-14f);
    if (lane < 8) {
        ids[lane] = expert;
        weights[lane] = own * inv;
    }
    return picked;
}

// Layout shared with resident_plan. Offsets are in 32-bit words except for
// the naturally aligned address table. Leave all unused capacity untouched.
struct Output {
    int32_t* counts;
    int32_t* start;
    int32_t* entry;
    int32_t* token;
    unsigned long long* address;
    int32_t* split;

    explicit Output(const Qwen4RoutePlan& plan) {
        counts = plan.storage;
        start = counts + 4;
        entry = start + plan.capacity + 1;
        token = entry + plan.capacity;
        // The plan begins on an eight-byte boundary. Round the number
        // of words before the addresses up to a whole pair.
        const auto words = 5 + 3 * plan.capacity;
        address = reinterpret_cast<unsigned long long*>(counts + words + (words & 1));
        split = reinterpret_cast<int32_t*>(address + 2 * plan.capacity);
    }

    void publish(int groups, int entries) const {
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        start[groups] = entries;
        *split = entries;
    }
};

inline uint64_t slot_address(const Qwen4RoutePlan& plan, int slot) {
    const auto delta = plan.offsets ? plan.offsets[slot] : uint64_t(slot) * plan.blob_bytes;
    return reinterpret_cast<uintptr_t>(plan.cache_base) + delta;
}

inline bool unavailable(sycl::sub_group sg, int slot, const Qwen4RoutePlan& plan) {
    if (!sycl::any_of_group(sg, slot < 0)) return false;
    if (sg.leader()) {
        plan.storage[0] = plan.storage[1] = plan.storage[2] = 0;
        if (plan.error) {
            *plan.error = 1;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        }
    }
    return true;
}

inline void one(sycl::sub_group sg, const float* logits, int32_t* ids, float* weights, const Qwen4RoutePlan& plan) {
    const auto picked = select(sg, logits, ids, weights);
    const unsigned rank = sg.get_local_linear_id();
    const int slot = rank < 8 ? plan.residency[picked.id(rank)] : 0;
    if (unavailable(sg, slot, plan)) return;
    const Output out(plan);
    if (sg.leader()) out.publish(8, 8);
    if (rank < 8) {
        out.start[rank] = out.entry[rank] = rank;
        out.token[rank] = 0;
        out.address[rank] = slot_address(plan, slot);
    }
}

// Each expert occurs at most once per token. A bit per token identifies
// the contributors and three bits per token give its rank in that row.
struct Matches {
    uint32_t tokens = 0;
    uint32_t ranks = 0;

    static uint32_t equal_bytes(uint32_t diff) {
        // Saturate each nonzero low seven bits into that byte's high bit.
        // The masked addition cannot carry into the next byte.
        constexpr uint32_t low = 0x7f7f7f7fu;
        return ~(((diff & low) + low) | diff | low);
    }

    void append(unsigned row, Picks block, uint32_t broadcast) {
        const auto lo = equal_bytes(block.first ^ broadcast);
        const auto hi = equal_bytes(block.last ^ broadcast);
        // An absent expert has no token bit, so its rank is immaterial.
        const unsigned position = sycl::ctz(lo | hi | 0x80000000u) / 8 + (hi ? 4 : 0);
        tokens |= uint32_t((lo | hi) != 0) << row;
        ranks |= position << (3 * row);
    }

    // A single prefix sum assigns both the stable expert index (high half)
    // and its contiguous output offset (low half). Neither can exceed 64.
    uint32_t contribution(unsigned before) const {
        return (tokens & before) || !tokens ? 0 : 0x10000u + sycl::popcount(tokens);
    }

    void emit(const Output& out, uint32_t prefix, uint64_t address) const {
        const unsigned group = prefix >> 16;
        unsigned dst = prefix & 65535;
        out.start[group] = dst;
        out.address[group] = address;
        for (uint32_t mask = tokens; mask; mask &= mask - 1) {
            const unsigned t = sycl::ctz(mask);
            out.entry[dst] = 8 * t + ((ranks >> (3 * t)) & 7);
            out.token[dst++] = t;
        }
    }
};

inline void many(sycl::nd_item<3> item, const float* logits, int32_t* ids, float* weights,
                 int rows, const Qwen4RoutePlan& plan, Tile& tile) {
    const auto sg = item.get_sub_group();
    const unsigned row = sg.get_group_linear_id();
    const auto picks = select(sg, logits + 256 * row, ids + 8 * row, weights + 8 * row);
    if (sg.leader()) tile.picks[row] = picks;
    item.barrier(sycl::access::fence_space::local_space);
    if (row != 0) return;

    // One lane handles two adjacent ranks. The first subgroup covers the
    // whole window and needs no further work-group synchronization.
    const unsigned lane = sg.get_local_linear_id();
    const unsigned source = lane / 4;
    const unsigned rank = (lane % 4) * 2;
    const bool live = source < static_cast<unsigned>(rows);
    const Picks pair = live ? tile.picks[source] : Picks{};
    const unsigned i = pair.id(rank), j = pair.id(rank + 1);
    const int a = live ? plan.residency[i] : 0;
    const int b = live ? plan.residency[j] : 0;
    if (unavailable(sg, sycl::min(a, b), plan)) return;

    Matches left, right;
    for (int t = 0; t < rows; ++t) {
        const auto block = tile.picks[t];
        left.append(t, block, 0x01010101u * i);
        right.append(t, block, 0x01010101u * j);
    }
    const unsigned before = (1u << source) - 1;
    const unsigned l = live ? left.contribution(before) : 0;
    const unsigned r = live ? right.contribution(before) : 0;
    const unsigned offset = sycl::exclusive_scan_over_group(sg, l + r, sycl::plus<unsigned>{});
    const Output out(plan);
    if (lane == 31) out.publish((offset + l + r) >> 16, 8 * rows);
    if (l) left.emit(out, offset, slot_address(plan, a));
    if (r) right.emit(out, offset + l, slot_address(plan, b));
}

}  // namespace strata::kernels::qwen4_dispatch
