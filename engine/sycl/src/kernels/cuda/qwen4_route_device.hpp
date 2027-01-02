// Strata cleanroom SYCL sub-group top-K softmax MoE router and resident plan builder.
// 100% Strata-native implementation using standard SYCL sub-group collectives.
#pragma once

#include <sycl/sycl.hpp>
#include "strata/kernels/native_router.hpp"
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels::router_device {

// Cleanroom SYCL sub-group reductions.
inline float warp_sum(float v) {
    return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), v, sycl::plus<float>());
}

inline float warp_max(float v) {
    return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), v, sycl::maximum<float>());
}

// Cleanroom sub-group softmax + top-K expert selection over NE experts (32-lane sub-group).
#ifdef STRATA_Q4_LITE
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

// Return the top eight probabilities for one 256-expert row. The lanes
// start with eight values each. Merging pairs of sorted lists discards
// the lower half, leaving four, two, then one value per lane.
inline bool packed_top8(sycl::sub_group sg, int lane, const float* values, int32_t* ids, float* weights) {
    auto pair = [](float& a, float& b) {
        const float x = a, y = b;
        a = sycl::max(x, y);
        b = sycl::min(x, y);
    };
    auto fold = [&](float value, int mask, bool lower) {
        const auto other = sycl::permute_group_by_xor(sg, value, mask);
        return lower ? sycl::min(value, other) : sycl::max(value, other);
    };

    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = values[i];
    pair(x[0], x[2]); pair(x[1], x[3]); pair(x[4], x[6]); pair(x[5], x[7]);
    pair(x[0], x[4]); pair(x[1], x[5]); pair(x[2], x[6]); pair(x[3], x[7]);
    pair(x[0], x[1]); pair(x[2], x[3]); pair(x[4], x[5]); pair(x[6], x[7]);
    pair(x[2], x[4]); pair(x[3], x[5]);
    pair(x[1], x[4]); pair(x[3], x[6]);
    pair(x[1], x[2]); pair(x[3], x[4]); pair(x[5], x[6]);

    // Compare complementary ranks from opposite lists, then merge the
    // eight survivors in bitonic order. Reverse the second list locally.
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        a[j] = sycl::max(x[j], sycl::permute_group_by_xor(sg, x[7 - j], 1));
    float b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        b[j] = fold(lane & 1 ? a[3 - j] : a[j], 1, lane & 1);
    pair(b[0], b[2]); pair(b[1], b[3]);
    pair(b[0], b[1]); pair(b[2], b[3]);

    const auto left = sycl::max(b[0], sycl::permute_group_by_xor(sg, b[3], 3));
    const auto right = sycl::max(b[1], sycl::permute_group_by_xor(sg, b[2], 3));
    const int group = lane ^ (lane >> 1);
    float u = fold(lane & 2 ? right : left, 1, group & 1);
    float v = fold(lane & 2 ? left : right, 1, group & 1);
    u = fold(u, 3, lane & 2);
    v = fold(v, 3, lane & 2);
    pair(u, v);

    // The three rank bits now live in the parity of lane bits 0..2,
    // 1..2, and bit 2 respectively. XOR 1, 3 and 6 flip one rank bit
    // each. XOR 4 reverses a list for the next merge.
    float winner = sycl::max(u, sycl::permute_group_by_xor(sg, v, 6));
#pragma unroll
    for (int span = 8; span <= 32; span *= 2) {
        if (span > 8)
            winner = sycl::max(winner, sycl::permute_group_by_xor(sg, winner, span / 2 + 4));
        winner = fold(winner, 1, (group ^ (lane >> 2)) & 1);
        winner = fold(winner, 3, group & 2);
        winner = fold(winner, 6, lane & 4);
    }

    // Broadcast each sorted score and find its lowest original index.
    // When it occurs twice inside the top eight, let the ordered path
    // disambiguate the repeated winners. A tie for eighth alone is safe.
    constexpr int source[8] = {0, 6, 3, 5, 1, 7, 2, 4};
    bool unique = true;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float score = sycl::group_broadcast(sg, winner, source[k]);
        int first = 256;
#pragma unroll
        for (int i = 7; i >= 0; --i)
            if (values[i] == score) first = lane + 32 * i;
        ids[k] = sycl::reduce_over_group(sg, first, sycl::minimum<int>());
        weights[k] = score;
        unique &= ids[k] < 256 && (k == 0 || score != weights[k - 1]);
    }
    return unique;
}

#endif
// Each lane owns NE/32 strided experts (lane + 32 * slot). Ties break deterministically to
// the smaller expert index. Output weights are renormalized over the K selected experts.
#ifdef STRATA_Q4_LITE
template <int NE, int K, bool Packed = false>
#else
template <int NE, int K>
#endif
inline void route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
#ifdef STRATA_Q4_LITE
                      float* __restrict__ weights, int lane, Picks* packed = nullptr) {
#else
                      float* __restrict__ weights, int lane) {
#endif
    static_assert(NE % 32 == 0 && NE / 32 <= 16, "NE must be a multiple of 32 (<= 512)");
    constexpr int kPerLane = NE / 32;
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

    float vals[kPerLane];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < kPerLane; ++s) {
        const float v = logits[lane + 32 * s];
        vals[s] = v;
        if (v > local_max) local_max = v;
    }
    const float row_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());

    float local_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kPerLane; ++s) {
        vals[s] = sycl::exp(vals[s] - row_max);
        local_sum += vals[s];
    }
    const float inv_sum = 1.0f / sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
#pragma unroll
    for (int s = 0; s < kPerLane; ++s) {
        vals[s] *= inv_sum;
    }

    int32_t picked_id[K];
    float picked_w[K];
    float top_sum = 0.0f;

#ifdef STRATA_Q4_LITE
    bool selected = false;
    if constexpr (Packed) {
        static_assert(NE == 256 && K == 8);
        selected = packed_top8(sg, lane, vals, picked_id, picked_w);
    }
    if (!selected) {
#pragma unroll (Packed ? 1 : K)
        for (int r = 0; r < K; ++r) {
            float best_v = -FLT_MAX;
            int best_s = 0;
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
            for (int s = 0; s < kPerLane; ++s) {
                if (vals[s] > best_v) {
                    best_v = vals[s];
                    best_s = s;
                }
            }
            const float win_v = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
            const int cand_idx = (best_v == win_v) ? (lane + 32 * best_s) : NE;
            const int win_idx = sycl::reduce_over_group(sg, cand_idx, sycl::minimum<int>());

            if constexpr (Packed) {
#else
    for (int r = 0; r < K; ++r) {
        float best_v = -FLT_MAX;
        int best_s = 0;
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for (int i = 0; i < kPerLane; ++i)
                    if (lane + 32 * i == win_idx) vals[i] = -FLT_MAX;
            } else if ((win_idx & 31) == lane) {
                vals[win_idx >> 5] = -FLT_MAX;
            }
            picked_id[r] = win_idx;
            picked_w[r] = win_v;
        }
    }
#pragma unroll
    for (int r = 0; r < K; ++r) top_sum += picked_w[r];

    if (lane == 0) {
        if constexpr (NE == 256 && K == 8) {
            if (packed) {
                Picks ranks{};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ranks.first |= unsigned(picked_id[r]) << (8 * r);
                    ranks.last |= unsigned(picked_id[4 + r]) << (8 * r);
                }
                *packed = ranks;
#else
        for (int s = 0; s < kPerLane; ++s) {
            if (vals[s] > best_v) {
                best_v = vals[s];
                best_s = s;
#endif
            }
        }
#ifndef STRATA_Q4_LITE
        const float win_v = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
        const int cand_idx = (best_v == win_v) ? (lane + 32 * best_s) : NE;
        const int win_idx = sycl::reduce_over_group(sg, cand_idx, sycl::minimum<int>());

        if ((win_idx & 31) == lane) {
            vals[win_idx >> 5] = -FLT_MAX;
        }
        picked_id[r] = win_idx;
        picked_w[r] = win_v;
        top_sum += win_v;
    }

    if (lane == 0) {
#endif
        const float renorm = top_sum > 0.0f ? (1.0f / top_sum) : 0.0f;
#pragma unroll
        for (int r = 0; r < K; ++r) {
            ids[r] = picked_id[r];
            weights[r] = picked_w[r] * renorm;
        }
    }
}

inline unsigned long long slot_address(const Qwen4RoutePlan& plan, int32_t slot) {
    const size_t off = plan.offsets ? static_cast<size_t>(plan.offsets[slot])
                                    : static_cast<size_t>(slot) * static_cast<size_t>(plan.blob_bytes);
    return reinterpret_cast<unsigned long long>(plan.cache_base + off);
}

// Single-row Qwen4 (256 experts, top-8) fused route + resident plan builder.
// The 8 chosen experts in one row are distinct, so the plan has 8 singleton groups.
inline void plan_one(const float* __restrict__ logits, int32_t* __restrict__ ids,
                     float* __restrict__ weights, const Qwen4RoutePlan& plan,
                     sycl::nd_item<3> it) {
    const int lane = static_cast<int>(it.get_local_id(2));
    auto sg = it.get_sub_group();
    route_row<256, 8>(logits, ids, weights, lane);
    sycl::group_barrier(sg);

    int32_t* const pl = plan.storage;
    const long long capx = plan.capacity;
    int32_t* const start = pl + 4;
    int32_t* const dst = start + capx + 1;
    int32_t* const tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* const ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* const start2 = pl + ptr_off + 4 * capx;

    int32_t slot = -1;
    int bad = 0;
    if (lane < 8) {
        const int32_t eid = ids[lane];
        slot = (eid >= 0 && eid < 256) ? plan.residency[eid] : -1;
        bad = (slot < 0) ? 1 : 0;
    }
    if (sycl::any_of_group(sg, bad != 0)) {
        if (lane == 0) {
            pl[0] = 0;
            pl[1] = 0;
            pl[2] = 0;
            if (plan.error != nullptr) {
                *plan.error = 1u;
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            }
        }
        return;
    }
    if (lane < 8) {
        ptr[lane] = slot_address(plan, slot);
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        pl[0] = 8;
        pl[1] = 8;
        pl[2] = 0;
    }
}

// Multi-row Qwen4 (1..8 rows, 256 experts, top-8) fused route + stable first-occurrence plan.
// Work-group geometry: {1, rows, 32} (one 32-lane sub-group per row).
inline void plan_many(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights, int rows, const Qwen4RoutePlan& plan,
                      sycl::nd_item<3> it, int* selected, int* prefix) {
    const int row = static_cast<int>(it.get_local_id(1));
    const int lane = static_cast<int>(it.get_local_id(2));
    const int tid = row * 32 + lane;
    const int n = rows * 8;

    route_row<256, 8>(logits + static_cast<size_t>(row) * 256,
                      ids + static_cast<size_t>(row) * 8,
                      weights + static_cast<size_t>(row) * 8, lane);
    sycl::group_barrier(it.get_group());

    if (lane < 8) {
        selected[row * 8 + lane] = ids[row * 8 + lane];
    }
    sycl::group_barrier(it.get_group());

    int32_t* const pl = plan.storage;
    const long long capx = plan.capacity;
    int32_t* const start = pl + 4;
    int32_t* const dst = start + capx + 1;
    int32_t* const tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* const ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* const start2 = pl + ptr_off + 4 * capx;

    // Check residency across all n entries (n <= 64).
    int32_t eid = -1;
    int32_t slot = -1;
    bool missing = false;
    if (tid < n) {
        eid = selected[tid];
        slot = (eid >= 0 && eid < 256) ? plan.residency[eid] : -1;
        missing = (slot < 0);
    }
    if (sycl::any_of_group(it.get_group(), missing)) {
        if (tid == 0) {
            pl[0] = 0;
            pl[1] = 0;
            pl[2] = 0;
            if (plan.error != nullptr) {
                *plan.error = 1u;
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            }
        }
        return;
    }

    // Group entries by first occurrence, preserving exact resident_plan_kernel ordering.
    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (selected[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid);
    const int my_pack = is_first ? ((count_same << 16) | 1) : 0;
    if (tid < n) {
        prefix[tid] = my_pack;
    }
    sycl::group_barrier(it.get_group());

    // Exclusive prefix sum over prefix[0..n-1] (n <= 64): simple & exact on tid == 0.
    int total_packed = 0;
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < n; ++i) {
            const int v = prefix[i];
            prefix[i] = acc;
            acc += v;
        }
        total_packed = acc;
    }
    sycl::group_barrier(it.get_group());

    if (is_first) {
        const int tot = prefix[tid];
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = slot_address(plan, slot);
        start[grp_idx] = ent_start;
    }
    if (tid < n) {
        const int out_idx = (prefix[first_j] >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    if (tid == 0) {
        const int groups = total_packed & 0xffff;
        start[groups] = n;
        start2[0] = n;
        pl[0] = groups;
        pl[1] = n;
        pl[2] = 0;
    }
}

#ifdef STRATA_Q4_LITE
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

inline void packed_plan(sycl::nd_item<3> item, const float* logits, int32_t* ids, float* weights,
                 int rows, const Qwen4RoutePlan& plan, Tile& tile) {
    const auto sg = item.get_sub_group();
    const unsigned row = sg.get_group_linear_id();
    // Use the same normalized weights and tie breaking as the standalone router.
    route_row<256, 8, true>(logits + row * 256, ids + row * 8, weights + row * 8,
                      int(sg.get_local_linear_id()), &tile.picks[row]);
    item.barrier(sycl::access::fence_space::local_space);
    if (row != 0) return;

    // A short window fits one entry per lane. The wide plan below
    // needs two entries per lane to handle all 64 selections.
    if (rows <= 4) {
        const unsigned lane = sg.get_local_linear_id(), source = lane / 8;
        const bool live = source < unsigned(rows);
        const unsigned id = live ? tile.picks[source].id(lane % 8) : 0;
        const int slot = live ? plan.residency[id] : 0;
        if (unavailable(sg, slot, plan)) return;
        const Output out(plan);
        if (rows == 1) {
            if (lane < 8) {
                out.address[lane] = slot_address(plan, slot);
                out.start[lane] = lane;
                out.entry[lane] = lane;
                out.token[lane] = 0;
            }
            if (!lane) out.publish(8, 8);
            return;
        }
        Matches match;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            if (t < rows) match.append(t, tile.picks[t], id * 0x01010101u);
        const unsigned count = live ? match.contribution((1u << source) - 1) : 0;
        const unsigned offset = sycl::exclusive_scan_over_group(sg, count, sycl::plus<unsigned>());
        if (lane == 31) out.publish((offset + count) >> 16, 8 * rows);
        if (count) match.emit(out, offset, slot_address(plan, slot));
        return;
    }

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

#endif
}  // namespace strata::kernels::router_device
