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
// Each lane owns NE/32 strided experts (lane + 32 * slot). Ties break deterministically to
// the smaller expert index. Output weights are renormalized over the K selected experts.
template <int NE, int K>
inline void route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights, int lane) {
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

#pragma unroll
    for (int r = 0; r < K; ++r) {
        float best_v = -FLT_MAX;
        int best_s = 0;
#pragma unroll
        for (int s = 0; s < kPerLane; ++s) {
            if (vals[s] > best_v) {
                best_v = vals[s];
                best_s = s;
            }
        }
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

}  // namespace strata::kernels::router_device
