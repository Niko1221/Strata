// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/native_router.hpp"
#include <cfloat>
#include <cmath>

namespace strata::kernels::router_device {
__dpct_inline__ float warp_sum(float value) {
#pragma unroll
    /*
    DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int mask = 16; mask; mask >>= 1) value +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            value, mask);
    return value;
}
__dpct_inline__ float warp_max(float value) {
#pragma unroll
    /*
    DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int mask = 16; mask; mask >>= 1) value = sycl::fmax(
        value,
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            value, mask));
    return value;
}
/*
DPCT1110: The total declared local variable size in device function route
exceeds 128 bytes and may cause high register pressure. Consult with your
hardware vendor to find the total register size available and adjust the code,
or use smaller sub-group size to avoid high register pressure.
*/
template <int NE, int K = 10>   // SYCL port: 512 (canonical) or 256 (Coder / Qwen4) experts, 32 lanes x NE/32 values
__dpct_inline__ int route_row(const float* logits, int32_t* ids, float* weights, int lane) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    float values[NE / 32];
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) values[i] = logits[lane + i * 32];
    // A row is one subgroup. The legacy launcher has idle subgroups in the same workgroup.
    sycl::group_barrier(item_ct1.get_sub_group());
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) maximum = sycl::max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        values[i] = sycl::native::exp(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        values[i] *= reciprocal;
        if (sycl::isnan(values[i])) values[i] = -FLT_MAX;
    }
    int selected_id = -1;
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < NE / 32; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                best, mask);
            const int other_id = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                expert, mask);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; selected_id = expert; }
    }
    selected_sum = sycl::max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
    return selected_id;
}
// Called by precisely one complete SIMD32 subgroup per resident-plan row.
__dpct_inline__ void plan_one(const float* logits, int32_t* ids, float* weights,
                             const Qwen4RoutePlan& plan, sycl::nd_item<3> it) {
    const int lane = it.get_local_id(2);
    const int expert = route_row<256, 8>(logits, ids, weights, lane);
    const int slot = lane < 8 ? plan.residency[expert] : 0;
    auto* counts = plan.storage;
    if (sycl::any_of_group(it.get_sub_group(), slot < 0)) {
        if (lane == 0) {
            counts[0] = counts[1] = counts[2] = 0;
            *plan.error = 1;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        }
        return;
    }
    auto* start = counts + 4;
    auto* dst = start + plan.capacity + 1;
    auto* tok = dst + plan.capacity;
    const auto pointer_offset = (4 + plan.capacity + 1 + 2 * plan.capacity + 1) & ~1LL;
    auto* ptr = reinterpret_cast<unsigned long long*>(counts + pointer_offset);
    if (lane < 8) {
        const size_t off = plan.offsets ? plan.offsets[slot] : size_t(slot) * plan.blob_bytes;
        ptr[lane] = reinterpret_cast<unsigned long long>(plan.cache_base + off);
        start[lane] = dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        counts[0] = counts[1] = start[8] = 8;
        counts[2] = 0;
        counts[pointer_offset + 4 * plan.capacity] = 8;
    }
}
__dpct_inline__ void plan_many(const float* logits, int32_t* ids, float* weights, int rows,
                              const Qwen4RoutePlan& plan, sycl::nd_item<3> it, int* selected, int* prefix) {
    const int lane=it.get_local_linear_id()%32, row=it.get_local_linear_id()/32;
    // In the combined kernel all eight subgroups reach each workgroup
    // collective. Only actual token rows participate in their subgroup top-k.
    if (row<rows) {
        const int expert=route_row<256,8>(logits+row*256,ids+row*8,weights+row*8,lane);
        if (lane<8) selected[row*8+lane]=expert;
    }
    it.barrier(sycl::access::fence_space::local_space);

    const int i = it.get_local_linear_id(), n = rows * 8;
    const int id = i < n ? selected[i] : -1;
    const int slot = i < n ? plan.residency[id] : 0;
    auto* counts = plan.storage;
    if (sycl::any_of_group(it.get_group(), slot < 0)) {
        if (i == 0) {
            counts[0] = counts[1] = counts[2] = 0;
            *plan.error = 1;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        }
        return;
    }
    int first = i, count = 0, rank = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            if (selected[j] == id) {
                first = sycl::min(first, j);
                ++count;
                rank += j < i;
            }
        }
    }
    const bool leader = i < n && first == i;
    const int contribution = leader ? ((count << 16) | 1) : 0;
    const int previous = sycl::exclusive_scan_over_group(it.get_group(), contribution, sycl::plus<int>());
    if (i < n) prefix[i] = previous;
    it.barrier(sycl::access::fence_space::local_space);
    if (i >= n) return;
    auto* start = counts + 4;
    auto* dst = start + plan.capacity + 1;
    auto* tok = dst + plan.capacity;
    const auto ptr_offset = (4 + plan.capacity + 1 + 2 * plan.capacity + 1) & ~1LL;
    auto* ptr = reinterpret_cast<unsigned long long*>(counts + ptr_offset);
    if (leader) {
        const int group_index = previous & 0xffff;
        start[group_index] = previous >> 16;
        const size_t offset = plan.offsets ? plan.offsets[slot] : size_t(slot) * plan.blob_bytes;
        ptr[group_index] = reinterpret_cast<unsigned long long>(plan.cache_base + offset);
    }
    const int output = (prefix[first] >> 16) + rank;
    dst[output] = i;
    tok[output] = i / 8;
    if (i == n - 1) {
        counts[0] = (previous + contribution) & 0xffff;
        counts[1] = start[counts[0]] = n;
        counts[2] = 0;
        counts[ptr_offset + 4 * plan.capacity] = n;
    }
}
} // namespace strata::kernels::router_device
