#pragma once

#include "strata/sycl_doorbell.hpp"
#include "strata/core/window_wait.hpp"
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels {
class Q4sHybridSum;

// The host still constructs the complete plan. In particular, a slot
// undergoing a refill cannot be consumed before the pool publishes it.
inline void q4s_read_plan(sycl::queue& queue, const uint32_t* flag, uint32_t sequence, uint32_t* record,
                          const int32_t* words, int32_t* output, int count) {
    const uint32_t limit = strata::spin_max(queue);
    queue.parallel_for(sycl::nd_range<1>{128, 128}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int tid = it.get_local_linear_id();
        if (tid == 0) {
            core::bounded_wait(flag, limit, record, core::kWaitPlan, sequence,
                [](const volatile uint32_t* p) { return strata::sys_load(p); },
                [](volatile uint32_t* p, uint32_t v) { strata::sys_store(p, v); }, [] {},
                [sequence](uint32_t v) { return v >= sequence; });
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        }
        it.barrier();
        for (int i = tid; i < count; i += 128) output[i] = strata::sys_load_mapped(words + i);
    });
}

// Each token has eight destination rows. GPU hits and CPU misses occupy
// disjoint rows, and the other producer's storage may still hold stale data.
inline void q4s_hybrid_sum(sycl::queue& queue, const float* hits, const float* misses,
                           const int32_t* dst, const int32_t* hit_count, const float* weights,
                           const float* shared, float* output, int rows) {
    constexpr unsigned width = 2048 / 4;
    const auto* gpu = reinterpret_cast<const sycl::float4*>(hits);
    const auto* host = reinterpret_cast<const sycl::float4*>(misses);
    const auto* add = reinterpret_cast<const sycl::float4*>(shared);
    auto* out = reinterpret_cast<sycl::float4*>(output);
    queue.parallel_for<Q4sHybridSum>(sycl::nd_range<1>{rows * width, 32},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const unsigned index = it.get_global_linear_id();
            const unsigned token = index / width, col = index % width;
            unsigned mask = 0xffffu;
            const int count = *hit_count;
            if (count < rows * 8) {
                const auto sg = it.get_sub_group();
                const int lane = sg.get_local_linear_id();
                const unsigned bit = lane < count ? 1u << dst[lane] : 0;
                mask = sycl::reduce_over_group(sg, bit, sycl::bit_or<unsigned>());
            }
            // Match copy_rows_from_mapped + moe_hit_add + native_moe_combine.
            // Round the first product, then add the remaining ranks in order.
            sycl::float4 acc(0.f);
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const unsigned rank = token * 8 + e;
                const unsigned offset = rank * width + col;
                const sycl::float4 x = (mask >> rank) & 1u
                    ? gpu[offset] + 0.f : strata::load_mapped_float4(host + offset);
                const float gate = weights[rank];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[j] = e == 0 ? x[j] * gate : sycl::fma(x[j], gate, acc[j]);
            }
            out[index] = acc + add[index];
        });
}
} // namespace strata::kernels
