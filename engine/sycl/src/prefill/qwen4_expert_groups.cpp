// Build a single device-side plan for the two resident GGUF projections.
#include "bmg_direct_experts.hpp"
#include "strata/kprof.hpp"

namespace strata::prefill::bmg_direct {
DeviceBatch group_qwen4(sycl::queue& q, const Qwen4Blobs& blobs, size_t up_offset, size_t down_offset,
                   const int32_t* ids, const uint16_t* input, uint16_t* sorted_input, uint16_t* hidden,
                   float* output, int32_t* slots, int tokens, void* workspace, size_t bytes, int64_t* resident_groups,
                   bool half_down) {
    constexpr int experts = 256, k = 8, width = 2048, ff = 512;
    // Expert::output is float-addressed. In the compact path one float
    // of capacity stores two consecutive FP16 features.
    const int pitch = half_down ? width / 2 : width;
    const int tile = tokens >= 2048 ? 64 : 32;
    if (tokens < 1 || tokens > 262144) return {};
    constexpr int partitions = 32;
    const int entries = tokens * k;
    const int step = (entries + partitions - 1) / partitions;
    const int capacity = (entries + tile - 1) / tile + experts - 1;
    const size_t need = experts * sizeof(Expert) + capacity * sizeof(ExpertTile) +
                        (partitions * experts + 1) * sizeof(int);
    if (!workspace || bytes < need) return {};
    auto* desc = static_cast<Expert*>(workspace);
    auto* tiles = reinterpret_cast<ExpertTile*>(desc + experts);
    auto* counts = reinterpret_cast<int*>(tiles + capacity);
    auto* tile_count = counts + partitions * experts;
    // Use one local histogram per contiguous slice of routes. The ordinal
    // from its increment is also the row offset within this slice.
    using LocalAdd = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;
    strata::kprof::kp(q, __FILE__, "expert_group_count", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(experts, h);
        h.parallel_for(sycl::nd_range<1>{partitions * experts, experts}, [=](sycl::nd_item<1> it) {
            const int part = it.get_group(0), e = it.get_local_id(0);
            hist[e] = 0;
            it.barrier(sycl::access::fence_space::local_space);
            for (int i = e; i < step; i += experts) {
                const int entry = part * step + i;
                if (entry < entries) slots[entry] = LocalAdd(hist[ids[entry]]).fetch_add(1);
            }
            it.barrier(sycl::access::fence_space::local_space);
            counts[part * experts + e] = hist[e];
        });
    });
    // Convert the histogram to bases in the sorted image. The gather
    // can then place every row without contended global atomics.
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(sycl::nd_range<1>{experts, experts}, [=](sycl::nd_item<1> it) {
        const int e = it.get_local_linear_id();
        int rows = 0;
#pragma unroll
        for (int j = 0; j < partitions; ++j) rows += counts[j * experts + e];
        const int nt = (rows + tile - 1) / tile;
        const int begin = sycl::exclusive_scan_over_group(it.get_group(), rows, sycl::plus<int>());
        const int first = sycl::exclusive_scan_over_group(it.get_group(), nt, sycl::plus<int>());
        const auto* blob = blobs.cache + size_t(blobs.cache_lines[e]) * 64;
        desc[e] = {sorted_input + size_t(begin) * width, blob, blob + up_offset, blob + down_offset,
                   hidden + size_t(begin) * ff, output + size_t(begin) * pitch, rows};
        for (int j = 0; j < nt; ++j) tiles[first + j] = {e, j * tile};
        int offset = begin;
#pragma unroll
        for (int j = 0; j < partitions; ++j) {
            const int n = counts[j * experts + e];
            counts[j * experts + e] = offset;
            offset += n;
        }
        const int active = sycl::reduce_over_group(it.get_group(), int(rows != 0), sycl::plus<int>());
        if (e == experts - 1) {
            *tile_count = first + nt;
            *resident_groups += active;
        }
    });
    using Block = sycl::vec<uint32_t, 8>;
    constexpr size_t lanes = 128;
    static_assert(width / 16 == lanes);
    strata::kprof::kp(q, __FILE__, "expert_group_gather", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> destinations(k, h);
        h.parallel_for(sycl::nd_range<1>{size_t(tokens) * lanes, lanes},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int token = it.get_group(0), lane = it.get_local_id(0);
                if (lane < k) {
                    const int entry = token * k + lane;
                    const int base = counts[entry / step * experts + ids[entry]];
                    slots[entry] = destinations[lane] = base + slots[entry];
                }
                it.barrier(sycl::access::fence_space::local_space);
                const Block value = reinterpret_cast<const Block*>(input)[token * lanes + lane];
                auto* out = reinterpret_cast<Block*>(sorted_input);
#pragma unroll
                for (int j = 0; j < k; ++j) out[destinations[j] * lanes + lane] = value;
            });
    });
    return {desc, tiles, tile_count, capacity, tile, half_down};
}
} // namespace strata::prefill::bmg_direct
