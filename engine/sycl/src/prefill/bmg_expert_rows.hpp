#pragma once
#include "strata/sycl_queue.hpp"
#include "../bmg_prefill_options.hpp"
#include "../qwen4_bmg.hpp"
#include "strata/kprof.hpp"
#include <cstdint>
#include <cstdlib>
#include <sycl/sycl.hpp>

namespace strata::prefill::bmg_rows {

// Offsetting each sorted row by its expert's prefix leaves the upper half
// of every expert interval available for FP32 gate/up scratch.
template<bool InDown, int Width = 2560, int Experts = 10, int Lanes = 64>
inline void copy_expert_rows(sycl::queue& queue, const uint16_t* input, const int32_t* slot, uint16_t* output,
                             int64_t tokens, const int32_t* ids, const int32_t* starts) {
    using Block = sycl::vec<uint32_t, 8>;
    constexpr int blocks_per_row = Width / 16;
    const auto* source = reinterpret_cast<const Block*>(input);
    auto* destination = reinterpret_cast<Block*>(output);
    strata::kprof::kp(&queue, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::nd_range<1>{size_t(tokens) * Lanes, Lanes}, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int token = item.get_group(0);
            int slots[Experts];
#pragma unroll
            for (int i = 0; i < Experts; ++i) {
                const int j = token * Experts + i;
                slots[i] = slot[j];
                if constexpr (InDown) slots[i] += starts[ids[j]];
            }
#pragma unroll
            for (int column = item.get_local_id(0); column < blocks_per_row; column += Lanes) {
                const Block value = source[token * blocks_per_row + column];
#pragma unroll
                for (int i = 0; i < Experts; ++i) destination[slots[i] * blocks_per_row + column] = value;
            }
        });
}

// The routing table assigns a distinct row to every token and expert.
// Load each token segment once and copy its bits to those rows.
inline bool scatter_expert_rows(sycl::queue& queue, const uint16_t* input, const int32_t* slot,
                                uint16_t* output, int64_t tokens, int64_t experts, int64_t width, bool qwen4_grouped = false) {
    const bool standard = experts == 10 && width == 2560;
    const bool qwen4 = qwen4_grouped && experts == 8 && width == 2048 && tokens >= 3071 && tokens <= 4096;
    if (!strata::bmg::experts_enabled() || tokens < 1 || tokens > 8192 || (!standard && !qwen4) ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 31u) ||
        queue.get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
    const auto device = queue.get_device();
    if (strata::intel_gpu_gen(device) != strata::IntelGpuGen::Battlemage) return false;

    if (qwen4) {
        if (!strata::qwen4_bmg::supported(device)) return false;
        copy_expert_rows<false, 2048, 8, 128>(queue, input, slot, output, tokens, nullptr, nullptr);
    } else {
        copy_expert_rows<false>(queue, input, slot, output, tokens, nullptr, nullptr);
    }
    return true;
}
}  // namespace strata::prefill::bmg_rows
