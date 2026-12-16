#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

namespace strata::kernels {
// A Qwen4 GDN layer feeds its QKV and gate projections the same 64 Q8_1 blocks
// per token. Keep the two signed 16-element sums and both FP32 scales once.
// Adjacent lanes read adjacent entries when processing a Q5_K weight block.
struct Qwen4GdnQ5Input {
    sycl::int4 low[64], high[64];
    float low_scale[64], high_scale[64];
    int low_sum[64], high_sum[64];
};

static_assert(sizeof(Qwen4GdnQ5Input) == 3072);

// Use the same eligibility checks for the HC producer and the standalone conversion.
Qwen4GdnQ5Input* qwen4_gdn_q5_buffer(const void* x_q8_1, void* scratch, std::size_t scratch_bytes,
                                     int n_in, int qkv_rows, int gate_rows, int ncols, void* stream);
} // namespace strata::kernels
