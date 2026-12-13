#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels {

// Input channels are split across eight 64-column stripes of each 512-column
// panel. A SIMD16 lane owns four adjacent columns. Accumulate the two pairs
// separately so changing the lane assignment leaves the FP32 tree intact.
// One work-group (128 work-items) projects one output across the token window.
template <int Tokens>
inline void qwen4_bf16_project(sycl::nd_item<1> item, const float* input, int64_t input_pitch,
                              const uint16_t* weights, float* output, int64_t output_pitch,
                              sycl::local_accessor<float, 1> scratch) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    const auto sg = item.get_sub_group();
    const unsigned lane = sg.get_local_linear_id();
    const unsigned stripe = sg.get_group_linear_id();
    const unsigned first = 64 * stripe + 4 * lane;

    sycl::float2 dot[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) dot[t] = sycl::float2(0.0f);
#pragma unroll
    for (unsigned panel = 0; panel < 2048; panel += 512) {
        const unsigned k = panel + first;
        sycl::ushort4 bits;
        bits.load(0, weights + k);
        const auto w = (bits.convert<uint32_t>() << 16).as<sycl::float4>();
        const sycl::float2 left(w[0], w[2]), right(w[1], w[3]);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            sycl::float4 x;
            x.load(0, input + t * input_pitch + k);
            const auto a = sycl::fma(sycl::float2(x[0], x[2]), left, dot[t]);
            dot[t] = sycl::fma(sycl::float2(x[1], x[3]), right, a);
        }
    }

    // Combine the two pair positions only after each has crossed
    // all sixteen lanes. A single lane exports each stripe.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        auto v = dot[t];
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        if (!lane) scratch[stripe * Tokens + t] = v[0] + v[1];
    }
    item.barrier(sycl::access::fence_space::local_space);

    const unsigned token = item.get_local_linear_id();
    if (token < Tokens) {
        float pair[4];
#pragma unroll
        for (unsigned s = 0; s < 4; ++s)
            pair[s] = scratch[s * Tokens + token] + scratch[(s + 4) * Tokens + token];
        output[token * output_pitch] = (pair[0] + pair[2]) + (pair[1] + pair[3]);
    }
}

}  // namespace strata::kernels
