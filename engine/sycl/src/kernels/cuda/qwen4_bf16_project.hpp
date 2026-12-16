#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels {

// Reduce up to sixteen columns across a SIMD16 subgroup. At each XOR
// distance the low and high halves keep disjoint columns. Lanes exchange
// the columns the other half needs, preserving the 8, 4, 2, 1 sum order.
// Lane i holds the reduction of column i on return when i < Count.
template <int Count>
inline float qwen4_column_sum(sycl::sub_group sg, float (&partial)[Count]) {
    static_assert(Count >= 1 && Count <= 16);
    const unsigned lane = sg.get_local_linear_id();
#pragma unroll
    for (unsigned bit = 8; bit; bit /= 2) {
        const bool high = (lane & bit) != 0;
#pragma unroll
        for (unsigned i = 0; i < Count; ++i) {
            if (i >= bit) break;
            const float lo = partial[i], hi = i + bit < Count ? partial[i + bit] : lo;
            const float other = sycl::permute_group_by_xor(sg, high ? lo : hi, bit);
            partial[i] = high ? other + hi : lo + other;
        }
    }
    return partial[0];
}

// Input channels are split across eight 64-column stripes of each 512-column
// panel. A SIMD16 lane owns four adjacent columns. Accumulate the two pairs
// separately so changing the lane assignment leaves the FP32 tree intact.
// One work-group (128 work-items) projects one output across the token window.
template <int Tokens, bool Distributed = false>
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

    if constexpr (Distributed) {
        // Adjacent lanes own the two pair positions of a token. Add them
        // only after both SIMD16 reductions have finished.
        float pairs[2 * Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            pairs[2 * t] = dot[t].x();
            pairs[2 * t + 1] = dot[t].y();
        }
        float value = qwen4_column_sum(sg, pairs);
        value += sycl::permute_group_by_xor(sg, value, 1);
        if (lane < 2 * Tokens && !(lane & 1)) scratch[stripe * Tokens + lane / 2] = value;
    } else {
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
