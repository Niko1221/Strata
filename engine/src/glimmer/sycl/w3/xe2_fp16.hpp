// SPDX-License-Identifier: MIT
// xe2_fp16.hpp - fp32 to fp16 as the CPU does it, on Xe2
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

/// bits of an fp16 number, ties to even, small ones as subnormals: from integer steps, so it does not depend on the float mode of the kernel
template <int N> XE2_FN es::simd<uint32_t, N> fp16_bits(es::simd<float, N> f) {
    es::simd<uint32_t, N> b = f.template bit_cast_view<uint32_t>(), m = b & 0x7FFFFFFFu;
    es::simd<uint32_t, N> r = ((m + 0xFFFu + ((m >> 13) & 1u)) >> 13) - 0x1C000u;
    es::simd<float, N> a = es::abs(f);
    es::simd<int, N> small = es::rnde<float>(es::simd<float, N>(a * 16777216.0f));                                               // units of 2^-24; 1024 is the smallest normal number
    r.merge(es::simd<uint32_t, N>(small), a < 0x1p-14f);
    return r | ((b >> 16) & 0x8000u);
}

}  // namespace strata::xe2
