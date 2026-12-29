// MiniCPM-o activation and K-quant fields shared by the short-row kernels.
#pragma once
#include "model.hpp"

namespace strata::minicpmo {

struct Q8Block {
    Half d, sum;
    int code[8];
};
static_assert(sizeof(Q8Block) == 36);

// Two 32-value sub-blocks share the low/high nibbles of a 32-byte code
// plane. Keep the packed scale and minimum pairs as two unsigned bytes.
struct Q4Factors {
    int scale, minimum;
    float d, m;
};

inline Q4Factors q4_factors(const uint8_t* block, int pair) {
    const auto* words = reinterpret_cast<const uint32_t*>(block);
    const int shift = (pair & 1) * 16;
    const unsigned a = words[1] >> shift, b = words[2] >> shift, c = words[3] >> shift;
    const int scale = pair < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a >> 2) & 0x3030);
    const int minimum = pair < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030);
    const auto bases = sycl::bit_cast<sycl::half2>(words[0]).convert<float>();
    return {scale, minimum, bases[0], bases[1]};
}
} // namespace strata::minicpmo
