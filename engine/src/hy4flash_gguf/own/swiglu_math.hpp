// The exponential of the SwiGLU of the Hy4-Flash experts, with the same bits on the host (the CPU expert rows) and on the
// device (the decode kernels).  Clean-room: the standard range reduction exp(x) = 2^k * exp(r), r = x - k ln2 with a
// two-part ln2, and a degree-6 polynomial for exp(r) on |r| <= ln2 / 2 (the coefficients are the usual single-precision
// minimax set, public maths); written with plain IEEE operations and explicit fused multiply-adds only, so that
// std::fmaf (host) and __fmaf_rn (device) give the same result for the same input, whatever the compiler does with
// contraction or fast-math.
//
// Why this exists: a CPU row and a GPU row of the same expert must agree bit for bit (the engine decides per token and
// layer which experts run where, depending on timing; the model is sensitive enough that a rounding difference in a few
// activation integers shows up in the logits).  The matrix products agree by construction (own_rows.hpp / own_decode.hpp:
// one reduction contract); the activation of the down projection, h = silu(min(g, c)) * clamp(u, -c, c), is quantised to
// integers, so its floats have to agree too, and libm's expf and CUDA's expf are different functions.
//
// Accuracy: about 1 ulp over the range the engine uses (the argument of silu is -g with g <= the clamp, so -g >= -10; for
// large negative g, exp(-g) overflows to +inf and silu(g) = g / inf = -0, as the exact function tends to).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_OWN_SWIGLU_HD __host__ __device__
#else
#define STRATA_OWN_SWIGLU_HD
#endif

namespace strata::hy4_flash::own {

STRATA_OWN_SWIGLU_HD inline float sw_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}
STRATA_OWN_SWIGLU_HD inline float sw_mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    volatile float r = a * b;   // volatile: a plain multiply, never contracted with a neighbouring add
    return r;
#endif
}
STRATA_OWN_SWIGLU_HD inline float sw_add(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    volatile float r = a + b;
    return r;
#endif
}

/// exp(x), bit-identical on host and device.  x <= -87.5 returns 0 (the true value is below 1.2e-38); x >= 88.7 returns +inf.
STRATA_OWN_SWIGLU_HD inline float own_expf(float x) {
    if (!(x > -87.5f)) return x != x ? x : 0.0f;
    if (x >= 88.7f) return INFINITY;
    const float t = sw_add(sw_mul(x, 1.44269504088896341f), 0.5f);
    const float k = floorf(t);
    float r = sw_fma(-k, 0.693145751953125f, x);       // ln2 high part (exactly representable with trailing zeros)
    r = sw_fma(-k, 1.42860677e-06f, r);                // ln2 low part
    float p = 1.9875691500e-4f;
    p = sw_fma(p, r, 1.3981999507e-3f);
    p = sw_fma(p, r, 8.3334519073e-3f);
    p = sw_fma(p, r, 4.1665795894e-2f);
    p = sw_fma(p, r, 1.6666665459e-1f);
    p = sw_fma(p, r, 5.0000001201e-1f);
    const float z = sw_mul(r, r);
    float y = sw_fma(p, z, r);
    y = sw_add(y, 1.0f);
    const int ki = static_cast<int>(k);
    // 2^ki as a float: ki in [-126, 127] here (x > -87.5 gives ki >= -126; x < 88.7 gives ki <= 128, handled below)
    if (ki > 127) {  // 2^128 * y: scale in two steps so the intermediate stays finite
        const std::uint32_t b1 = static_cast<std::uint32_t>(127 + 127) << 23;
        float s1;
        std::memcpy(&s1, &b1, 4);
        return sw_mul(sw_mul(y, s1), 2.0f);
    }
    const std::uint32_t bits = static_cast<std::uint32_t>(ki + 127) << 23;
    float s;
    std::memcpy(&s, &bits, 4);
    return sw_mul(y, s);
}

/// silu(g) = g / (1 + exp(-g)): one correctly rounded add and one correctly rounded divide after own_expf.
STRATA_OWN_SWIGLU_HD inline float own_silu(float g) {
    const float e = own_expf(-g);
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(g, __fadd_rn(1.0f, e));
#else
    volatile float den = 1.0f + e;
    volatile float q = g / den;
    return q;
#endif
}

}  // namespace strata::hy4_flash::own
