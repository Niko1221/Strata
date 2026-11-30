// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator (SYCL spelling), plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// With dpct compatibility level 610 or higher it is dpct::dp4a; below that the same value is formed in registers (each operand byte is
// sign-extended, multiplied, and the four products are added to c).  The operands are plain values, so a and b may be the same register.
// SYCL has no nanosleep: strata_spin_pause() is empty (every wait is bounded elsewhere by strata::kSpinMax).
//
// This header replaces engine/sycl/include/strata/kernels/dp4a.hpp (integrator: see P2-RESULTS.md, packet P-1).
#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>

#if defined(DPCT_COMPATIBILITY_TEMP) && (DPCT_COMPATIBILITY_TEMP < 610)

__dpct_inline__ int strata_dp4a(const int a, const int b, const int c) {
    const uint32_t ua = (uint32_t)a, ub = (uint32_t)b;
    uint32_t acc = (uint32_t)c;
    acc += (uint32_t)((int)(int8_t)(ua) * (int)(int8_t)(ub));
    acc += (uint32_t)((int)(int8_t)(ua >> 8) * (int)(int8_t)(ub >> 8));
    acc += (uint32_t)((int)(int8_t)(ua >> 16) * (int)(int8_t)(ub >> 16));
    acc += (uint32_t)((int)(int8_t)(ua >> 24) * (int)(int8_t)(ub >> 24));
    return (int)acc;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))

#else

#define STRATA_DP4A(a, b, c) dpct::dp4a((a), (b), (c))

#endif

__dpct_inline__ void strata_spin_pause() {}
