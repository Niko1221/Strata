// dp4a for RDNA1 (gfx1010 / gfx1012): the signed four-lane byte dot product, c + sum_k (signed byte k of a) * (signed byte k of b),
// accumulated modulo 2^32, with the same semantics as STRATA_DP4A in kernels/dp4a.hpp.  These chips have no dot instruction.
//
// The body is plain integer C++ (plus empty asm statements as fusion barriers).  The AMDGPU back end turns the byte extractions into
// sub-dword (SDWA) operand selects of the 24-bit integer multiply and adds the products with three-input adds; a and b may be the
// same register and c is only an input.  No dot instruction is used.  The function exists only when compiling for gfx1010 or gfx1012.
//
// intrinsics.hpp calls this from its gfx1010 / gfx1012 branch.
#pragma once

#include <cstdint>

#if defined(__gfx1010__) || defined(__gfx1012__)

// "v" is the AMDGPU vector-register constraint; the host emulation test (tests/clean_p2/dp4a_rdna1_host_test.cpp) compiles this
// body for the host, where "v" does not exist on aarch64, so off-device the barrier takes a general register.
#if defined(__AMDGCN__)
#define STRATA_RDNA1_FUSE_BARRIER(x) asm("" : "+v"(x))
#else
#define STRATA_RDNA1_FUSE_BARRIER(x) asm("" : "+r"(x))
#endif

namespace strata::hip_compat {

__device__ __forceinline__ int dp4a_rdna1(int a, int b, int c) {
    const uint32_t ua = (uint32_t)a, ub = (uint32_t)b;
    int p0 = (int)(int8_t)(ua) * (int)(int8_t)(ub);
    int p1 = (int)(int8_t)(ua >> 8) * (int)(int8_t)(ub >> 8);
    int p2 = (int)(int8_t)(ua >> 16) * (int)(int8_t)(ub >> 16);
    int p3 = (int)(int8_t)(ua >> 24) * (int)(int8_t)(ub >> 24);
    // An empty asm on each product keeps the back end from fusing the four products into a dot instruction (gfx1012 would
    // otherwise get one): the byte multiplies stay SDWA multiplies and the sum stays three-input adds.
    STRATA_RDNA1_FUSE_BARRIER(p0);
    STRATA_RDNA1_FUSE_BARRIER(p1);
    STRATA_RDNA1_FUSE_BARRIER(p2);
    STRATA_RDNA1_FUSE_BARRIER(p3);
    // unsigned adds keep the wrap-around defined
    return (int)((uint32_t)c + (uint32_t)p0 + (uint32_t)p1 + (uint32_t)p2 + (uint32_t)p3);
}

}  // namespace strata::hip_compat

#endif
