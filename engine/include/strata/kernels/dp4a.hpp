// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#if defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>   // the HIP compat layer: __dp4a, __nanosleep
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software form for sm_60 and older: four chained PTX `vmad` instructions, one per byte lane.  vmad with the .s32 types and a byte
// selector (.b0 .. .b3) sign-extends the selected bytes of both sources, multiplies, and adds the third operand modulo 2^32 (no .sat).
// Each lane is its own single-instruction asm statement, so an output register may share a register with any input without harm.
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
// P100 port (STRATA_DP4A_XMAD, default on sm_60): PRMT sign-extension to s16 pairs + four full-rate XMAD.S16.S16.
// Bit-exact with strata_dp4a (every int8 product is identical); -DSTRATA_DP4A_VMAD keeps the 4x VMAD fallback.
__device__ __forceinline__ int strata_dp4a_xmad(const int a, const int b, const int c) {
    unsigned ae, ao, be, bo;
    asm("prmt.b32 %0, %1, 0, 0xA280;" : "=r"(ae) : "r"(a));
    asm("prmt.b32 %0, %1, 0, 0xB391;" : "=r"(ao) : "r"(a));
    asm("prmt.b32 %0, %1, 0, 0xA280;" : "=r"(be) : "r"(b));
    asm("prmt.b32 %0, %1, 0, 0xB391;" : "=r"(bo) : "r"(b));
    int r;
    asm("{\n\t"
        ".reg .s16 a0, a1, a2, a3, b0, b1, b2, b3;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {a2, a3}, %2;\n\t"
        "mov.b32 {b0, b1}, %3;\n\t"
        "mov.b32 {b2, b3}, %4;\n\t"
        "mad.wide.s16 %0, a0, b0, %5;\n\t"
        "mad.wide.s16 %0, a1, b1, %0;\n\t"
        "mad.wide.s16 %0, a2, b2, %0;\n\t"
        "mad.wide.s16 %0, a3, b3, %0;\n\t"
        "}"
        : "=r"(r) : "r"(ae), "r"(ao), "r"(be), "r"(bo), "r"(c));
    return r;
}
#if defined(STRATA_DP4A_VMAD)
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))
#else
#define STRATA_DP4A(a, b, c) strata_dp4a_xmad((a), (b), (c))
#endif

#else

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

/// The signed byte sum of two ints, STRATA_DP4A(0x01010101, a, STRATA_DP4A(0x01010101, b, 0)): the K-quant dots'
/// activation sums for their minimum terms.  Navi 10 (gfx1010) has no dot instructions, so there each dp4a is a
/// six-instruction SDWA sequence; v_sad_u8 adds four unsigned bytes in one, and a signed byte XOR 0x80 is that byte
/// plus 128.  Integer arithmetic, so the same int as the dp4a form on every input; other cards keep that form.
__device__ __forceinline__ int strata_bytesum2(int a, int b) {
#if defined(__gfx1010__)
    return int(__builtin_amdgcn_sad_u8(uint32_t(a) ^ 0x80808080u, 0u,
                                       __builtin_amdgcn_sad_u8(uint32_t(b) ^ 0x80808080u, 0u, 0u))) - 1024;
#else
    return STRATA_DP4A(0x01010101, a, STRATA_DP4A(0x01010101, b, 0));
#endif
}

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
    __nanosleep(100);   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}
