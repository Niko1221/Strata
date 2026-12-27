#pragma once
// src/kernels/cuda/cuda_sm52_gaps.hpp - what CUDA does not declare for Maxwell, so a .cu that uses them compiles.
//
// Include this from any CUDA kernel file that uses `__hfma2` or `atomicAdd(double*, double)`; it is a no-op on
// sm_53 and newer, so an existing build changes nothing. Both shims are needed because the pre-sm_52 build path
// (`-DCMAKE_CUDA_ARCHITECTURES=52`, for GM1xx/GM204: GTX 970, 750 Ti, Quadro M6000) reaches two declarations
// that CUDA's own headers guard away. Verified with CUDA 12.9.
//
//  1. `__hfma2` (and its `_sat` form) sit inside
//       #if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530))   // cuda_fp16.hpp:2601
//     so on an sm_52 pass the call is an error: `identifier "__hfma2" is undefined`. The other half2 arithmetic
//     ops - __hadd2 / __hsub2 / __hmul2 - are not affected: CUDA defines them for every arch with an
//     NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53, ...) fallback (scalar __hadd / __hmul on the halves). Do NOT define
//     those here: a second overload makes every call ambiguous ("more than one instance of function ... matches
//     the argument list", 21 such errors when all five are defined). __hfma2_sat is not defined here because no
//     kernel in this tree calls it, and a definition that does not saturate would be a quiet trap.
//
//     Only this op needs a definition, and it goes through fp32 - that is what CUDA's own pre-sm_53 fallbacks of
//     the other ops do too, and those parts have no half2 FMA instruction to lose: `cuobjdump --dump-sass` on a
//     probe that uses all five intrinsics shows zero HFMA2/HMUL2/HADD2 in the sm_52 output, while the same probe
//     for sm_61 emits its four native half2 instructions (one HFMA2, one HMUL2, two HADD2), and the sm_52 pass
//     lowers the double atomic to ATOM.E.CAS.64 where sm_61 gets RED.E.ADD.F64. Measured on a GTX 1050 Ti: 15.60 / 17.63 tokens a second cold /
//     warm decode with a 52;61 binary, 15.81 / 17.71 with an sm_61-only one - inside the run-to-run spread.
//
//  2. `atomicAdd(double*, double)` needs hardware support that starts at compute capability 6.0, so CUDA declares
//     the overload only there and a double accumulator reduction does not compile for sm_52. Same semantics, a
//     CAS loop on the 8 bytes, which is what CUDA's own docs suggest for pre-sm_60 parts: the sm_52 SASS of a
//     probe is one `ATOM.E.CAS.64`, where sm_61 emits `RED.E.ADD.F64` for the same call.
//
// Neither shim is a Pascal concern: the guards key on __CUDA_ARCH__, so the sm_61 / sm_70 / sm_80 passes of the
// same build see CUDA's declarations and the instructions they always saw.
#if !defined(__HIPCC__) && defined(__CUDACC__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)

__device__ __forceinline__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c) {
    const float2 fa = __half22float2(a), fb = __half22float2(b), fc = __half22float2(c);
    return __floats2half2_rn(__fmaf_rn(fa.x, fb.x, fc.x), __fmaf_rn(fa.y, fb.y, fc.y));
}

#endif  // __hfma2 below sm_53

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)

__device__ __forceinline__ void atomicAdd(double* const address, const double val) {
    unsigned long long* const addr = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *addr;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(addr, assumed, __double_as_longlong(__longlong_as_double(assumed) + val));
    } while (assumed != old);
}

#endif  // atomicAdd(double*, double) below sm_60

#endif  // CUDA only
