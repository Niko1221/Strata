#pragma once
// engine/src/inkling2/cuda/ink_sm52_gaps.cuh - Maxwell (sm_52) CUDA intrinsic shims (#12033).
// Self-contained inside engine/src/inkling2/cuda/; complete no-op on sm_53+ (__hfma2) and sm_60+ (atomicAdd double).
// MIT License - Copyright (c) 2026 Strata contributors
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
