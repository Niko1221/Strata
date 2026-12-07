// src/q4lite/q4_dp4a_compat.cuh - __dp4a for sm_60 (Pascal GP100 / P100).  The instruction exists from sm_61; src/ling32/ling32_dev.cuh calls __dp4a unguarded, so for a build that
// includes sm_60 this file is force-included (nvcc -include, see CMakeLists.txt) and supplies plain integer arithmetic in the sm_60 pass only.  Other passes keep the intrinsic.
#pragma once

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    int r = c;
    r += static_cast<int>(static_cast<signed char>(a)) * static_cast<int>(static_cast<signed char>(b));
    r += static_cast<int>(static_cast<signed char>(a >> 8)) * static_cast<int>(static_cast<signed char>(b >> 8));
    r += static_cast<int>(static_cast<signed char>(a >> 16)) * static_cast<int>(static_cast<signed char>(b >> 16));
    r += static_cast<int>(static_cast<signed char>(a >> 24)) * static_cast<int>(static_cast<signed char>(b >> 24));
    return r;
}
#endif
