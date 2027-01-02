#pragma once
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
namespace strata::kernels {
// Off by default. Do not key on the GPU name or reuse one device's decision on another.
inline bool ad102_qsa_enabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("STRATA_AD102_QSA");
        return p && std::strcmp(p, "1") == 0;
    }();
    if (!enabled) return false;
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) return false;
    static thread_local signed char cached[16] = {};
    if (!cached[d]) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
#ifdef STRATA_Q4_LITE
        cached[d] = p.major == 8 && p.minor == 9 && p.multiProcessorCount >= 114 &&
                    p.memoryBusWidth == 384 && p.l2CacheSize >= (72 << 20) ? 1 : -1;
#else
        cached[d] = p.major == 8 && p.minor == 9 && p.multiProcessorCount == 114 &&
                    p.memoryBusWidth == 384 && p.l2CacheSize >= (72 << 20) ? 1 : -1;
#endif
    }
    return cached[d] > 0;
}
}
#endif
