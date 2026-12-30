#pragma once
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
namespace strata::kernels {
// Mode 1 is the Ada preset. Mode 2 also admits the 66-SM configuration.
inline bool ad102_qsa_enabled() {
    static const int mode = [] {
        const char* p = std::getenv("STRATA_AD102_QSA");
        if (!p) return 0;
        if (std::strcmp(p, "2") == 0) return 2;
        return std::strcmp(p, "1") == 0 ? 1 : 0;
    }();
    if (!mode) return false;
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) return false;
    static thread_local signed char cached[16] = {};
    if (!cached[d]) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
#ifdef STRATA_Q4_LITE
        const bool ad102_sms = p.multiProcessorCount >= 114;
#else
        const bool ad102_sms = p.multiProcessorCount == 114;
#endif
        const bool ad102 = ad102_sms && p.memoryBusWidth == 384 && p.l2CacheSize >= (72 << 20);
        const bool ada66 = mode == 2 && p.multiProcessorCount == 66 && p.memoryBusWidth == 256 && p.l2CacheSize >= (48 << 20);
        cached[d] = p.major == 8 && p.minor == 9 && (ad102 || ada66) ? 1 : -1;
    }
    return cached[d] > 0;
}
}
#endif
