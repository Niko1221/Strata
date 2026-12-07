// strata/platform/vram_guard_driver.hpp - the driver query of one CUDA / HIP device, as the VramGuard wants it.
// MIT, Copyright (c) 2026 Niko1221 and the Strata contributors.
//
// Include this from a translation unit that already has <cuda_runtime.h> (or the HIP runtime header) in scope; the guard header itself
// needs neither. The query sets the device, reads the memory and puts the caller's current device back, so a multi-GPU runner
// that works on another card is not disturbed.
//
//   strata::platform::VramGuardConfig cfg = strata::platform::make_cuda_config(dev);    // or make_hip_config(dev)
//   guard.init(cfg);
#pragma once

#include <cstring>
#include <type_traits>

#include "strata/platform/vram_guard.hpp"

#if (defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__) || defined(CUDART_VERSION)) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
namespace strata::platform {

struct VramCudaDev { int dev; };

inline bool vram_cuda_mem(void* ctx, size_t* free_b, size_t* total_b) {
    const int dev = static_cast<VramCudaDev*>(ctx)->dev;
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    bool ok = cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(free_b, total_b) == cudaSuccess;
    if (prev >= 0 && prev != dev) cudaSetDevice(prev);
    return ok;
}

// The context lives as long as the process (one tiny record per device): the guard keeps only the pointer.
inline VramGuardConfig make_cuda_config(int dev) {
    static VramCudaDev devs[32];
    VramGuardConfig c;
    c.device = dev;
    if (dev >= 0 && dev < 32) {
        devs[dev].dev = dev;
        c.driver_ctx = &devs[dev];
        c.driver_mem = &vram_cuda_mem;
    }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        std::memcpy(c.luid, p.luid, 8);        // valid on Windows only; all zero elsewhere (the guard then reads the driver alone)
        c.has_luid = true;
    }
    return c;
}

}  // namespace strata::platform
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(HIP_VERSION)
namespace strata::platform {

struct VramHipDev { int dev; };

// ROCm 5.x's hipDeviceProp_t has no luid (the Windows LUID of the adapter, which the guard needs only
// there): the guard then reads the driver alone.  The member is looked for, not guessed from the ROCm version.
template <typename T, typename = void>
struct hip_prop_has_luid : std::false_type {};
template <typename T>
struct hip_prop_has_luid<T, std::void_t<decltype(T::luid)>> : std::true_type {};

template <typename T>
inline void hip_copy_luid(const T& p, VramGuardConfig& c) {
    if constexpr (hip_prop_has_luid<T>::value) {
        std::memcpy(c.luid, p.luid, 8);
        c.has_luid = true;
    }
}

inline bool vram_hip_mem(void* ctx, size_t* free_b, size_t* total_b) {
    const int dev = static_cast<VramHipDev*>(ctx)->dev;
    int prev = -1;
    if (hipGetDevice(&prev) != hipSuccess) prev = -1;
    bool ok = hipSetDevice(dev) == hipSuccess && hipMemGetInfo(free_b, total_b) == hipSuccess;
    if (prev >= 0 && prev != dev) hipSetDevice(prev);
    return ok;
}

inline VramGuardConfig make_hip_config(int dev) {
    static VramHipDev devs[32];
    VramGuardConfig c;
    c.device = dev;
    if (dev >= 0 && dev < 32) {
        devs[dev].dev = dev;
        c.driver_ctx = &devs[dev];
        c.driver_mem = &vram_hip_mem;
    }
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, dev) == hipSuccess) {
        hip_copy_luid(p, c);
    }
    return c;
}

}  // namespace strata::platform
#endif
