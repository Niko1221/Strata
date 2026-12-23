// ncx_sys_sync.cuh - portable system-scope flag primitives for kernels that hand work over through host memory that another
// device (same process or another process, NVIDIA or AMD) reads and writes: release stores, acquire loads, a system fence and a
// free-running device clock for wall-clock timeouts inside polling loops.
//   CUDA: PTX ld.acquire.sys / st.release.sys (volatile + fence on sm < 70), %globaltimer (ns).
//   HIP : __hip_atomic_load / __hip_atomic_store with __HIP_MEMORY_SCOPE_SYSTEM, wall_clock64() (rate from
//         hipDeviceAttributeWallClockRate, see sys_ticks_per_ms()).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ncx {

__device__ __forceinline__ uint32_t sys_load_acquire_u32(const uint32_t* p) {
#if defined(STRATA_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
    return v;
#else
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void sys_store_release_u32(uint32_t* p, uint32_t v) {
#if defined(STRATA_USE_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void sys_fence() { __threadfence_system(); }

// free-running device clock: ns on CUDA, wall_clock64 ticks on HIP (convert with sys_ticks_per_ms on the host)
__device__ __forceinline__ unsigned long long sys_ticks() {
#if defined(STRATA_USE_HIP)
    return (unsigned long long)wall_clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
#endif
}

__device__ __forceinline__ void sys_pause() {
#if defined(STRATA_USE_HIP)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(32);
#endif
}

// host: device clock ticks per millisecond of device `dev`
inline unsigned long long sys_ticks_per_ms(int dev) {
#if defined(STRATA_USE_HIP)
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) khz = 100000;
    return (unsigned long long)khz;
#else
    (void)dev;
    return 1000000ull;
#endif
}

}  // namespace ncx
