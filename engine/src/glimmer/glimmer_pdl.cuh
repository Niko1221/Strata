#pragma once
// engine/src/glimmer/glimmer_pdl.cuh
// Cleanroom standalone Programmatic Dependent Launch (PDL, sm_90+) and streaming
// ld.global.cs global-memory load helpers for Glimmer decode & verify kernels.
//
// Rules for kernels launched via strata::glimmer::pdl::launch:
//   * Immutable reads (model weights, static IQ codebook staging into SMEM) may
//     execute before pdl::wait().
//   * Call pdl::wait() before the first read of any buffer written by a prior
//     kernel in the stream (e.g. X_q8_1, Y_act) and before any write to shared
//     output buffers.
//   * Do not attach __restrict__ to mutable/activation pointer parameters on
//     sm_90+; use GLIMMER_PDL_RESTRICT and pdl::ld_act() so loads are never
//     hoisted above griddepcontrol.wait or served from incoherent read-only cache.
//   * Call pdl::trigger() once predecessor visibility is satisfied (or at the
//     start of a kernel whose dependents wait on it) so the next kernel overlaps
//     its prologue with tail waves.

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_PDL_RESTRICT __restrict__
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// Must expand identically in CUDA host and device passes so __global__ template
// stub signatures match across all SM targets (sm_70..sm_121a). Pre-SM90 kernels
// already issue explicit __ldg() / ld.global.cs via pdl::ld_act / pdl::ld_cs_*.
#define GLIMMER_PDL_RESTRICT
#endif

namespace strata::glimmer::pdl {

// -1 = auto (enabled on sm >= 90), 0 = disabled, 1 = enabled.
inline int g_pdl_on = -1;

#if defined(__HIPCC__)

inline bool is_enabled() noexcept {
    return false;
}

inline void set_enabled(bool) noexcept {
    g_pdl_on = 0;
}

__device__ __forceinline__ void wait() {}
__device__ __forceinline__ void trigger() {}

template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem,
                   hipStream_t st, Args... args) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}

#else

inline bool is_enabled() noexcept {
    if (g_pdl_on >= 0) return g_pdl_on != 0;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static int sm_cache[32] = {};
    int sm = 0;
    if (dev >= 0 && dev < 32 && sm_cache[dev] > 0) {
        sm = sm_cache[dev];
    } else {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        sm = maj * 10 + min;
        if (dev >= 0 && dev < 32) sm_cache[dev] = sm;
    }
    return sm >= 90;
#else
    return false;
#endif
}

inline void set_enabled(bool enabled) noexcept {
    g_pdl_on = enabled ? 1 : 0;
}

__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline void prefer_max_smem_sm86_if_heavy(const void* kern, cudaStream_t st) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    static int sm_cache[32] = {};
    int sm = sm_cache[dev];
    if (sm == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return;
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        sm = maj * 10 + min;
        sm_cache[dev] = sm;
    }
    if (sm != 86) return;
    thread_local const void* seen[32][64] = {};
    const size_t h = (reinterpret_cast<uintptr_t>(kern) >> 4) & 63u;
    for (size_t probe = 0; probe < 12; ++probe) {
        const size_t idx = (h + probe) & 63u;
        const void* cur = seen[dev][idx];
        if (cur == kern) return;
        if (cur == nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (st != nullptr && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
                return;
            }
            cudaFuncAttributes attr = {};
            if (cudaFuncGetAttributes(&attr, kern) == cudaSuccess && attr.sharedSizeBytes > 24576u) {
                (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            }
            seen[dev][idx] = kern;
            return;
        }
    }
}

template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem,
                   cudaStream_t st, Args... args) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    prefer_max_smem_sm86_if_heavy(reinterpret_cast<const void*>(kern), st);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (is_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = st;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
        return;
    }
#endif
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}

#endif  // __HIPCC__

// Streaming (cache-streaming / evict-first) global loads for read-only weight streams.
// Keeps L2 resident for activations (X_q8_1) instead of thrashing on 1-use weights.
__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(ptr));
    return z;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint2 z;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];"
        : "=r"(z.x), "=r"(z.y)
        : "l"(ptr));
    return z;
#else
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint32_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint16_t>(v);
#else
    return __ldg(reinterpret_cast<const uint16_t*>(ptr));
#endif
}

__device__ __forceinline__ uint8_t ld_cs_u8(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return __ldg(reinterpret_cast<const uint8_t*>(ptr));
#endif
}

// Branchless 2-byte aligned 32-bit streaming load (zero SIMT divergence when lanes straddle
// even/odd 18B/34B/50B/66B/74B/82B/98B/110B/210B blocks).
__device__ __forceinline__ uint32_t ld_cs_u32_a2(const uint8_t* ptr) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(ptr);
    return static_cast<uint32_t>(ld_cs_u16(h)) |
           (static_cast<uint32_t>(ld_cs_u16(h + 1)) << 16);
}

__device__ __forceinline__ float ld_cs_f16_f32(const uint8_t* ptr) {
    return __half2float(__ushort_as_half(ld_cs_u16(ptr)));
}

// L1/L2-cached activation load that strictly respects PDL wait ordering on sm_90+.
template <typename T>
__device__ __forceinline__ T ld_act(const T* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return __ldg(ptr);
#endif
}

}  // namespace strata::glimmer::pdl
