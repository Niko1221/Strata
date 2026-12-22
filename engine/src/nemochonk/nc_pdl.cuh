// nc_pdl.cuh - programmatic dependent launch (PDL, sm_90+) helpers for the decode path (sp-trunk lane).
//
// Idea (same as any PDL user): a kernel launched with the programmatic-stream-serialization attribute may start while its
// predecessor in the stream is still finishing. It runs its prologue that does not depend on the predecessor (weight loads,
// constants), then calls ncpdl::wait() (griddepcontrol.wait) which blocks until the predecessor has completed and its memory
// is visible. The predecessor can let the next kernel launch early with ncpdl::trigger() (griddepcontrol.launch_dependents).
//
// Rules for a kernel that is launched through ncpdl::launch:
//   * call ncpdl::wait() before the first read of anything an earlier kernel of the stream wrote, and before the first write
//     to anything an earlier kernel may still read (weights, norms and parameters that nothing writes are fine before wait);
//   * ncpdl::trigger() is optional and only a hint (when a block does not call it, it fires when the block exits).
// On devices below sm_90, or with NCX_PDL=0, ncpdl::launch is a plain <<<>>> launch and wait()/trigger() compile to nothing.
// Works inside stream capture (CUDA graphs keep the programmatic edge, CUDA >= 12.3).
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
namespace ncpdl {
inline int g_on = 0;
__device__ __forceinline__ void wait() {}
__device__ __forceinline__ void trigger() {}
template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, hipStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}
}  // namespace ncpdl
#else
#include <cuda_runtime.h>
#include <cstdint>
#include "strata/kernels/research_opt_primitives.cuh"

namespace ncpdl {

inline int g_on = 0;  // set once at load by the engine (sm >= 90 && NCX_PDL != 0)

struct CompatSignal {
    uint32_t epoch;
    uint32_t pad[3];
};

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
// SM86 programmatic PDL compatibility layer (dual-stream acquire/release with __nanosleep backoff).
__device__ __forceinline__ void wait_compat(const CompatSignal* sig, uint32_t expected_epoch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    (void) sig; (void) expected_epoch;
    asm volatile("griddepcontrol.wait;" ::: "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (!sig) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        uint32_t cur = 0u;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&sig->epoch) : "memory");
            if (cur >= expected_epoch) break;
            __nanosleep(64);
        } while (true);
    }
    __syncthreads();
#else
    (void) sig; (void) expected_epoch;
#endif
}
__device__ __forceinline__ void signal_compat(CompatSignal* sig, uint32_t epoch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    (void) sig; (void) epoch;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (!sig) return;
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&sig->epoch), "r"(epoch) : "memory");
    }
#else
    (void) sig; (void) epoch;
#endif
}

template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    if (!g_on) {
        kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
        return;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}

}  // namespace ncpdl
#endif
