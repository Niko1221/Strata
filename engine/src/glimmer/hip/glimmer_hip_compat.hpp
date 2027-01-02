#pragma once
// engine/src/glimmer/hip/glimmer_hip_compat.hpp
// Cleanroom AMD HIP compatibility & Wave32 RDNA2/RDNA3/RDNA3.5/RDNA4 device primitives for strata-glimmer.
// Strictly self-contained (zero CUDA dependencies, zero third-party code).

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <hip/hip_fp16.h>

#ifdef __noinline__
#undef __noinline__
#endif

// Pull hip_bf16.h BEFORE any __shfl_*_sync macro shims so hip_bf16's own declarations compile cleanly.
#include <hip/hip_bf16.h>

#if defined(STRATA_GLIMMER_HIP_NEED_BLAS) && STRATA_GLIMMER_HIP_NEED_BLAS
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>
#if hipblasVersionMajor == 0
#include <rocblas/rocblas.h>
#endif
#if defined(STRATA_GLIMMER_HAS_HIPBLASLT) && STRATA_GLIMMER_HAS_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#include <dxgi1_4.h>
#endif

// ---- BF16 type aliases & helpers ----
#ifndef __NV_BFLOAT16_DEFINED_FOR_GLIMMER_HIP
#define __NV_BFLOAT16_DEFINED_FOR_GLIMMER_HIP
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

__host__ __device__ __forceinline__ __hip_bfloat16 glimmer_hip_f2bf16_rn(float f) {
    return __float2bfloat16(f);
}
__host__ __device__ __forceinline__ __hip_bfloat16 glimmer_hip_u16_as_bf16(uint16_t u) {
    __hip_bfloat16 b;
    __builtin_memcpy(&b, &u, sizeof(b));
    return b;
}
__host__ __device__ __forceinline__ uint16_t glimmer_hip_bf16_as_u16(__hip_bfloat16 b) {
    uint16_t u;
    __builtin_memcpy(&u, &b, sizeof(u));
    return u;
}
#ifndef __float2bfloat16_rn
#define __float2bfloat16_rn(x) glimmer_hip_f2bf16_rn(x)
#endif
#ifndef __ushort_as_bfloat16
#define __ushort_as_bfloat16(x) glimmer_hip_u16_as_bf16(x)
#endif
#ifndef __bfloat16_as_ushort
#define __bfloat16_as_ushort(x) glimmer_hip_bf16_as_u16(x)
#endif
#endif

// ---- CUDA -> HIP runtime API aliases ----
#ifndef cudaSuccess
#define cudaSuccess hipSuccess
#define cudaError_t hipError_t
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError

#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion

#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrCanMapHostMemory hipDeviceAttributeCanMapHostMemory

#define cudaStream_t hipStream_t
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing

#define cudaEvent_t hipEvent_t
#define cudaEventDefault hipEventDefault
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime

#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraphGetNodes hipGraphGetNodes

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#ifdef hipHostRegisterReadOnly
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#else
#define cudaHostRegisterReadOnly 0u
#endif
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100

#if HIP_VERSION_MAJOR < 7
#define cudaFreeHost hipHostFree
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#else
#define cudaFreeHost hipFreeHost
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#endif
#endif  // !defined(cudaSuccess)

namespace strata::glimmer::hip_compat {

// Windows WDDM VRAM budget guard: hipMemGetInfo on WDDM can overestimate free VRAM when
// the desktop compositor or other processes hold VRAM, risking silent WDDM system-RAM spill.
// Dynamically queries DXGI IDXGIAdapter3::QueryVideoMemoryInfo (zero link dependency on dxgi.lib)
// and returns the conservative minimum of hipMemGetInfo and DXGI local VRAM budget.
inline bool query_wddm_local_vram(size_t total_hint, uint64_t& out_budget, uint64_t& out_usage) {
    out_budget = 0;
    out_usage = 0;
#if defined(_WIN32)
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        prop.integrated != 0) {
        return false;
    }
    const char* env_off = std::getenv("STRATA_WDDM_BUDGET");
    if (env_off != nullptr && env_off[0] == '0') return false;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi_mod = LoadLibraryA("dxgi.dll");
    if (!dxgi_mod) return false;
    auto create_factory = reinterpret_cast<CreateFactoryFn>(
        GetProcAddress(dxgi_mod, "CreateDXGIFactory1"));
    if (!create_factory) return false;
    IDXGIFactory4* factory = nullptr;
    if (!SUCCEEDED(create_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
        return false;
    }
    bool ok = false;
    IDXGIAdapter1* best_adapter = nullptr;
    SIZE_T best_vram = 0;
    const size_t t = (total_hint > 0) ? total_hint : static_cast<size_t>(prop.totalGlobalMem);
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* ad = nullptr;
        if (factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        if (!ad) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(ad->GetDesc1(&desc)) &&
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
            desc.VendorId == 0x1002u) {
            const size_t dv = static_cast<size_t>(desc.DedicatedVideoMemory);
            const size_t diff = (dv > t) ? (dv - t) : (t - dv);
            const size_t best_diff = (best_vram > t) ? (best_vram - t) : (t - best_vram);
            if (!best_adapter || diff < best_diff) {
                if (best_adapter) best_adapter->Release();
                best_adapter = ad;
                best_vram = dv;
                continue;
            }
        }
        ad->Release();
    }
    if (best_adapter) {
        IDXGIAdapter3* ad3 = nullptr;
        if (SUCCEEDED(best_adapter->QueryInterface(
                __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&ad3))) && ad3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
            if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) {
                out_budget = static_cast<uint64_t>(vmi.Budget);
                out_usage = static_cast<uint64_t>(vmi.CurrentUsage);
                ok = true;
            }
            ad3->Release();
        }
        best_adapter->Release();
    }
    factory->Release();
    return ok;
#else
    (void)total_hint;
    return false;
#endif
}

inline hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    size_t f = 0, t = 0;
    const hipError_t err = hipMemGetInfo(&f, &t);
    if (err != hipSuccess) return err;
    uint64_t budget = 0, usage = 0;
    if (query_wddm_local_vram(t, budget, usage)) {
        const uint64_t avail = (budget > usage) ? (budget - usage) : 0ull;
        if (avail < f) f = static_cast<size_t>(avail);
    }
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return hipSuccess;
}

template <typename T>
inline hipError_t host_alloc(T** ptr, size_t bytes, unsigned int flags = cudaHostAllocDefault) {
#if defined(_WIN32)
    // On Windows WDDM, mapped host memory must be coherent so CPU writes and GPU PCIe reads stay visible.
    if ((flags & cudaHostAllocMapped) != 0u) {
        flags |= hipHostMallocCoherent;
    }
#endif
    return hipHostMalloc(reinterpret_cast<void**>(ptr), bytes, flags);
}

template <typename T>
inline hipError_t host_get_device_pointer(T** dev_ptr, void* host_ptr, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), host_ptr, flags);
}

template <typename T>
inline hipError_t malloc_host(T** ptr, size_t bytes) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), bytes, hipHostMallocDefault);
}

template <typename Kernel>
inline hipError_t func_set_attribute(Kernel kernel, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attr, value);
}

inline hipError_t graph_instantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}

inline hipError_t graph_instantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                    hipGraphNode_t* err, char* log, size_t sz) {
    return hipGraphInstantiate(exec, graph, err, log, sz);
}

// ---- Host-safe AMD GCN architecture helpers ----
inline bool gcn_starts_with(const char* gcn, const char* prefix) noexcept {
    if (!gcn || !prefix) return false;
    const size_t n = std::strlen(prefix);
    return std::strncmp(gcn, prefix, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

inline bool gcn_is_rdna4(const char* gcn) noexcept {
    return gcn_starts_with(gcn, "gfx1200") || gcn_starts_with(gcn, "gfx1201");
}

inline bool gcn_is_rdna35(const char* gcn) noexcept {
    return gcn_starts_with(gcn, "gfx1150") || gcn_starts_with(gcn, "gfx1151") ||
           gcn_starts_with(gcn, "gfx1152") || gcn_starts_with(gcn, "gfx1153");
}

inline bool gcn_is_rdna3(const char* gcn) noexcept {
    return gcn_starts_with(gcn, "gfx1100") || gcn_starts_with(gcn, "gfx1101") ||
           gcn_starts_with(gcn, "gfx1102") || gcn_starts_with(gcn, "gfx1103");
}

inline bool gcn_is_rdna2(const char* gcn) noexcept {
    return gcn_starts_with(gcn, "gfx1030") || gcn_starts_with(gcn, "gfx1031") ||
           gcn_starts_with(gcn, "gfx1032") || gcn_starts_with(gcn, "gfx1034");
}

inline bool gcn_has_wmma(const char* gcn) noexcept {
    return gcn_is_rdna4(gcn) || gcn_is_rdna3(gcn) || gcn_is_rdna35(gcn);
}

}  // namespace strata::glimmer::hip_compat

#ifndef cudaMemGetInfo
#define cudaMemGetInfo ::strata::glimmer::hip_compat::mem_get_info
#define cudaHostAlloc(...) (::strata::glimmer::hip_compat::host_alloc(__VA_ARGS__))
#define cudaHostGetDevicePointer(...) (::strata::glimmer::hip_compat::host_get_device_pointer(__VA_ARGS__))
#define cudaMallocHost(...) (::strata::glimmer::hip_compat::malloc_host(__VA_ARGS__))
#define cudaFuncSetAttribute(...) (::strata::glimmer::hip_compat::func_set_attribute(__VA_ARGS__))
#define cudaGraphInstantiate(...) (::strata::glimmer::hip_compat::graph_instantiate(__VA_ARGS__))
#endif

// ---- cuBLAS -> hipBLAS aliases ----
#if defined(STRATA_GLIMMER_HIP_NEED_BLAS) && STRATA_GLIMMER_HIP_NEED_BLAS
#ifndef CUBLAS_STATUS_SUCCESS
#if hipblasVersionMajor == 0
#define CUBLAS_COMPUTE_32F rocblas_datatype_f32_r
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_GEMM_DEFAULT rocblas_gemm_algo_standard
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP rocblas_gemm_algo_standard
#define CUBLAS_OP_N rocblas_operation_none
#define CUBLAS_OP_T rocblas_operation_transpose
#define CUBLAS_STATUS_SUCCESS rocblas_status_success
#define CUDA_R_16BF rocblas_datatype_bf16_r
#define CUDA_R_16F rocblas_datatype_f16_r
#define CUDA_R_32F rocblas_datatype_f32_r
#define cudaDataType_t rocblas_datatype
#define cublasCreate rocblas_create_handle
#define cublasDestroy rocblas_destroy_handle
#define cublasHandle_t rocblas_handle
#define cublasSetStream rocblas_set_stream
#define cublasSetWorkspace rocblas_set_workspace
#define cublasStatus_t rocblas_status
inline rocblas_status cublasGemmEx(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
    int m, int n, int k, const void* alpha, const void* a, rocblas_datatype at, int lda,
    const void* b, rocblas_datatype bt, int ldb, const void* beta, void* c, rocblas_datatype ct, int ldc,
    rocblas_datatype comp, rocblas_gemm_algo algo) {
    return rocblas_gemm_ex(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc,
                           c, ct, ldc, comp, algo, 0, 0);
}
#else
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define cudaDataType_t hipDataType
#define cublasComputeType_t hipblasComputeType_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasGemmEx hipblasGemmEx
#define cublasSgemm hipblasSgemm
#define cublasHandle_t hipblasHandle_t
#define cublasSetMathMode hipblasSetMathMode
#define cublasSetStream hipblasSetStream
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasStatus_t hipblasStatus_t
#endif
#endif
#endif

// ---- AMD Wave32 Device Intrinsics (RDNA2 / RDNA3 / RDNA3.5 / RDNA4) ----
#if defined(__HIPCC__)

#if defined(__gfx1200__) || defined(__gfx1201__)
#define GLIMMER_HIP_IS_GFX12 1
#else
#define GLIMMER_HIP_IS_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define GLIMMER_HIP_IS_GFX11 1
#else
#define GLIMMER_HIP_IS_GFX11 0
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)
#define GLIMMER_HIP_IS_GFX103 1
#else
#define GLIMMER_HIP_IS_GFX103 0
#endif

#define GLIMMER_HIP_HAS_WMMA (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
#define GLIMMER_HIP_IS_RDNA_W32 (GLIMMER_HIP_IS_GFX103 || GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)

namespace strata::glimmer::hip_dev {

// Native signed 4x8-bit dot product (v_dot4_i32_iu8 on RDNA3/3.5/4, v_dot4_i32_i8 on RDNA2).
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif GLIMMER_HIP_IS_GFX103 && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int sa = static_cast<int8_t>((ua >> (lane * 8)) & 0xffu);
        const int sb = static_cast<int8_t>((ub >> (lane * 8)) & 0xffu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

// Single-instruction v_perm_b32 byte selection matching CUDA __byte_perm(x, y, s).
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

// 6-instruction v_perm_b32 16-entry LUT lookup for 8 packed nibbles in q4 (even -> .x, odd -> .y).
__device__ __forceinline__ int2 vperm_lut16(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t q_even = q4;
    const uint32_t q_odd  = q4 >> 4;
    const uint32_t sel_e  = q_even & 0x07070707u;
    const uint32_t sel_o  = q_odd  & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, sel_e);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, sel_o);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, sel_e);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, sel_o);
    const uint32_t vx = __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1));
    const uint32_t vy = __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd  & 0x08080808u) >> 1));
    return make_int2(static_cast<int>(vx), static_cast<int>(vy));
}

// IQ4_NL / IQ4_XS codebook: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
__device__ __forceinline__ int2 iq4_lut16(uint32_t q4) {
    return vperm_lut16(q4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}

// NVFP4 doubled E2M1 codebook: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
__device__ __forceinline__ int2 fp4_lut16(uint32_t q4) {
    return vperm_lut16(q4, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}

// Half-width NVFP4 LUT (4 nibbles -> int8x4, 3 v_perm_b32 instead of 6):
// hi==0 unpacks even/low nibbles; hi==1 unpacks odd/high nibbles (for RDNA4 gfx12 Wave32 WMMA).
__device__ __forceinline__ int fp4_lut8_half(uint32_t q4, int hi) {
    const uint32_t q   = hi ? (q4 >> 4) : q4;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
    const uint32_t hi4 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    return static_cast<int>(__builtin_amdgcn_perm(hi4, lo, 0x03020100u | ((q & 0x08080808u) >> 1)));
}

// Lossless repacked IQ3_XXS halved codebook: {+2,+6,+10,+14, +18,+22,+26,+31, -2,-6,-10,-14, -18,-22,-26,-31}
__device__ __forceinline__ int2 iq3xxs_lut16(uint32_t q4) {
    return vperm_lut16(q4, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
}

// Lossless repacked RP_Q2 (IQ1_S / IQ1_M): 1-instruction v_perm_b32 unpack of 4 x 2-bit codes -> int8x4
// neg=false (+1): {-7, +1, +9, 0} = 0x000901F9; neg=true (-1): {-9, -1, +7, 0} = 0x0007FFF7.
__device__ __forceinline__ int rp_q2_unpack4(uint8_t b, bool neg) {
    const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
    const uint32_t sel = (static_cast<uint32_t>(b) & 3u) |
                         ((static_cast<uint32_t>(b >> 2) & 3u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 3u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 3u) << 24);
    return static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, sel));
}

// Lossless repacked RP_Q3 (IQ2_XXS / IQ2_XS / IQ2_S): 1-instruction v_perm_b32 unpack of 4 x 3-bit codes -> int8x4
// {0:+8, 1:+25, 2:+43, 3:0, 4:-8, 5:-25, 6:-43, 7:0}.
__device__ __forceinline__ int rp_q3_unpack4(uint32_t sel) {
    return static_cast<int>(__builtin_amdgcn_perm(0x00D5E7F8u, 0x002B1908u, sel));
}

// 3-instruction sign expansion & bytewise two's complement for IQ3_XXS / IQ3_S / IQ2_S.
__device__ __forceinline__ int iq_sign_negate(uint32_t grid, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((grid ^ (t * 0xFFu)) + t);
}

// 2-instruction bytewise (x - 32) for Q6_K codes in [0..63].
__device__ __forceinline__ int sub32_bytes(uint32_t x) {
    return static_cast<int>((x + 0x60606060u) ^ 0x80808080u);
}

// Align-2 safe 32-bit load: single unaligned 32-bit load on RDNA4, two 16-bit loads on RDNA2/3.
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
#if GLIMMER_HIP_IS_GFX12
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

// WGP-safe LDS-only barrier: avoids global_inv scope:SCOPE_SE on gfx12 and prevents LLVM from
// sinking LDS stores past s_barrier in WGP mode on gfx11/gfx12.
__device__ __forceinline__ void lds_barrier() {
#if GLIMMER_HIP_IS_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif GLIMMER_HIP_IS_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Wave32 DPP butterfly sum (5 instructions on RDNA2/3/3.5/4, zero LDS traffic).
__device__ __forceinline__ float wsum32(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
#if defined(_WIN32) && GLIMMER_HIP_IS_GFX103
    v += __shfl_xor(v, 16, 32);
#else
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#endif
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
#endif
}

__device__ __forceinline__ float wmax32(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
#if defined(_WIN32) && GLIMMER_HIP_IS_GFX103
    v = fmaxf(v, __shfl_xor(v, 16, 32));
#else
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
#endif
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
#endif
}

// SWAR packed byte ops matching CUDA intrinsics.
constexpr uint32_t kHigh = 0x80808080u;

__device__ __forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}

__device__ __forceinline__ int vsubss4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    const uint32_t d  = static_cast<uint32_t>(vsub4(a, b));
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return static_cast<int>((d & ~mask) | (bound & mask));
}

__device__ __forceinline__ int vcmpne4(int a, int b) {
    const uint32_t t = static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
    const uint32_t nonzero = (((t & ~kHigh) + ~kHigh) | t) & kHigh;
    return static_cast<int>((nonzero >> 7) * 0xffu);
}

// Wave32 shuffle wrappers matching CUDA's 32-lane warp semantics (explicit sub-warp width=32).
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t /*mask*/, T val, int lane_mask, int width = 32) {
    return __shfl_xor(val, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t /*mask*/, T val, unsigned delta, int width = 32) {
    return __shfl_down(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t /*mask*/, T val, unsigned delta, int width = 32) {
    return __shfl_up(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t /*mask*/, T val, int src_lane, int width = 32) {
    return __shfl(val, src_lane, width);
}

__device__ __forceinline__ unsigned ballot_sync(uint32_t /*mask*/, int pred) {
    return static_cast<unsigned>(__ballot(pred));
}

__device__ __forceinline__ int any_sync(uint32_t /*mask*/, int pred) {
    return __any(pred);
}

}  // namespace strata::glimmer::hip_dev

#ifndef __dp4a
#define __dp4a(a, b, c) (::strata::glimmer::hip_dev::dp4a((a), (b), (c)))
#endif
#ifndef GLIMMER_DP4A
#define GLIMMER_DP4A(a, b, c) (::strata::glimmer::hip_dev::dp4a((a), (b), (c)))
#endif
#ifndef __byte_perm
#define __byte_perm(x, y, s) (::strata::glimmer::hip_dev::byte_perm((x), (y), (s)))
#endif
#ifndef __vsub4
#define __vsub4(a, b) (::strata::glimmer::hip_dev::vsub4((a), (b)))
#endif
#ifndef __vsubss4
#define __vsubss4(a, b) (::strata::glimmer::hip_dev::vsubss4((a), (b)))
#endif
#ifndef __vcmpne4
#define __vcmpne4(a, b) (::strata::glimmer::hip_dev::vcmpne4((a), (b)))
#endif
#ifndef __shfl_xor_sync
#define __shfl_xor_sync(...) (::strata::glimmer::hip_dev::shfl_xor_sync(__VA_ARGS__))
#endif
#ifndef __shfl_down_sync
#define __shfl_down_sync(...) (::strata::glimmer::hip_dev::shfl_down_sync(__VA_ARGS__))
#endif
#ifndef __shfl_up_sync
#define __shfl_up_sync(...) (::strata::glimmer::hip_dev::shfl_up_sync(__VA_ARGS__))
#endif
#ifndef __shfl_sync
#define __shfl_sync(...) (::strata::glimmer::hip_dev::shfl_sync(__VA_ARGS__))
#endif
#ifndef __ballot_sync
#define __ballot_sync(m, p) (::strata::glimmer::hip_dev::ballot_sync((m), (p)))
#endif
#ifndef __any_sync
#define __any_sync(m, p) (::strata::glimmer::hip_dev::any_sync((m), (p)))
#endif
#ifndef __trap
#define __trap() __builtin_trap()
#endif
#ifndef __nanosleep
#define __nanosleep(cycles) __builtin_amdgcn_s_sleep(1)
#endif

#endif  // defined(__HIPCC__)
