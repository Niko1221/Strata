#pragma once
// engine/src/dsv41/sycl/compat/cuda_runtime.h
// Cleanroom Intel SYCL-backed CUDA runtime compatibility shim for strata-dsv41.
// Only on the SYCL include path so shared ds4_model.cu / headers compile verbatim.

#include <cstddef>
#include <cstdint>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;

constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorInvalidValue = 11;
constexpr cudaError_t cudaErrorNoDevice = 100;
constexpr cudaError_t cudaErrorNotReady = 600;
constexpr cudaError_t cudaErrorNotSupported = 801;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

enum cudaDataType {
    CUDA_R_16F = 2,
    CUDA_R_32F = 0,
    CUDA_R_16BF = 14
};

constexpr unsigned int cudaHostAllocDefault = 0;
constexpr unsigned int cudaHostAllocPortable = 1;
constexpr unsigned int cudaHostAllocMapped = 2;

constexpr unsigned int cudaHostRegisterDefault = 0;
constexpr unsigned int cudaHostRegisterPortable = 1;
constexpr unsigned int cudaHostRegisterMapped = 2;
constexpr unsigned int cudaHostRegisterReadOnly = 8;

constexpr unsigned int cudaStreamDefault = 0;
constexpr unsigned int cudaStreamNonBlocking = 1;

constexpr unsigned int cudaEventDefault = 0;
constexpr unsigned int cudaEventDisableTiming = 2;

enum cudaDeviceAttr {
    cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrCanUseHostPointerForRegisteredMem = 91,
    cudaDevAttrHostRegisterReadOnlySupported = 128
};

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    int multiProcessorCount;
    int memoryBusWidth;
    int major;
    int minor;
    int integrated;
    int clockRate;
    char gcnArchName[256];
};

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) noexcept : x(vx), y(vy), z(vz) {}
};

struct alignas(16) uint4 {
    unsigned int x, y, z, w;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
struct alignas(16) int4 {
    int x, y, z, w;
};
struct alignas(8) uint2 {
    unsigned int x, y;
};
struct alignas(8) int2 {
    int x, y;
};
struct alignas(8) float2 {
    float x, y;
};

namespace strata::ds4::sycl_rt {
const char* error_string(cudaError_t err) noexcept;
cudaError_t get_last_error() noexcept;
cudaError_t get_device_count(int* count) noexcept;
cudaError_t set_device(int dev) noexcept;
cudaError_t get_device(int* dev) noexcept;
cudaError_t get_device_properties(cudaDeviceProp* prop, int dev) noexcept;
cudaError_t get_device_attribute(int* val, cudaDeviceAttr attr, int dev) noexcept;
cudaError_t get_pci_bus_id(char* buf, int len, int dev) noexcept;
cudaError_t device_synchronize() noexcept;
cudaError_t mem_get_info(size_t* free_b, size_t* total_b) noexcept;

cudaError_t malloc_device(void** ptr, size_t bytes) noexcept;
cudaError_t free_device(void* ptr) noexcept;
cudaError_t malloc_host(void** ptr, size_t bytes, unsigned int flags) noexcept;
cudaError_t free_host(void* ptr) noexcept;
cudaError_t host_get_device_pointer(void** pdev, void* phost, unsigned int flags) noexcept;
cudaError_t host_register(void* ptr, size_t bytes, unsigned int flags) noexcept;
cudaError_t host_unregister(void* ptr) noexcept;

cudaError_t memcpy_sync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) noexcept;
cudaError_t memcpy_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) noexcept;
cudaError_t memcpy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                      cudaMemcpyKind kind) noexcept;
cudaError_t memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                            cudaMemcpyKind kind, cudaStream_t stream) noexcept;
cudaError_t memset_sync(void* dst, int value, size_t bytes) noexcept;
cudaError_t memset_async(void* dst, int value, size_t bytes, cudaStream_t stream) noexcept;

cudaError_t stream_create_with_flags(cudaStream_t* stream, unsigned int flags) noexcept;
cudaError_t stream_destroy(cudaStream_t stream) noexcept;
cudaError_t stream_synchronize(cudaStream_t stream) noexcept;
cudaError_t stream_query(cudaStream_t stream) noexcept;
cudaError_t stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags) noexcept;

cudaError_t event_create(cudaEvent_t* event) noexcept;
cudaError_t event_create_with_flags(cudaEvent_t* event, unsigned int flags) noexcept;
cudaError_t event_destroy(cudaEvent_t event) noexcept;
cudaError_t event_record(cudaEvent_t event, cudaStream_t stream) noexcept;
cudaError_t event_synchronize(cudaEvent_t event) noexcept;
cudaError_t event_query(cudaEvent_t event) noexcept;
cudaError_t event_elapsed_time(float* ms, cudaEvent_t start, cudaEvent_t end) noexcept;
}  // namespace strata::ds4::sycl_rt

inline const char* cudaGetErrorString(cudaError_t err) noexcept {
    return strata::ds4::sycl_rt::error_string(err);
}
inline cudaError_t cudaGetLastError() noexcept {
    return strata::ds4::sycl_rt::get_last_error();
}
inline cudaError_t cudaGetDeviceCount(int* count) noexcept {
    return strata::ds4::sycl_rt::get_device_count(count);
}
inline cudaError_t cudaSetDevice(int dev) noexcept {
    return strata::ds4::sycl_rt::set_device(dev);
}
inline cudaError_t cudaGetDevice(int* dev) noexcept {
    return strata::ds4::sycl_rt::get_device(dev);
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) noexcept {
    return strata::ds4::sycl_rt::get_device_properties(prop, dev);
}
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) noexcept {
    return strata::ds4::sycl_rt::get_device_attribute(val, attr, dev);
}
inline cudaError_t cudaDeviceGetPCIBusId(char* buf, int len, int dev) noexcept {
    return strata::ds4::sycl_rt::get_pci_bus_id(buf, len, dev);
}
inline cudaError_t cudaDeviceSynchronize() noexcept {
    return strata::ds4::sycl_rt::device_synchronize();
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) noexcept {
    return strata::ds4::sycl_rt::mem_get_info(free_b, total_b);
}
inline cudaError_t cudaMalloc(void** ptr, size_t bytes) noexcept {
    return strata::ds4::sycl_rt::malloc_device(ptr, bytes);
}
template <typename T>
inline cudaError_t cudaMalloc(T** ptr, size_t bytes) noexcept {
    return strata::ds4::sycl_rt::malloc_device(reinterpret_cast<void**>(ptr), bytes);
}
inline cudaError_t cudaFree(void* ptr) noexcept {
    return strata::ds4::sycl_rt::free_device(ptr);
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int flags = cudaHostAllocDefault) noexcept {
    return strata::ds4::sycl_rt::malloc_host(ptr, bytes, flags);
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** ptr, size_t bytes, unsigned int flags = cudaHostAllocDefault) noexcept {
    return strata::ds4::sycl_rt::malloc_host(reinterpret_cast<void**>(ptr), bytes, flags);
}
inline cudaError_t cudaFreeHost(void* ptr) noexcept {
    return strata::ds4::sycl_rt::free_host(ptr);
}
inline cudaError_t cudaHostGetDevicePointer(void** pdev, void* phost, unsigned int flags = 0) noexcept {
    return strata::ds4::sycl_rt::host_get_device_pointer(pdev, phost, flags);
}
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pdev, void* phost, unsigned int flags = 0) noexcept {
    return strata::ds4::sycl_rt::host_get_device_pointer(reinterpret_cast<void**>(pdev), phost, flags);
}
inline cudaError_t cudaHostRegister(void* ptr, size_t bytes, unsigned int flags) noexcept {
    return strata::ds4::sycl_rt::host_register(ptr, bytes, flags);
}
inline cudaError_t cudaHostUnregister(void* ptr) noexcept {
    return strata::ds4::sycl_rt::host_unregister(ptr);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) noexcept {
    return strata::ds4::sycl_rt::memcpy_sync(dst, src, bytes, kind);
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t stream = nullptr) noexcept {
    return strata::ds4::sycl_rt::memcpy_async(dst, src, bytes, kind, stream);
}
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                cudaMemcpyKind kind) noexcept {
    return strata::ds4::sycl_rt::memcpy_2d(dst, dpitch, src, spitch, width, height, kind);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                     size_t height, cudaMemcpyKind kind, cudaStream_t stream = nullptr) noexcept {
    return strata::ds4::sycl_rt::memcpy_2d_async(dst, dpitch, src, spitch, width, height, kind, stream);
}
inline cudaError_t cudaMemset(void* dst, int value, size_t bytes) noexcept {
    return strata::ds4::sycl_rt::memset_sync(dst, value, bytes);
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, size_t bytes, cudaStream_t stream = nullptr) noexcept {
    return strata::ds4::sycl_rt::memset_async(dst, value, bytes, stream);
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) noexcept {
    return strata::ds4::sycl_rt::stream_create_with_flags(stream, flags);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) noexcept {
    return strata::ds4::sycl_rt::stream_destroy(stream);
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) noexcept {
    return strata::ds4::sycl_rt::stream_synchronize(stream);
}
inline cudaError_t cudaStreamQuery(cudaStream_t stream) noexcept {
    return strata::ds4::sycl_rt::stream_query(stream);
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) noexcept {
    return strata::ds4::sycl_rt::stream_wait_event(stream, event, flags);
}
inline cudaError_t cudaEventCreate(cudaEvent_t* event) noexcept {
    return strata::ds4::sycl_rt::event_create(event);
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) noexcept {
    return strata::ds4::sycl_rt::event_create_with_flags(event, flags);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) noexcept {
    return strata::ds4::sycl_rt::event_destroy(event);
}
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr) noexcept {
    return strata::ds4::sycl_rt::event_record(event, stream);
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) noexcept {
    return strata::ds4::sycl_rt::event_synchronize(event);
}
inline cudaError_t cudaEventQuery(cudaEvent_t event) noexcept {
    return strata::ds4::sycl_rt::event_query(event);
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) noexcept {
    return strata::ds4::sycl_rt::event_elapsed_time(ms, start, end);
}
