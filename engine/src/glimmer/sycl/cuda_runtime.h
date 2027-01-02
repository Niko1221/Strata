#pragma once
// engine/src/glimmer/sycl/cuda_runtime.h
// Minimal SYCL-backed runtime shim ONLY on the SYCL include path so shared
// glimmer_model.hpp / glimmer_engine.hpp / glimmer_main.cpp compile verbatim
// with zero edits outside engine/src/glimmer/sycl/.

#include <cstddef>
#include <cstdint>

using cudaError_t = int;
using cudaStream_t = void*;

constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorInvalidValue = 11;
constexpr cudaError_t cudaErrorNoDevice = 100;
constexpr cudaError_t cudaErrorNotSupported = 801;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

constexpr unsigned int cudaHostAllocDefault = 0;
constexpr unsigned int cudaHostAllocPortable = 1;

enum cudaDeviceAttr {
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrClockRate = 13,
    cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76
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
};

namespace strata::glimmer::sycl_rt {
const char* error_string(cudaError_t err) noexcept;
cudaError_t get_device_count(int* count) noexcept;
cudaError_t set_device(int dev) noexcept;
cudaError_t get_device(int* dev) noexcept;
cudaError_t get_device_properties(cudaDeviceProp* prop, int dev) noexcept;
cudaError_t get_device_attribute(int* val, cudaDeviceAttr attr, int dev) noexcept;
cudaError_t mem_get_info(size_t* free_b, size_t* total_b) noexcept;
cudaError_t malloc_device(void** ptr, size_t bytes) noexcept;
cudaError_t free_device(void* ptr) noexcept;
cudaError_t malloc_host(void** ptr, size_t bytes) noexcept;
cudaError_t free_host(void* ptr) noexcept;
cudaError_t memcpy_sync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) noexcept;
cudaError_t memset_sync(void* dst, int value, size_t bytes) noexcept;
} // namespace strata::glimmer::sycl_rt

inline const char* cudaGetErrorString(cudaError_t err) noexcept {
    return strata::glimmer::sycl_rt::error_string(err);
}
inline cudaError_t cudaGetDeviceCount(int* count) noexcept {
    return strata::glimmer::sycl_rt::get_device_count(count);
}
inline cudaError_t cudaSetDevice(int dev) noexcept {
    return strata::glimmer::sycl_rt::set_device(dev);
}
inline cudaError_t cudaGetDevice(int* dev) noexcept {
    return strata::glimmer::sycl_rt::get_device(dev);
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) noexcept {
    return strata::glimmer::sycl_rt::get_device_properties(prop, dev);
}
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) noexcept {
    return strata::glimmer::sycl_rt::get_device_attribute(val, attr, dev);
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) noexcept {
    return strata::glimmer::sycl_rt::mem_get_info(free_b, total_b);
}
inline cudaError_t cudaMalloc(void** ptr, size_t bytes) noexcept {
    return strata::glimmer::sycl_rt::malloc_device(ptr, bytes);
}
template <typename T>
inline cudaError_t cudaMalloc(T** ptr, size_t bytes) noexcept {
    return strata::glimmer::sycl_rt::malloc_device(reinterpret_cast<void**>(ptr), bytes);
}
inline cudaError_t cudaFree(void* ptr) noexcept {
    return strata::glimmer::sycl_rt::free_device(ptr);
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int /*flags*/ = 0) noexcept {
    return strata::glimmer::sycl_rt::malloc_host(ptr, bytes);
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** ptr, size_t bytes, unsigned int /*flags*/ = 0) noexcept {
    return strata::glimmer::sycl_rt::malloc_host(reinterpret_cast<void**>(ptr), bytes);
}
inline cudaError_t cudaFreeHost(void* ptr) noexcept {
    return strata::glimmer::sycl_rt::free_host(ptr);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) noexcept {
    return strata::glimmer::sycl_rt::memcpy_sync(dst, src, bytes, kind);
}
inline cudaError_t cudaMemset(void* dst, int value, size_t bytes) noexcept {
    return strata::glimmer::sycl_rt::memset_sync(dst, value, bytes);
}
inline cudaError_t cudaGetLastError() noexcept { return cudaSuccess; }
