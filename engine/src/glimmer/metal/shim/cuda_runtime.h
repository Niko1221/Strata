#pragma once
// engine/src/glimmer/metal/shim/cuda_runtime.h
// Minimal Apple Silicon Metal compatibility header so unmodified glimmer_main.cpp
// can include glimmer_engine.hpp -> glimmer_model.hpp without a CUDA SDK.

#include <cstddef>
#include <cstdlib>
#include <cstring>

typedef int cudaError_t;
static constexpr cudaError_t cudaSuccess = 0;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

static constexpr unsigned int cudaHostAllocDefault = 0;
static constexpr unsigned int cudaHostAllocPortable = 1;

enum cudaDeviceAttr {
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrClockRate = 13
};

struct cudaDeviceProp {
    int multiProcessorCount = 1;
    int memoryBusWidth = 256;
};

inline const char* cudaGetErrorString(cudaError_t) noexcept { return "metal-backend"; }
inline cudaError_t cudaSetDevice(int) noexcept { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** ptr, size_t bytes) noexcept {
    *ptr = (bytes > 0) ? std::malloc(bytes) : nullptr;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* ptr) noexcept {
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) noexcept {
    *ptr = (bytes > 0) ? std::malloc(bytes) : nullptr;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* ptr) noexcept {
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) noexcept {
    if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) noexcept {
    if (prop) {
        prop->multiProcessorCount = 1;
        prop->memoryBusWidth = 256;
    }
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr, int) noexcept {
    if (val) *val = 1;
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) noexcept {
    if (free_b) *free_b = 0;
    if (total_b) *total_b = 0;
    return cudaSuccess;
}
