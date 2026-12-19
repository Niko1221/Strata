#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <string>
#if defined(_WIN32) && defined(STRATA_USE_HIP)
#include <windows.h>
#endif

namespace strata::core {

// Own a staging window until its last synchronous host-to-device copy.
class DenseStaging {
public:
    explicit DenseStaging(const char* label = "dense staging") : label_(label) {}
    DenseStaging(const DenseStaging&) = delete;
    DenseStaging& operator=(const DenseStaging&) = delete;
    ~DenseStaging() {
        if (!data_) return;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
        if (registered_) {
            if (const auto status = cudaHostUnregister(data_); status == cudaSuccess) {
                VirtualFree(data_, 0, MEM_RELEASE);
            } else {
                std::fprintf(stderr, "%s: hipHostUnregister failed: %s\n", label_, cudaGetErrorString(status));
            }
            return;
        }
#endif
        cudaFreeHost(data_);
    }

    bool allocate(size_t bytes, std::string& err) {
        void* allocated = nullptr;
        const auto status = cudaHostAlloc(&allocated, bytes, cudaHostAllocDefault);
        if (status == cudaSuccess && allocated) {
            data_ = allocated;
            return true;
        }
        err = "cudaHostAlloc for the staging buffers failed";
#if defined(_WIN32) && defined(STRATA_USE_HIP)
        err += " (" + std::to_string(bytes) + " bytes): " + cudaGetErrorString(status);
        if (status != cudaErrorMemoryAllocation) return false;
        (void) cudaGetLastError();
        void* pages = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!pages) {
            err += "; VirtualAlloc failed (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        const auto mark = cudaHostRegister(pages, bytes, hipHostRegisterDefault);
        if (mark != cudaSuccess) {
            err += std::string("; hipHostRegister failed: ") + cudaGetErrorString(mark);
            (void) cudaGetLastError();
            VirtualFree(pages, 0, MEM_RELEASE);
            return false;
        }
        data_ = pages;
        registered_ = true;
        err.clear();
        std::fprintf(stderr, "%s: using registered Windows pages (%zu bytes) after hipHostMalloc OOM\n", label_, bytes);
        return true;
#else
        return false;
#endif
    }

    void* data() const { return data_; }

private:
    const char* label_;
    void* data_ = nullptr;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    bool registered_ = false;
#endif
};

} // namespace strata::core
