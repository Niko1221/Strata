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
    DenseStaging() = default;
    DenseStaging(const DenseStaging&) = delete;
    DenseStaging& operator=(const DenseStaging&) = delete;
    ~DenseStaging() {
        if (!data_) return;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
        if (registered_) {
            if (const auto status = cudaHostUnregister(data_); status == cudaSuccess) {
                VirtualFree(data_, 0, MEM_RELEASE);
            } else {
                std::fprintf(stderr, "dense staging: hipHostUnregister failed: %s\n", cudaGetErrorString(status));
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
        std::fprintf(stderr, "dense staging: using registered Windows pages (%zu MiB) after hipHostMalloc OOM\n", bytes >> 20);
        return true;
#else
        return false;
#endif
    }

    void* data() const { return data_; }

private:
    void* data_ = nullptr;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    bool registered_ = false;
#endif
};

} // namespace strata::core
