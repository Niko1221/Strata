// ncx_elastic_hip.hpp - elastic KV buffers on the HIP virtual memory management API (hipMemAddressReserve / hipMemCreate / hipMemMap).
// The address range of each KV buffer is reserved for the full context up front (pointers stay valid, kernels see one flat array);
// physical memory is mapped in 2 MiB chunks only as the context grows and unmapped when the context is reset. Nothing is paged out:
// the chunks are device allocations, so Windows (WDDM) / Linux (KFD) never has to evict anything for the KV cache.
// HIP only (STRATA_USE_HIP); the CUDA build keeps its plain cudaMalloc buffers.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ncx {

class ElasticBuf {
public:
    static constexpr size_t kChunk = 2u << 20;  // 2 MiB (a multiple of the 64 KiB granularity)

    static bool supported(int dev) {
        int v = 0;
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || !v) return false;
        return true;
    }

    bool reserve(int dev, size_t bytes) {
        dev_ = dev;
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev;
        size_t gran = 0;
        if (hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0 || kChunk % gran != 0) return false;
        const size_t n = (bytes + kChunk - 1) / kChunk;
        void* p = nullptr;
        if (hipMemAddressReserve(&p, n * kChunk, 0, nullptr, 0) != hipSuccess) return false;
        base_ = static_cast<uint8_t*>(p);
        h_.assign(n, nullptr);
        mapped_ = 0;
        return true;
    }

    uint8_t* base() const { return base_; }
    size_t mapped_bytes() const { return mapped_ * kChunk; }
    size_t reserved_bytes() const { return h_.size() * kChunk; }

    // make [0, bytes) backed by device memory
    bool ensure(size_t bytes) {
        const size_t need = (bytes + kChunk - 1) / kChunk;
        if (need > h_.size()) return false;
        while (mapped_ < need) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, kChunk, &prop_, 0) != hipSuccess) return false;
            uint8_t* at = base_ + mapped_ * kChunk;
            if (hipMemMap(at, kChunk, 0, h, 0) != hipSuccess) { hipMemRelease(h); return false; }
            hipMemAccessDesc acc = {};
            acc.location = prop_.location;
            acc.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(at, kChunk, &acc, 1) != hipSuccess) { hipMemUnmap(at, kChunk); hipMemRelease(h); return false; }
            hipMemset(at, 0, kChunk);  // fresh physical memory is not guaranteed to be zero; kernels read masked tile tails of the KV (garbage x 0 weight must not be NaN)
            h_[mapped_++] = h;
        }
        return true;
    }

    // give back everything above `bytes` (the stream must be idle)
    void trim(size_t bytes) {
        const size_t keep = (bytes + kChunk - 1) / kChunk;
        while (mapped_ > keep) {
            --mapped_;
            hipMemUnmap(base_ + mapped_ * kChunk, kChunk);
            hipMemRelease(h_[mapped_]);
            h_[mapped_] = nullptr;
        }
    }

    void release() {
        trim(0);
        if (base_) hipMemAddressFree(base_, h_.size() * kChunk);
        base_ = nullptr;
        h_.clear();
    }

private:
    int dev_ = 0;
    hipMemAllocationProp prop_ = {};
    uint8_t* base_ = nullptr;
    std::vector<hipMemGenericAllocationHandle_t> h_;
    size_t mapped_ = 0;
};

}  // namespace ncx
#endif
