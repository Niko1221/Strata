// engine/src/nemochonk/nc_elastic_hip.hpp - Elastic VRAM (VMM) for HIP builds of strata-nemochonk.
// Same interface as nc_elastic.hpp's CUDA VMM helpers, on the HIP virtual memory API.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

inline uint64_t nc_vmm_granularity(int dev_id) {
    int vmm = 0;
    if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev_id) != hipSuccess || !vmm)
        return 0;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev_id;
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0)
        return 0;
    // ROCm can report a 4 KiB minimum, yet HIP then counts 2 MiB of used memory for every block. Map 2 MiB blocks, as
    // core/vmm.cpp does, or the next multiple of the driver's minimum.
    const uint64_t want = 2ull << 20;
    return ((uint64_t)g >= want) ? (uint64_t)g : (want + g - 1) / g * g;
}

inline uint64_t nc_vmm_chunk_new(int dev_id, uint64_t gran) {
    if (gran == 0) return 0;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev_id;
    hipMemGenericAllocationHandle_t h = nullptr;
    if (hipMemCreate(&h, (size_t)gran, &prop, 0) != hipSuccess) return 0;
    return (uint64_t)(uintptr_t)h;
}

inline void nc_vmm_chunk_free(uint64_t h) {
    if (h != 0) (void)hipMemRelease((hipMemGenericAllocationHandle_t)(uintptr_t)h);
}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() { release(); }
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&& o) noexcept
        : dev_id_(o.dev_id_), gran_(o.gran_), base_(o.base_), h_(std::move(o.h_)) {
        o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
    }
    NcVmmRange& operator=(NcVmmRange&& o) noexcept {
        if (this != &o) {
            release();
            dev_id_ = o.dev_id_; gran_ = o.gran_; base_ = o.base_; h_ = std::move(o.h_);
            o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
        }
        return *this;
    }

    bool reserve(int dev_id, uint64_t bytes) {
        release();
        const uint64_t g = nc_vmm_granularity(dev_id);
        if (g == 0 || bytes == 0) return false;
        const uint64_t n = (bytes + g - 1) / g;
        void* p = nullptr;
        if (hipMemAddressReserve(&p, (size_t)(n * g), 0, nullptr, 0) != hipSuccess) return false;
        dev_id_ = dev_id;
        gran_ = g;
        base_ = (uint64_t)(uintptr_t)p;
        h_.assign((size_t)n, 0);
        return true;
    }

    void release() {
        if (base_ == 0) return;
        for (int64_t i = 0; i < chunks(); ++i) nc_vmm_chunk_free(unmap(i));
        (void)hipMemAddressFree((void*)(uintptr_t)base_, (size_t)((uint64_t)h_.size() * gran_));
        base_ = 0;
        gran_ = 0;
        dev_id_ = -1;
        h_.clear();
    }

    uint8_t* base() const { return reinterpret_cast<uint8_t*>((uintptr_t)base_); }
    uint64_t granularity() const { return gran_; }
    int64_t chunks() const { return (int64_t)h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(size_t)i] != 0; }

    int64_t mapped_prefix() const {
        int64_t n = 0;
        while (n < chunks() && h_[(size_t)n] != 0) ++n;
        return n;
    }

    uint64_t mapped_bytes() const { return (uint64_t)mapped_prefix() * gran_; }

    uint64_t unmap(int64_t i) {
        if (!mapped(i)) return 0;
        const uint64_t h = h_[(size_t)i];
        if (hipMemUnmap((void*)(uintptr_t)(base_ + (uint64_t)i * gran_), (size_t)gran_) != hipSuccess) return 0;
        h_[(size_t)i] = 0;
        return h;
    }

    template <class TakeFn>
    bool map_range(int64_t lo, int64_t hi, TakeFn&& take) {
        lo = lo < 0 ? 0 : lo;
        hi = hi > chunks() ? chunks() : hi;
        int64_t run = -1;
        for (int64_t i = lo; i < hi; ++i) {
            if (mapped(i)) {
                if (run >= 0 && !commit_run(run, i)) return false;
                run = -1;
                continue;
            }
            uint64_t h = take();
            if (h == 0) h = nc_vmm_chunk_new(dev_id_, gran_);
            if (h == 0 || !map_one(i, h)) {
                if (h != 0) nc_vmm_chunk_free(h);
                if (run >= 0) commit_run(run, i);
                return false;
            }
            if (run < 0) run = i;
        }
        return run < 0 || commit_run(run, hi);
    }

private:
    bool map_one(int64_t i, uint64_t h) {
        if (hipMemMap((void*)(uintptr_t)(base_ + (uint64_t)i * gran_), (size_t)gran_, 0,
                      (hipMemGenericAllocationHandle_t)(uintptr_t)h, 0) != hipSuccess)
            return false;
        h_[(size_t)i] = h;
        return true;
    }

    bool commit_run(int64_t lo, int64_t hi) {
        if (hi <= lo) return true;
        hipMemAccessDesc d{};
        d.location.type = hipMemLocationTypeDevice;
        d.location.id = dev_id_;
        d.flags = hipMemAccessFlagsProtReadWrite;
        if (hipMemSetAccess((void*)(uintptr_t)(base_ + (uint64_t)lo * gran_),
                            (size_t)((uint64_t)(hi - lo) * gran_), &d, 1) == hipSuccess)
            return true;
        for (int64_t c = lo; c < hi; ++c) nc_vmm_chunk_free(unmap(c));
        return false;
    }

    int dev_id_ = -1;
    uint64_t gran_ = 0;
    uint64_t base_ = 0;
    std::vector<uint64_t> h_;
};

}  // namespace strata::nemochonk
