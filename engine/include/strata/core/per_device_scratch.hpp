// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/per_device_scratch.hpp - Per-device growable scratch pointer holder.
//
// Prevents cross-device pointer aliasing and concurrent free/realloc races when layer-split
// stages or pipelined workers run on multiple GPUs inside one process.
#pragma once

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#endif

#include <cstdint>
#include <mutex>
#include <utility>

namespace strata::core {

template <class T, int MaxDevices = 64>
class PerDeviceScratch {
public:
    static constexpr int kMaxDevices = MaxDevices;

    struct Lease {
        T* ptr = nullptr;
        bool allocated = false;
        std::unique_lock<std::mutex> lock{};
    };

    template <class SyncFn, class FreeFn, class AllocFn>
    Lease ensure(int dev, int64_t need, int64_t preferred,
                 SyncFn&& sync_fn, FreeFn&& free_fn, AllocFn&& alloc_fn) {
        if (dev < 0 || dev >= MaxDevices || need <= 0) {
            return {nullptr, false, {}};
        }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        Slot& slot = slots_[scratch_slot(dev, MaxDevices)];   // (STRATA_PP_TWIN: one per prompt unit)
#else
        Slot& slot = slots_[dev];
#endif
        std::unique_lock<std::mutex> lock(slot.mu);
        if (slot.ptr != nullptr && need <= slot.cap) {
            return {slot.ptr, false, std::move(lock)};
        }
        if (slot.ptr != nullptr) {
            sync_fn();
            free_fn(slot.ptr);
            slot.ptr = nullptr;
            slot.cap = 0;
        }
        const int64_t primary = preferred > need ? preferred : need;
        T* p = nullptr;
        if (alloc_fn(&p, primary) && p != nullptr) {
            slot.ptr = p;
            slot.cap = primary;
            return {p, true, std::move(lock)};
        }
        if (primary > need) {
            p = nullptr;
            if (alloc_fn(&p, need) && p != nullptr) {
                slot.ptr = p;
                slot.cap = need;
                return {p, true, std::move(lock)};
            }
        }
        return {nullptr, false, {}};
    }

private:
    struct Slot {
        T* ptr = nullptr;
        int64_t cap = 0;
        std::mutex mu;
    };

    Slot slots_[MaxDevices]{};
};

}  // namespace strata::core
