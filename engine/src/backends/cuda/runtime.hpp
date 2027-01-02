#pragma once
#include <cuda_runtime.h>
#include "startup.hpp"
#include "prepared_moe.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include <algorithm>
#include <vector>
#include <optional>
#include <cstdio>

namespace strata::cuda_provider {
// Application-owned, built once before verifier setup. No first-caller state.
class DeviceProviders {
    std::vector<Provider> values_;
public:
    bool initialize(int count, bool homogeneous, StartupPolicy start, ExpertDefaults settings, int toolkit) {
        if (!values_.empty() || count < 1 || start.malformed) return false;
        std::vector<Provider> ready;
        ready.reserve(count);
        for (int device = 0; device < count; ++device) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.warpSize <= 0) return false;
            const execution::DeviceLimits limits{p.multiProcessorCount, p.maxThreadsPerMultiProcessor / p.warpSize,
                p.sharedMemPerMultiprocessor, (std::max)(p.sharedMemPerBlock, p.sharedMemPerBlockOptin),
                static_cast<std::size_t>(p.l2CacheSize), p.totalGlobalMem, p.maxThreadsPerBlock};
            auto local = settings;
            local.legacy_routes |= p.major != 12 || p.minor != 0 || start.compatibility.emulate != 0;
            auto owner = make_cuda_provider({{execution::Backend::cuda, 10*p.major+p.minor, limits, p.integrated != 0},
                start.compatibility, local, homogeneous, toolkit, core::kCompiledGeometry.n_expert_used,
                nv8211_device(device), core::wide_lfuse_16_enabled(), Tier::portable});
            if (!owner) return false;
            ready.push_back(*owner);
        }
        values_.swap(ready);
        return true;
    }
    const Provider* at(int device) const noexcept {
        return device >= 0 && std::size_t(device) < values_.size() ? &values_[device] : nullptr;
    }
};
} // namespace strata::cuda_provider
