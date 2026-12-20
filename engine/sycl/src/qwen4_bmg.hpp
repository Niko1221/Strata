#pragma once

#include "strata/core/geometry.hpp"
#include "strata/sycl_queue.hpp"

namespace strata::qwen4_bmg {
inline bool supported(const sycl::device& device) {
    if constexpr (core::kCompiledGeometry.n_embd != 2048 || core::kCompiledGeometry.n_expert != 256 ||
                  core::kCompiledGeometry.n_expert_used != 8) return false;
    return intel_gpu_gen(device) == IntelGpuGen::Battlemage && !intel_gpu_xe3(device);
}
}
