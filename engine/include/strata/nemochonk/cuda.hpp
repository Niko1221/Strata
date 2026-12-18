// include/strata/nemochonk/cuda.hpp - the NemoChonk CUDA forward (opt-in, STRATA_NEMOCHONK_CUDA=1).
//
// A CUDA build of the runner also compiles src/nemochonk/nemochonk_gpu.cu (STRATA_HAVE_NEMOCHONK_CUDA):
// the same forward as forward.hpp's CPU reference, with the matrix products on the engine's native
// quantized GEMV kernels (IQ1_S and the other IQ formats, Q8_0, Q2_K, ... read in their GGUF form) and
// the small algebra (wide residual, norms, conv, GDP delta rule, attention) in kernels of its own.
// Weights are streamed into a bounded device cache, layer by layer: the model is never resident.
// The CPU reference stays the default and the fallback; STRATA_NEMOCHONK_CUDA=1 asks for the GPU.
#pragma once

#include "strata/nemochonk/forward.hpp"
#include "strata/nemochonk/placement.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// True when the CUDA path is built and STRATA_NEMOCHONK_CUDA asks for it (1 / on / true / yes; unset = off).
bool cuda_requested();

/// True when the CUDA path is built and a CUDA device is visible.
bool cuda_available();

/// One visible CUDA device's memory, for the placement planner's VRAM budget.
struct CudaDeviceMemory {
    int device = 0;
    int64_t free_bytes = 0;
    int64_t total_bytes = 0;
};

/// Every visible CUDA device's free and total memory (empty when none is visible).
std::vector<CudaDeviceMemory> cuda_device_memory();

/// The CUDA forward over the same tensor source as the CPU Model, or nullptr with `err` when there is
/// no device or an allocation fails.  `context` is the positions the K/V and indexer caches hold.
/// `plan` (optional) places the experts by tier: its VRAM share caps the weight cache, its RAM share
/// stages evicted weights, its paths take the spill, and CPU-lane experts run their GEMV on the host.
/// nullptr keeps the streaming default.
std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int64_t context,
                                       std::string& err, const PlacementPlan* plan = nullptr);

}  // namespace strata::nemochonk