// src/muse_glimmer/muse_glimmer_cuda.hpp - the Muse-Glimmer CUDA forward: what a CUDA build (STRATA_ENABLE_CUDA,
// never the HIP gfx906 configuration) adds to the reference runner.
//
// The CPU reference in forward.hpp stays the default and the fallback.  muse_glimmer_gpu.cu implements the same
// block and head on the card, one tensor materialized as F32 per matrix (this is the exactness-first path, not
// the quantized one: the real 21 GB file's rows are dequantized on the host and uploaded as F32, which only fits
// on a card for smaller models).

#pragma once

#include "forward.hpp"

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA

#include <memory>
#include <string>
#include <vector>

namespace strata::muse_glimmer {

/// One CUDA device of this computer, in CUDA's order (0 first).
struct CudaDevice {
    int index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
};

/// The CUDA devices this build can see (empty when none is usable).
std::vector<CudaDevice> cuda_devices();

/// The CUDA forward of `cfg` with `weights` on `device` (0-based, CUDA's order), or nullptr with `err` when the
/// device is not there or its memory cannot hold the model.  The weights are read through `weights` once, as F32.
std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int device, std::string& err);

}  // namespace strata::muse_glimmer

#endif  // STRATA_HAVE_MUSE_GLIMMER_CUDA
