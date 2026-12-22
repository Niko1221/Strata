// src/muse_glimmer/muse_glimmer_cuda.hpp - the Muse-Glimmer CUDA forward: what a CUDA build (STRATA_ENABLE_CUDA,
// never the HIP gfx906 configuration) adds to the reference runner.
//
// The CPU reference in forward.hpp stays the default and the fallback.  muse_glimmer_gpu.cu implements the same
// block and head on the card, one tensor materialized as F32 per matrix (this is the exactness-first path, not
// the quantized one: the real 21 GB file's rows are dequantized on the host and uploaded as F32, which only fits
// on a card for smaller models).

#pragma once

#include "forward.hpp"

namespace strata::muse_glimmer {

/// The tiered placement's budgets (opt-in: without it every weight stays resident, the default path).
/// A matrix that does not fit VRAM is streamed to the card per use from pinned RAM, pageable RAM, or an
/// NVMe spill file with a 64-bit seek index; the plan is ms/GiB-priced (placement.hpp).
struct PlacementOptions {
    std::string qsa_path;
    std::string julietta_layer0;
    int64_t vram_budget_mib = -1;   ///< the weights' VRAM; < 0: the card's free memory
    int64_t reserve_mib = -1;       ///< kept free beside the weights; < 0: 1024 when a budget is given
    int64_t ram_budget_mib = -1;    ///< host RAM for streamed weights (a quarter pinned, the rest pageable); < 0: none
    std::string nvme_dir;          ///< where the overflow spill file goes; empty: no spill
    bool print_placement = false;
    bool vram_only = false;  ///< prohibit host weight staging and hidden-state relay
    std::string julietta_draft;  ///< optional greedy proposal model, checked by the original target
    bool engram = false;  ///< enable batch verification for the optional Muse Engram reader
    std::vector<int64_t> overlay_layers;  ///< selected expert stacks with a separate verified backing file
    bool host_map_embedding = false;  ///< Windows CUDA, Q4_K only, under VRAM pressure and within the pinned quota
    std::string engram_corr;  ///< optional DSV4.1 DSE1 N-gram + mHC-Q8 GGUF/MGEC0001 corrector
    std::string dsv41_shard3;  ///< optional DSV4.1-Flash-1214 shard3 GGUF path for engram_corr
};

}  // namespace strata::muse_glimmer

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
    std::string pci_bus_id;
};

/// The CUDA devices this build can see (empty when none is usable).
std::vector<CudaDevice> cuda_devices();

/// The decision table for `cfg`'s matrices on `device` under `placement`'s budgets - the form
/// --print-placement prints.  It reads the tensors' sizes through `weights` and uploads nothing.
/// Empty (with err) when the device is not there.
std::string placement_table_for(const Config& cfg, const WeightSource& weights, int device,
                                const PlacementOptions& placement, std::string& err);

/// The CUDA forward of `cfg` with `weights` on `device` (0-based, CUDA's order), or nullptr with `err` when the
/// device is not there or its memory cannot hold the model.  `placement` (nullptr: the default path) spreads
/// the weights over VRAM, host RAM and an NVMe spill file; it is also what --print-placement prices.
std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int device, std::string& err,
                                       const PlacementOptions* placement = nullptr, int second = -1);

}  // namespace strata::muse_glimmer

#endif  // STRATA_HAVE_MUSE_GLIMMER_CUDA
