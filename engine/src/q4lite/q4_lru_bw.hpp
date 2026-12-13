// src/q4lite/q4_lru_bw.hpp - Zero-CPU-Sync In-Graph GPU Temporal-STRP LRU Expert Staging Cache
// for Partial-VRAM Blackwell GPUs (RTX 5080 16GB, RTX 5070 Ti 16GB, RTX 5090 32GB UD-Q8/high-ctx).
//
// Fixes Defect B6 (direct zero-copy PCIe SM warp stalls in q4_elastic.cu):
//   Instead of letting MoE compute warps dereference host-pinned slabs over PCIe Gen5 at 58 GB/s
//   (17x stall vs GDDR7), allocates a compact VRAM staging/LRU slot pool and runs:
//     1. k_bw_moe_lru_admit (1 CTA, 256 threads, CUDA-Graph safe, 0 CPU syncs): deduplicates routed
//        experts for layer `il`, checks `in_vram` + dynamic LRU slot table, evicts coldest LRU slot
//        on miss, emits `CopyPair` list, and writes an effective `d_eff_slabs[il * n_exp + e]` table
//        pointing 100% into GDDR7 VRAM for every active expert!
//     2. k_bw_moe_pcie5_fill (2 * sm_count CTAs, 256 threads, CUDA-Graph safe): coalesced uint4
//        __ldcs PCIe Gen5 transfer of missed slabs into GDDR7 LRU slots + pdl_launch_dependents().
//
// Pure data staging (0.0 ULP arithmetic change -> 100% bit-exact in both EXACT and FAST modes!).
#pragma once

#include "q4_model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite::gpu {

struct BwLruCopyPair {
    int32_t vram_slot;
    int32_t global_key;   // il * n_exp + eid
    int32_t body_bytes;
};

class BwMoeLru {
public:
    BwMoeLru() = default;
    ~BwMoeLru() { destroy(); }
    BwMoeLru(const BwMoeLru&) = delete;
    BwMoeLru& operator=(const BwMoeLru&) = delete;

    // Initialize dynamic VRAM LRU slot pool for partial-VRAM runs (when model.experts_host > 0).
    // Fails soft (returns true, active() == false) if VRAM headroom is insufficient.
    bool init(const GpuModel& m, int device, uint64_t keep_free, std::string& err);
    void destroy();

    // Synchronize static VRAM residency flags after ElasticExperts::publish() / take() / give().
    // Cheap H2D copy of n_layers * n_exp bytes (10 KB); call between forwards when resident set changed.
    void sync_residency(const GpuModel& m, cudaStream_t s);

    // CUDA-Graph capturable per-layer admit + PCIe5 fill.
    // Returns effective d_slab_ptrs table (always points to GDDR7 for every routed expert in ridx[0..n_pairs-1]).
    const uint8_t* const* admit_and_fill(
        int il, int n_pairs, const int* d_ridx,
        const uint8_t* const* base_slab_ptrs,
        const ExpertDesc* d_experts,
        cudaStream_t s);

    bool active() const { return active_; }
    int num_slots() const { return n_slots_; }
    uint64_t vram_bytes() const { return pool_bytes_; }

private:
    bool active_ = false;
    int device_ = 0;
    int sm_count_ = 84;
    int n_layers_ = 0;
    int n_exp_ = 0;
    int n_slots_ = 0;
    size_t slot_stride_ = 0;
    uint64_t pool_bytes_ = 0;

    uint8_t* d_pool_ = nullptr;              // [n_slots_][slot_stride_] GDDR7 dynamic LRU pool
    const uint8_t** d_eff_slabs_ = nullptr;  // [n_layers * n_exp] effective slab pointers
    uint8_t* d_in_vram_ = nullptr;           // [n_layers * n_exp] static VRAM flag from model.expert_in_vram
    int32_t* d_key_to_slot_ = nullptr;       // [n_layers * n_exp] dynamic LRU slot (-1 if not cached)
    int32_t* d_slot_to_key_ = nullptr;       // [n_slots_] global_key owning slot (-1 if empty)
    uint64_t* d_slot_stamp_ = nullptr;       // [n_slots_] LRU clock stamp
    uint64_t* d_clock_ = nullptr;            // [1] monotonic tick
    BwLruCopyPair* d_copies_ = nullptr;      // [256] per-layer miss copy descriptors
    int32_t* d_n_miss_ = nullptr;            // [1] miss count for current layer
    std::vector<uint8_t> last_in_vram_;      // tracks exact residency bitmask (catches 1-for-1 elastic swaps!)
};

}  // namespace strata::q4lite::gpu
