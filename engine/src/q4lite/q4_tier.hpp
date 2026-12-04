// src/q4lite/q4_tier.hpp - which routed experts live in VRAM when the card cannot hold all of them (the 12 GB fit).
//
// The expert slabs of Section 4 are addressed through the slab_ptrs table (one pointer per (layer, expert)); a pointer may point into the VRAM pool or into pinned host memory
// that the kernels read in place over PCIe.  expert_hot_order() ranks the 10240 (layer, expert) pairs hottest first from the file's own profile; GpuModel::load_experts()
// (q4_tier.cu) fills the VRAM pool with the best ones that fit the budget and puts the rest into pinned host memory.
#pragma once

#include "strata/q4lite/q4_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

// The (layer, expert) pairs k = il * n_exp + eid, hottest first.  Source: Section 1 `sq.expert_profile_strp` (activation counts) when it parses, else `sq.rank_map`
// (per layer: the experts in rank order, ranks interleaved over layers), else expert id order.  `how` says which one was used.
bool expert_hot_order(const Q4File& f, std::vector<uint32_t>& order, std::string& how);

// Free device memory in bytes as the budget code should see it (q4_tier.cu).  Discrete cards: cudaMemGetInfo.  Integrated GPUs (cudaDevAttrIntegrated, GB10 / Strix / Apple-style
// unified memory) share the system RAM and cudaMemGetInfo counts the page cache as used: there it is /proc/meminfo MemAvailable minus 6 GiB for the OS (Linux).
// total_bytes / integrated may be null.
uint64_t q4_free_device_bytes(int device, uint64_t* total_bytes = nullptr, bool* integrated = nullptr);

// text for --info: what the profile / rank map blobs of the file look like (first bytes, sizes)
std::string describe_profile(const Q4File& f);

}  // namespace strata::q4lite
