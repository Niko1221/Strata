#pragma once
#include "dflash_engine.hpp"
#include "glimmer/tp/tp.hpp"

namespace glimmer::draft {
// Decode only. Use ordinary append/prefix for prompt history. The two
// contiguous M16 KV projections share the runner's idle linear workspace.
// K/V and FC handles must be glimmer::linear::Weight objects. With a pair,
// FC and conv weights remain addressable as full tensors, but the two
// ranks read disjoint rows and all-gather the resulting BF16 columns.
// Fast attention changes proposal rounding. Conv gathers can cost more
// than the saved reads. Opt in to each separately after measuring.
struct Proposal {
    float* scratch; // >=9 MiB (34 x 16 x 32 x 520 bytes), cudaMalloc aligned, only during this call
    const comm::Rank* pair=nullptr;
    bool joint=true,fast_attention=false,split_fc=true,split_conv=false;
};
cudaError_t propose(const Model&,const Ops&,State*,const B* taps,Cache*,Scratch*,
                    Proposal,cudaStream_t);
}
