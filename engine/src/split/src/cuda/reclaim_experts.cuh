#pragma once
#include "model.hpp"

namespace fnx {
// Called after all readers of the borrowed regions have completed. The base pool
// keeps its owners. Misses for the displaced experts will fetch their host copies.
static __global__ void reclaim_expert_slots(ExpertCache ec, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int slot = ec.n_slots + i;
    if (const int expert = ec.owner[slot]; expert >= 0) {
        ec.slot_of[expert] = -1;
        ec.ep_gu[expert] = ec.host_gu[expert];
        ec.ep_dn[expert] = ec.host_dn[expert];
    }
    ec.owner[slot] = -1;
    ec.ref[slot] = 0;
    ec.extra_slots[i] = nullptr;
    if (i == 0) {
        *ec.extra_count = 0;
        ec.hand[0] = 0;
    }
}
}  // namespace fnx
