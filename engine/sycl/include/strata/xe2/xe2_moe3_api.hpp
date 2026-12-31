// SPDX-License-Identifier: MIT
// xe2_moe3_api.hpp - what an engine calls for a mixture-of-experts layer in one launch.  Requires bmg-g21 or bmg-g31.  Structures, sizes and the plan: xe2_moe3.hpp.
//   once per layer:  Moe3Layer::of(room, experts, act, h, state, y, D, H, R, table, table_down)  -> device memory
//   every step:      const Moe3Plan p = moe3_plan({M, D, H, R, cores, cost2<F>(), cost2<FD>()}, E, expert_ids, token_offsets, tokens, weights, -1, &room);      // on the CPU; copy p.bytes to the device
//                    if (p.packed) quantize2<F>(q, {x, act, p.entries * 32, D}, pick);     // else the activations of the batch: quantize2 without pick, or norm2(..., Layout2::Batch, ...)
//                    moe3<F, FD>(q, p.tokens, M, layer, plan);
// F: format of gate and up.  FD: format of down.  Launches with the same h or state must not overlap.
#pragma once
#include "xe2_moe3.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
/// tokens per thread: Moe3Plan::tokens (or more).  M: tokens of the step (or more).  workers: work-groups, 0 = 2 per Xe core
template <class F, class FD = F> sycl::event moe3(sycl::queue& q, int tokens, int M, const Moe3Layer* layer, const uint8_t* plan, const std::vector<sycl::event>& deps = {}, int workers = 0);
}  // namespace strata::xe2
