// SPDX-License-Identifier: MIT
// xe2_prompt_moe_api.hpp - what an engine calls for the experts of a prompt: two launches per layer for 64 to 4096 tokens at once.  Requires bmg-g21 or bmg-g31.
//   once:            const MoepShape z{M, E, top, D, H, R, cores, l2};     M: tokens of the largest prompt part;  l2: q.get_device().get_info<sycl::info::device::global_mem_cache_size>()
//                    plan: moep_plan_bytes(z);  work: moep_work_bytes<F, FD>(z);  state: moep_state_bytes(z), zeroed once;  route state: moep_route_state_bytes(M), zeroed once.
//                    One set of these buffers serves all layers, because they run one after the other
//   once per layer:  MoepLayer l = moep_layer<F, FD>(z, experts, x, plan, work, state, y, table, table_down);      -> 256 bytes in device memory
//   every step:      prompt_route<RowsF16>(q, route);     input [M][D] -> logits, experts and weights of every token, and the plan
//                    prompt_moe<F, FD>(q, layer);         y[M][R] = sum over the experts of a token of p * down(silu(gate x) * up x), overwritten
// Neither launch has an argument that changes from step to step: put the number of tokens of a part into device memory (MoepRoute::count), then recorded launches can be replayed.
// If the CPU does the routing: std::vector<uint8_t> p = moep_plan(z, M, who, weights), or with lists per expert; copy it to the plan buffer and launch only prompt_moe.
// If the router matrix is quantized: make the logits with gemm2 and launch prompt_route<Given>.
// F: format of gate and up.  FD: format of down.  Structures, sizes and how it works: xe2_moep.hpp and xe2_moep_route.hpp.
#pragma once
#include "xe2_moep.hpp"
#include "xe2_moep_route.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
/// R: RowsF16 or RowsF32 (the router matrix as in the GGUF file), or Given (a.logits is the input)
template <class R> sycl::event prompt_route(sycl::queue& q, const MoepRoute& a, const std::vector<sycl::event>& deps = {});
/// workers: work-groups of the launch, 0 = 2 per Xe core.  Launches with the same work, plan or state buffer must not overlap
template <class F, class FD = F> sycl::event prompt_moe(sycl::queue& q, const MoepLayer* layer, const std::vector<sycl::event>& deps = {}, int workers = 0);
}  // namespace strata::xe2
