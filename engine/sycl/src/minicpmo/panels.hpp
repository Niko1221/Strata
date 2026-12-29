#pragma once

#include "../prefill/bmg_direct_experts.hpp"

namespace strata::minicpmo {
// Specialized for the packed Q4_K gate/up and Q6_K down matrices of the
// OpenBMB Q4_K_M file. Q4_K down already has a tiled implementation.
void gate_up(sycl::queue& q, const prefill::bmg_direct::DeviceBatch& plan);
void down_q6(sycl::queue& q, const prefill::bmg_direct::DeviceBatch& plan);
} // namespace strata::minicpmo
