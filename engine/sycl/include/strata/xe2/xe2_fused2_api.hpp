// SPDX-License-Identifier: MIT
// xe2_fused2_api.hpp - what an engine calls for the fused steps of a decode or verify batch.  Requires bmg-g21 or bmg-g31.  Structures and sizes: xe2_norm2.hpp, xe2_moe2.hpp.
//   norm2<Act::Q8_K>(q, Layout2::Batch, {x, delta, weight, act, M, K, eps});              // residual add, RMS norm, int8 activations: one launch
//   auto e = moe2<F>(q, tokens, {jobs, slots, h, y, njobs, M, D, H, table});              // tokens: 8, 16 or 32, at least the largest ntok.  Two launches, chained
#pragma once
#include "xe2_moe2.hpp"
#include "xe2_norm2.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
struct Moe2Events { sycl::event up, down; };
template <class F> Moe2Events moe2(sycl::queue& q, int tokens, const Moe2Args& a, const std::vector<sycl::event>& deps = {});
template <Act T> sycl::event norm2(sycl::queue& q, Layout2 out, const Norm2Args& a, const std::vector<sycl::event>& deps = {});
}  // namespace strata::xe2