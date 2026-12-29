// SPDX-License-Identifier: MIT
// xe2_gemm2_api.hpp - what an engine calls.  F is a weight format (strata::xe2::Q4_K, ...).  Buffers, layouts and sizes: xe2_gemm2.hpp.  Requires bmg-g21 or bmg-g31.
//   const auto p = plan_gemm2<F>(M, N, K, cores);                           // cores = max_compute_units / 8.  Once per shape: it takes longer than a launch
//   quantize2<F>(q, {x, act, M, K});                                        // FP32 [M][K] -> act, once for all matrices that read the same activations
//   gemm2<F>(q, p.tokens, {w, act, y, M, N, K, p.split, p.rows, table});    // y[M][N] = W . x
//   many small matrices: gemm2_jobs, below
#pragma once
#include "xe2_gemm2.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
using Deps = std::vector<sycl::event>;
/// tokens per hardware thread: 8, 16 or 32
template <class F> sycl::event gemm2(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps = {});
/// A list of matrices in one launch: jobs and place are device-readable copies of what plan_jobs2 and gemm2_place filled in, groups is what gemm2_place returned
template <class F> sycl::event gemm2_jobs(sycl::queue& q, JobPlan2 p, const Gemm2Jobs& l, int groups, const Deps& deps = {});
/// pick: optional device array, token m is then row pick[m] of x, or empty if that is negative (the tokens of all experts, each expert starting at a multiple of 32)
template <class F> sycl::event quantize2(sycl::queue& q, const ActArgs& a, const int32_t* pick = nullptr, const Deps& deps = {});
}  // namespace strata::xe2