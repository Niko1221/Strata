// SPDX-License-Identifier: MIT
// xe2_iqx_api.hpp - what an engine calls for IQ2 and IQ3 matrices.  F is the tile format or the GGUF rows (RawIQ2_XS, ...):
//   using T = IqTiles<IQ3_S>;                                               // the tiles to use: IQ3_S_A (xe2_iqa.hpp) for IQ3_S, IQ3_XXS_A for IQ3_XXS, IQ2_XS for IQ2_XS, ...
//   pack_weights<T>(gguf, tiles, N, K, codebook);                           // on the CPU, packed_bytes<T>(N, K) bytes.  Not needed for GGUF rows
//   const IqPlan p = plan_iq<T>(M, N, K, cores);                            // cores = max_compute_units / 8.  Once per shape: a plan takes longer than a launch
//   quantize2<IQ3_S>(q, {x, act, M, K});                                    // FP32 [M][K] -> act, once for all matrices that read the same activations (xe2_gemm2_api.hpp)
//   iq_gemm<T>(q, p, {w, act, y, M, N, K, table});                          // y[M][N] = W . x
// Behind it are three kernels:
//   iqa    tiles that hold table addresses, IQ3 only: every M
//   iqx    unpacks once per work-group: IQ2 tiles and all GGUF rows, from kShareFrom<F> tokens on
//   gemm2  the second generation, for fewer tokens
#pragma once
#include "xe2_iqa.hpp"
#include "xe2_gemm2_api.hpp"

namespace strata::xe2 {
/// tokens per hardware thread: 8, 16, 24 (IQ2_XS, IQ2_S) or 32 (the others)
template <class F> sycl::event iqx(sycl::queue& q, int tokens, const IqxArgs& a, const Deps& deps = {});
/// tokens per hardware thread: 8, 16 or 32.  F: IQ3_XXS_A or IQ3_S_A
template <class F> sycl::event iqa(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps = {});

/// From this batch size on iqx is faster than gemm2, says the timing model.  bench.log shows both
template <class F> constexpr int kShareFrom = !IsRaw<F>::value && Cut<F>::PLANES == 1 ? 128 : 64;
struct IqPlan { enum Kernel { Gemm2, Shared, Places } kernel; int tokens, share, rows, split; };
struct IqArgs { const uint8_t* w; const uint8_t* act; float* y; int M, N, K; const uint8_t* table; };        // buffers as in xe2_gemm2.hpp
template <class F> IqPlan plan_iq(int M, int N, int K, int cores) {
    if constexpr (IsPlaced<F>::value) { const Plan2 p = plan_iqa<F>(M, N, K, cores); return {IqPlan::Places, p.tokens, 1, p.rows, p.split}; }
    else {
        if (M >= kShareFrom<F>) { const PlanX p = plan_iqx<F>(M, N, K, cores); return {IqPlan::Shared, p.tokens, p.share, p.rows, p.split}; }
        const Plan2 p = plan_gemm2<F>(M, N, K, cores); return {IqPlan::Gemm2, p.tokens, 1, p.rows, p.split};
    }
}
template <class F> sycl::event iq_gemm(sycl::queue& q, const IqPlan& p, const IqArgs& a, const Deps& deps = {}) {
    if constexpr (IsPlaced<F>::value) return iqa<F>(q, p.tokens, Gemm2Args{a.w, a.act, a.y, a.M, a.N, a.K, p.split, p.rows, a.table}, deps);
    else if (p.kernel == IqPlan::Shared) return iqx<F>(q, p.tokens, IqxArgs{a.w, a.act, a.y, a.M, a.N, a.K, p.share, p.rows, p.split, a.table}, deps);
    else return gemm2<F>(q, p.tokens, Gemm2Args{a.w, a.act, a.y, a.M, a.N, a.K, p.split, p.rows, a.table}, deps);
}
}  // namespace strata::xe2