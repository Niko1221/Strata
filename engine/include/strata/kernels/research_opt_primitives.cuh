#pragma once
// Unified cross-engine high-speed optimization & personal research primitives for all Strata families
// (muse-glimmer, qwen35/qwen35moe/qwen4exp, inkling2, nemochonk/ncx, hy4flash/hy4, q4lite,
//  deepseek41, ling32, ergo).
//
// Integrates:
//   1. Normed Triality Spin(8) 8D-block orthogonal rotation (7 Clifford generators, det=+1, norm-preserving)
//   2. Light-Cone causal horizon decay + Sinkhorn-Knopp Doubly Stochastic (Birkhoff polytope) projection
//   3. NKAT-URT-CIK calibrated expected-acceptance budget certificate for GPU-internal token decision
//   4. MoE probability-mass scaling correction
//   5. FlashAttention-4 (fa4_primitives.cuh) + SM120/SM86 PDL (pdl.hpp) primitives

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include "strata/kernels/fa4_primitives.cuh"
#include "strata/kernels/pdl.hpp"
#define STRATA_ROPT_HD __host__ __device__ __forceinline__
#else
#define STRATA_ROPT_HD inline
#endif

namespace strata::kernels::research_opt {

// 1. Normed Triality Spin(8) 8D-block orthogonal rotation (strictly norm-preserving, det = +1).
// Applies 7 ordered Givens plane rotations (0, k+1) derived from bounded 7-dim context control.
STRATA_ROPT_HD void triality_rot8_inplace(float v[8], const float ctx7[7]) {
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        const float th = 0.25f * tanhf(ctx7[k] * 0.5f);
        const float c = cosf(th);
        const float s = sinf(th);
        const float a = v[0];
        const float d = v[k + 1];
        v[0] = c * a - s * d;
        v[k + 1] = s * a + c * d;
    }
}

// 2. Light-Cone causal decay + 6-iteration Sinkhorn-Knopp projection onto the Birkhoff
// doubly stochastic polytope (all rows sum to 1, all cols sum to 1, non-negative, spectral norm <= 1).
template <int B>
STRATA_ROPT_HD void lightcone_sinkhorn_project(const float* raw_bxb, float out_ds[B][B], int step_idx) {
    const float cone_radius = float(2 + 2 * step_idx);
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < B; ++j) {
            const float dist = fabsf(float(i - j));
            const float future_pen = (j > i) ? (0.35f * float(j - i)) : 0.0f;
            const float cone_pen = (dist > cone_radius) ? (2.0f * (dist - cone_radius)) : 0.0f;
            const float v = raw_bxb[i * B + j] - future_pen - cone_pen;
            const float cl = (v < -12.0f) ? -12.0f : ((v > 12.0f) ? 12.0f : v);
            out_ds[i][j] = expf(cl);
        }
    }
#pragma unroll
    for (int it = 0; it < 6; ++it) {
        for (int i = 0; i < B; ++i) {
            float rs = 1e-8f;
            for (int j = 0; j < B; ++j) rs += out_ds[i][j];
            const float inv = 1.0f / rs;
            for (int j = 0; j < B; ++j) out_ds[i][j] *= inv;
        }
        for (int j = 0; j < B; ++j) {
            float cs = 1e-8f;
            for (int i = 0; i < B; ++i) cs += out_ds[i][j];
            const float inv = 1.0f / cs;
            for (int i = 0; i < B; ++i) out_ds[i][j] *= inv;
        }
    }
}

// 3. NKAT-URT-CIK calibrated expected accepted length under sequential verification budget,
// coupled with optional Light-Cone temporal bound tau and QSA semantic boost.
template <int B>
STRATA_ROPT_HD float cik_expected_acceptance(const float p1[B], float qsa_boost, float cone_tau) {
    float prod_p = 1.0f;
    float expected_acc = 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        prod_p *= p1[b];
        expected_acc += prod_p;
    }
    const float cone_bonus = (cone_tau >= 0.0f && cone_tau < 1e6f) ? (0.15f * expf(-cone_tau)) : 0.0f;
    return expected_acc + qsa_boost + cone_bonus;
}

// 4. MoE probability-mass scaling correction when routing top-k out of E experts.
STRATA_ROPT_HD float moe_mass_scale(int top_k, int n_expert) {
    return (top_k > 0 && n_expert > top_k) ? (float(n_expert) / float(top_k)) : 1.0f;
}

}  // namespace strata::kernels::research_opt

#undef STRATA_ROPT_HD
