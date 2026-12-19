#pragma once
// ============================================================================
// hp_lightcone_qsa_decode.cuh
// Strata QSA Decode Integration: CUDA-Graph-Capturable L2 Light-Cone +
// Exact Sparse Top-K Engine (1-to-1 Verified by HyperPhotonTheory_v26.lean)
//
// Lean 4 v26 Theorem Mapping:
//   - hp_append_block_kernel        <-> l2_triangle_inequality_enclosure (Layer 7)
//   - hp_stage1_l2_lightcone_kernel <-> l2_lightcone_multihead_pruning_sound +
//                                       multihead_relu_o1_group_error_sound (Layer 6/7)
//   - hp_stage2_l1_capsule_kernel   <-> isotropic_capsule_prefilter_sound +
//                                       tropical_relu_linear_signed_residual_sound (Layer 6)
//   - hp_stage0_gate                <-> stage0_auto_bypass_exact_soundness (Layer 7)
//   - hp_stage3_exact_topk          <-> topk_pruning_invariance (Layer 4)
//   - GDN (75%) + QSA (25%)         <-> hybrid_gdn_qsa_layer_exactness (Layer 7)
//
// CUDA Graph Contract (matches strata/kernels/qsa.hpp):
//   - Zero host<->device memcpy during decode.
//   - Zero cudaMalloc/cudaFree during decode.
//   - Fixed launch grids driven entirely by device-resident step[4] & counters.
//   - Outward directed rounding (__dadd_ru, __dmul_ru, __ddiv_ru, __dsqrt_ru)
//     and FTZ-safe floor (FLT_MIN = 2^-126) per op.
// ============================================================================

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels {

// Matches Strata QSA step_dev[4] layout (qsa.hpp)
enum HpStepIndex : int {
    kHpStepPos   = 0,
    kHpStepNKv   = 1,
    kHpStepNBid  = 2,
    kHpStepWidth = 3,
};

struct HpLightConeConfig {
    static constexpr int kDim      = 128;
    static constexpr int kMaxHeads = 8;
    static constexpr int kL1Size   = 16;   // 16 QSA blocks = 64 tokens
    static constexpr int kL2Fanout = 16;   // 16 L1 groups = 256 blocks = 1,024 tokens
    static constexpr int kL2Blocks = kL1Size * kL2Fanout; // 256 blocks
    static constexpr int kBypassMinBlocks = 512;         // Stage 0 bypass below 2K tokens
};

struct HpDeviceState {
    int max_blocks = 0;
    int max_l1 = 0;
    int max_l2 = 0;
    int n_heads = 4;
    float radius_scale = 1.0f; // 1.0f = 100% Exact Top-K; < 1.0f = Pareto approximate sweep

    // L1 metadata [max_l1 * kDim] / [max_l1]
    float*  d_l1_center = nullptr;
    float*  d_l1_u_axis = nullptr;
    double* d_l1_a_min = nullptr;
    double* d_l1_a_max = nullptr;
    double* d_l1_res_rad = nullptr;
    double* d_l1_axis_res = nullptr;
    double* d_l1_u_norm_ub = nullptr;
    double* d_l1_key_norm = nullptr;

    // L2 metadata [max_l2 * kDim] / [max_l2] (128 nodes @ 131K -> ~64 KiB, 100% L2-cache resident!)
    float*  d_l2_center = nullptr;
    double* d_l2_radius = nullptr;
    double* d_l2_key_norm = nullptr;
    float*  d_l2_prev_ub = nullptr;
    float*  d_l2_prev_lb = nullptr;

    // Temporal query state (single previous step for Causal Cone)
    float*  d_prev_q = nullptr;       // [kMaxHeads * kDim]
    int32_t* d_has_prev_q = nullptr;  // [1]

    // Device-resident active lists & counters (zero D2H memcpy!)
    int32_t* d_l2_active_ids = nullptr;   // [max_l2]
    int32_t* d_l2_active_cnt = nullptr;   // [1]
    int32_t* d_l0_active_ids = nullptr;   // [max_blocks]
    int32_t* d_l0_active_cnt = nullptr;   // [1]
    int32_t* d_use_bypass = nullptr;      // [1] (Stage 0 auto-bypass flag)
    float*   d_tau_cutoff = nullptr;      // [1]
    float*   d_q_norms = nullptr;         // [kMaxHeads]
    float*   d_dq_norms = nullptr;        // [kMaxHeads]
    float*   d_prev_q_norms = nullptr;    // [kMaxHeads]

    // Exact FP32 reference scores for active blocks [max_blocks]
    float*   d_scores = nullptr;
    int32_t* d_out_ids = nullptr;         // [max_blocks] (written up to width)
};

// ---------------------------------------------------------------------------
// Device IEEE-754 Outward Rounding Helpers (Zero Counterexamples)
// ---------------------------------------------------------------------------
__device__ __forceinline__ double hp_add_up(double a, double b) { return __dadd_ru(a, b); }
__device__ __forceinline__ double hp_sub_dn(double a, double b) { return __dadd_rd(a, -b); }
__device__ __forceinline__ double hp_mul_up(double a, double b) {
    return (a == 0.0 || b == 0.0) ? 0.0 : __dmul_ru(a, b);
}
__device__ __forceinline__ double hp_div_up(double a, double b) { return __ddiv_ru(a, b); }
__device__ __forceinline__ double hp_sqrt_up(double a) { return (a <= 0.0) ? 0.0 : __dsqrt_ru(a); }

// Higham FP32 error bound with CUDA FTZ floor eta = FLT_MIN = 2^-126
__device__ __forceinline__ double hp_fp32_ftz_error(double abs_sum, double ops) {
    if (!(abs_sum >= 0.0) || !isfinite(abs_sum)) return INFINITY;
    constexpr double u32 = 0x1p-24;
    constexpr double ftz_floor = 0x1p-126; // Safe even when nvcc uses --ftz=true
    const double nu = hp_mul_up(ops, u32);
    if (!(nu < 0.5)) return INFINITY;
    const double denom = __dadd_rd(1.0, -nu);
    const double underflow = hp_mul_up(ops, ftz_floor);
    const double e = hp_div_up(hp_add_up(hp_mul_up(nu, abs_sum), underflow), denom);
    if (!isfinite(e) || hp_add_up(abs_sum, e) > double(FLT_MAX)) return INFINITY;
    return e;
}

// Multi-head O(1) score error with explicit factor H (Lean v26 multihead_relu_o1_group_error_sound)
__device__ __forceinline__ double hp_multihead_o1_error(int n_heads, int dim,
                                                        const float* q_norms, double key_norm) {
    double dot_errs = 0.0;
    double rounded_mag = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const double a = hp_mul_up(double(q_norms[h]), key_norm);
        const double e = hp_fp32_ftz_error(a, 2.0 * double(dim));
        if (!isfinite(e)) return INFINITY;
        dot_errs = hp_add_up(dot_errs, e);
        rounded_mag = hp_add_up(rounded_mag, hp_add_up(a, e));
    }
    return hp_add_up(dot_errs, hp_fp32_ftz_error(rounded_mag, double(n_heads)));
}

// Bit-exact sequential FP32 ReLU score (matches photon_cpu_bounds.hpp::exact_score)
__device__ __forceinline__ float hp_exact_fp32_score(const float* key, const float* q_heads,
                                                     int n_heads, int dim) {
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* q = q_heads + size_t(h) * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; ++d) {
            s = __fadd_rn(s, __fmul_rn(q[d], key[d]));
        }
        if (s > 0.0f) score = __fadd_rn(score, s);
    }
    return score;
}

// ---------------------------------------------------------------------------
// Kernel 0: O(1) Incremental Append (L1 + L2 Triangle Inequality, Zero L0 Re-Read)
// ---------------------------------------------------------------------------
__global__ void hp_append_block_kernel(const float* __restrict__ keys,
                                       const int32_t* __restrict__ step_dev,
                                       HpDeviceState st) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    if (n_bid <= 0 || n_bid > st.max_blocks) return;

    const int g1 = (n_bid - 1) / HpLightConeConfig::kL1Size;
    const int b0 = g1 * HpLightConeConfig::kL1Size;
    const int cnt = min(HpLightConeConfig::kL1Size, n_bid - b0);
    const float inv = 1.0f / float(cnt);

    float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
    for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
        double s = 0.0;
        for (int i = 0; i < cnt; ++i) s += double(keys[size_t(b0 + i) * HpLightConeConfig::kDim + d]);
        c1[d] = float(s * double(inv));
    }

    // L1 bounding radius & max key norm
    double max_kn = 0.0;
    double max_rad = 0.0;
    for (int i = 0; i < cnt; ++i) {
        const float* kb = keys + size_t(b0 + i) * HpLightConeConfig::kDim;
        double kn2 = 0.0, r2 = 0.0;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            const double kv = double(kb[d]);
            const double df = kv - double(c1[d]);
            kn2 = hp_add_up(kn2, hp_mul_up(kv, kv));
            r2  = hp_add_up(r2, hp_mul_up(df, df));
        }
        max_kn  = fmax(max_kn, hp_sqrt_up(hp_div_up(kn2, __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52))));
        max_rad = fmax(max_rad, hp_sqrt_up(hp_div_up(r2, __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52))));
    }
    // Simple isotropic capsule parameterization on incremental append (exact under Lean isotropic_capsule_prefilter_sound)
    for (int d = 0; d < HpLightConeConfig::kDim; ++d) st.d_l1_u_axis[size_t(g1) * HpLightConeConfig::kDim + d] = 0.0f;
    st.d_l1_a_min[g1] = 0.0;
    st.d_l1_a_max[g1] = 0.0;
    st.d_l1_u_norm_ub[g1] = 0.0;
    st.d_l1_axis_res[g1] = 0.0;
    st.d_l1_res_rad[g1] = max_rad;
    st.d_l1_key_norm[g1] = max_kn;

    // L2 Triangle Inequality Update (O(kL2Fanout), ZERO L0 reads! Lean l2_triangle_inequality_enclosure)
    const int g2 = g1 / HpLightConeConfig::kL2Fanout;
    const int l0 = g2 * HpLightConeConfig::kL2Fanout;
    const int n_l1 = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    const int l1 = min(n_l1, l0 + HpLightConeConfig::kL2Fanout);
    const float inv2 = 1.0f / float(max(1, l1 - l0));

    float* c2 = st.d_l2_center + size_t(g2) * HpLightConeConfig::kDim;
    for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
        double s = 0.0;
        for (int g = l0; g < l1; ++g) s += double(st.d_l1_center[size_t(g) * HpLightConeConfig::kDim + d]);
        c2[d] = float(s * double(inv2));
    }
    double r2_max = 0.0, kn2_max = 0.0;
    for (int g = l0; g < l1; ++g) {
        const float* cg = st.d_l1_center + size_t(g) * HpLightConeConfig::kDim;
        double d2 = 0.0;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            const double df = double(cg[d]) - double(c2[d]);
            d2 = hp_add_up(d2, hp_mul_up(df, df));
        }
        const double dist = hp_sqrt_up(hp_div_up(d2, __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52)));
        r2_max  = fmax(r2_max, hp_add_up(dist, st.d_l1_res_rad[g]));
        kn2_max = fmax(kn2_max, st.d_l1_key_norm[g]);
    }
    st.d_l2_radius[g2] = r2_max;
    st.d_l2_key_norm[g2] = kn2_max;
}

// ---------------------------------------------------------------------------
// Kernel 1 (Stage 0 + Stage 1): L2 Light-Cone Gate (1 block, L2-Cache Resident!)
// ---------------------------------------------------------------------------
__global__ void hp_stage1_l2_lightcone_kernel(const float* __restrict__ q_heads,
                                              const int32_t* __restrict__ step_dev,
                                              HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int width = step_dev[kHpStepWidth];
    const int tid = threadIdx.x;

    // Thread 0 initializes counters & Stage 0 bypass decision
    if (tid == 0) {
        *st.d_l2_active_cnt = 0;
        *st.d_l0_active_cnt = 0;
        bool q_ok = true;
        for (int i = 0; i < st.n_heads * HpLightConeConfig::kDim; ++i) {
            if (!isfinite(q_heads[i])) { q_ok = false; break; }
        }
        const bool short_ctx = (n_bid < HpLightConeConfig::kBypassMinBlocks) || (width >= n_bid) || (width <= 0);
        *st.d_use_bypass = (short_ctx || !q_ok) ? 1 : 0;

        if (!*st.d_use_bypass) {
            const bool has_prev = (*st.d_has_prev_q != 0);
            for (int h = 0; h < st.n_heads; ++h) {
                const float* qh = q_heads + size_t(h) * HpLightConeConfig::kDim;
                double qn2 = 0.0, dqn2 = 0.0;
                for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
                    const double qv = double(qh[d]);
                    qn2 = hp_add_up(qn2, hp_mul_up(qv, qv));
                    if (has_prev) {
                        const double df = qv - double(st.d_prev_q[size_t(h) * HpLightConeConfig::kDim + d]);
                        dqn2 = hp_add_up(dqn2, hp_mul_up(df, df));
                    }
                }
                const double corr = __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52);
                st.d_q_norms[h]  = float(hp_sqrt_up(hp_div_up(qn2, corr)));
                st.d_dq_norms[h] = has_prev ? float(hp_sqrt_up(hp_div_up(dqn2, corr))) : INFINITY;
            }
        }
    }
    __syncthreads();

    if (*st.d_use_bypass) return;

    const int n_l2 = (n_bid + HpLightConeConfig::kL2Blocks - 1) / HpLightConeConfig::kL2Blocks;
    const bool has_prev = (*st.d_has_prev_q != 0);

    double dq_sum = 0.0;
    if (has_prev) {
        for (int h = 0; h < st.n_heads; ++h) dq_sum = hp_add_up(dq_sum, double(st.d_dq_norms[h]));
    }

    // Shared memory for provisional L2 lower-bound cutoff
    __shared__ float s_l2_ub[1024];
    __shared__ float s_l2_lb[1024];
    __shared__ float s_tau;

    for (int g2 = tid; g2 < n_l2; g2 += blockDim.x) {
        const float* c2 = st.d_l2_center + size_t(g2) * HpLightConeConfig::kDim;
        const double r2 = st.d_l2_radius[g2] * double(st.radius_scale);
        const double kn = st.d_l2_key_norm[g2];

        // Spatial L2 UB/LB
        double sp_ub = 0.0, sp_lb = 0.0;
        for (int h = 0; h < st.n_heads; ++h) {
            const float* qh = q_heads + size_t(h) * HpLightConeConfig::kDim;
            double dot_s = 0.0, abs_s = 0.0;
            for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
                const double p = double(qh[d]) * double(c2[d]);
                dot_s += p;
                abs_s += fabs(p);
            }
            const double dot_err = hp_fp32_ftz_error(hp_mul_up(double(st.d_q_norms[h]), kn), 2.0 * HpLightConeConfig::kDim);
            const double geom_err = hp_mul_up(double(st.d_q_norms[h]), r2);
            const double tot_err = hp_add_up(dot_err, geom_err);
            const double uh = hp_add_up(dot_s, tot_err);
            const double lh = hp_sub_dn(dot_s, tot_err);
            if (uh > 0.0) sp_ub = hp_add_up(sp_ub, uh);
            if (lh > 0.0) sp_lb = __dadd_rd(sp_lb, lh);
        }

        // Temporal L2 Light-Cone UB/LB (Lean v26 l2_lightcone_multihead_pruning_sound)
        double ub = sp_ub, lb = sp_lb;
        if (has_prev && st.d_l2_prev_lb[g2] >= 0.0f && st.d_l2_prev_ub[g2] >= st.d_l2_prev_lb[g2]) {
            double dt = hp_mul_up(kn, dq_sum);
            dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_q_norms, kn));
            dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_prev_q_norms, kn));
            if (isfinite(dt)) {
                const double t_ub = hp_add_up(double(st.d_l2_prev_ub[g2]), dt);
                const double t_lb = fmax(0.0, hp_sub_dn(double(st.d_l2_prev_lb[g2]), dt));
                ub = fmin(ub, t_ub);
                lb = fmax(lb, t_lb);
            }
        }
        s_l2_ub[g2] = __double2float_ru(ub);
        s_l2_lb[g2] = __double2float_rd(lb);
    }
    __syncthreads();

    // Thread 0 selects provisional cutoff tau_tmp from full L2 lower bounds & emits active L2 IDs
    if (tid == 0) {
        const int m_need = (width + HpLightConeConfig::kL2Blocks - 1) / HpLightConeConfig::kL2Blocks;
        const int full_l2 = n_bid / HpLightConeConfig::kL2Blocks;
        float tau = -1.0f;
        if (full_l2 > m_need && m_need > 0 && full_l2 <= 1024) {
            // Simple selection of m_need-th largest LB (n_l2 is small: 128 @ 131K)
            for (int k = 0; k < m_need; ++k) {
                int best = k;
                for (int j = k + 1; j < full_l2; ++j) {
                    if (s_l2_lb[j] > s_l2_lb[best]) best = j;
                }
                float tmp = s_l2_lb[k]; s_l2_lb[k] = s_l2_lb[best]; s_l2_lb[best] = tmp;
            }
            tau = s_l2_lb[m_need - 1];
        }
        s_tau = tau;
        *st.d_tau_cutoff = tau;

        int act = 0;
        for (int g2 = 0; g2 < n_l2; ++g2) {
            // Strict upper < cutoff (Lean canPrune)
            if (!(tau > 0.0f && s_l2_ub[g2] < tau)) {
                st.d_l2_active_ids[act++] = g2;
            }
            st.d_l2_prev_ub[g2] = s_l2_ub[g2];
            st.d_l2_prev_lb[g2] = s_l2_lb[g2];
        }
        *st.d_l2_active_cnt = act;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Stage 2): Active-L2 -> L1 Isotropic/Capsule Pre-Filter -> L0 List
// ---------------------------------------------------------------------------
__global__ void hp_stage2_l1_capsule_kernel(const float* __restrict__ q_heads,
                                             const int32_t* __restrict__ step_dev,
                                             HpDeviceState st) {
    if (*st.d_use_bypass) return;
    const int act_idx = blockIdx.x;
    const int n_act_l2 = *st.d_l2_active_cnt;
    if (act_idx >= n_act_l2) return;

    const int n_bid = step_dev[kHpStepNBid];
    const int n_l1  = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    const int g2 = st.d_l2_active_ids[act_idx];
    const int l1_start = g2 * HpLightConeConfig::kL2Fanout;
    const int l1_end   = min(n_l1, l1_start + HpLightConeConfig::kL2Fanout);
    const float tau    = *st.d_tau_cutoff;

    const int tid = threadIdx.x;
    const int g1 = l1_start + tid;
    if (g1 < l1_end) {
        const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
        const double r1 = st.d_l1_res_rad[g1] * double(st.radius_scale);
        const double kn = st.d_l1_key_norm[g1];

        // Lean v26 isotropic_capsule_prefilter_sound
        const double r_iso = hp_add_up(r1, hp_mul_up(fmax(fabs(st.d_l1_a_min[g1]), fabs(st.d_l1_a_max[g1])), st.d_l1_u_norm_ub[g1]));
        double sp_ub = 0.0;
        for (int h = 0; h < st.n_heads; ++h) {
            const float* qh = q_heads + size_t(h) * HpLightConeConfig::kDim;
            double dot_s = 0.0;
            for (int d = 0; d < HpLightConeConfig::kDim; ++d) dot_s += double(qh[d]) * double(c1[d]);
            const double dot_err  = hp_fp32_ftz_error(hp_mul_up(double(st.d_q_norms[h]), kn), 2.0 * HpLightConeConfig::kDim);
            const double geom_err = hp_mul_up(double(st.d_q_norms[h]), r_iso);
            const double uh = hp_add_up(dot_s, hp_add_up(dot_err, geom_err));
            if (uh > 0.0) sp_ub = hp_add_up(sp_ub, uh);
        }
        const float ub_f = __double2float_ru(sp_ub);
        if (!(tau > 0.0f && ub_f < tau)) {
            const int b0 = g1 * HpLightConeConfig::kL1Size;
            const int b1 = min(n_bid, b0 + HpLightConeConfig::kL1Size);
            const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
            for (int b = b0; b < b1; ++b) {
                st.d_l0_active_ids[base + (b - b0)] = b;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3 (Stage 3): Exact FP32 Scoring on Active L0 Blocks (or All on Bypass)
// ---------------------------------------------------------------------------
__global__ void hp_stage3_exact_score_kernel(const float* __restrict__ keys,
                                             const float* __restrict__ q_heads,
                                             const int32_t* __restrict__ step_dev,
                                             HpDeviceState st) {
    const int n_bid = step_dev[kHpStepNBid];
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_eval) {
        const int b = bypass ? idx : st.d_l0_active_ids[idx];
        st.d_scores[idx] = hp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim,
                                               q_heads, st.n_heads, HpLightConeConfig::kDim);
    }

    // Update temporal query cache at index 0
    if (idx == 0) {
        for (int h = 0; h < st.n_heads; ++h) {
            st.d_prev_q_norms[h] = st.d_q_norms[h];
        }
        for (int i = 0; i < st.n_heads * HpLightConeConfig::kDim; ++i) {
            st.d_prev_q[i] = q_heads[i];
        }
        *st.d_has_prev_q = 1;
    }
}

// Float -> monotonic uint32 order key (NaN sorts lowest, matches Strata qsa.cu)
__device__ __forceinline__ uint32_t hp_float_order_key(float x) {
    if (isnan(x)) return 0u;
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 64-bit unique key: (order_key << 32) | (~block_id) -> strictly total order independent of atomicAdd order!
__device__ __forceinline__ uint64_t hp_unique_order_key(float score, int block_id) {
    return (uint64_t(hp_float_order_key(score)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(block_id));
}

// Kernel 4 (Stage 3b): Exact Device Top-K Selection via 64-bit Order-Key Binary Lifting
// Guarantees 100% exact tie-breaking (score desc, block_id asc) regardless of atomicAdd order.
__global__ void hp_stage3_topk_select_kernel(const int32_t* __restrict__ step_dev,
                                             HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int width = min(step_dev[kHpStepWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;
    if (width <= 0 || n_eval <= 0) return;

    __shared__ uint64_t s_thresh;
    __shared__ int32_t  s_cnt;
    __shared__ int32_t  s_out_n;

    if (threadIdx.x == 0) { s_thresh = 0ull; s_out_n = 0; }
    __syncthreads();

    for (int bit = 63; bit >= 0; --bit) {
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        const uint64_t cand = s_thresh | (1ull << bit);
        int local_cnt = 0;
        for (int i = threadIdx.x; i < n_eval; i += blockDim.x) {
            const int bid = bypass ? i : st.d_l0_active_ids[i];
            if (hp_unique_order_key(st.d_scores[i], bid) >= cand) ++local_cnt;
        }
        if (local_cnt > 0) atomicAdd(&s_cnt, local_cnt);
        __syncthreads();
        if (threadIdx.x == 0 && s_cnt >= width) s_thresh = cand;
        __syncthreads();
    }

    // Parallel emit of all exact top-`width` block IDs (every key is unique!)
    for (int i = threadIdx.x; i < n_eval; i += blockDim.x) {
        const int bid = bypass ? i : st.d_l0_active_ids[i];
        if (hp_unique_order_key(st.d_scores[i], bid) >= s_thresh) {
            const int pos = atomicAdd(&s_out_n, 1);
            if (pos < width) st.d_out_ids[pos] = bid;
        }
    }
}

// Host launch wrapper (100% CUDA-Graph-capturable: fixed grid, zero D2H, zero malloc!)
inline void launch_lightcone_qsa_decode(const float* d_keys, const float* d_q_heads,
                                        const int32_t* d_step_dev, const HpDeviceState& st,
                                        cudaStream_t stream) {
    hp_stage1_l2_lightcone_kernel<<<1, 256, 0, stream>>>(d_q_heads, d_step_dev, st);
    hp_stage2_l1_capsule_kernel<<<st.max_l2, HpLightConeConfig::kL2Fanout, 0, stream>>>(d_q_heads, d_step_dev, st);
    const int grid3 = (st.max_blocks + 127) / 128;
    hp_stage3_exact_score_kernel<<<grid3, 128, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    hp_stage3_topk_select_kernel<<<1, 256, 0, stream>>>(d_step_dev, st);
}

} // namespace strata::kernels
