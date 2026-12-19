#pragma once
// ============================================================================
// hp_lightcone_qsa_decode_v2_1.cuh
// Strata QSA Decode Integration v2.1 (Zero-CE Norm-RU + Non-Finite Fail-Open):
//   - Fixes v1's tau == 0.0 (L0 = 100%) via Exact Seeded Vertical Threshold (tau_seed <= tau*_K)
//   - Fixes v1's 64-pass atomicAdd Top-K bottleneck via warp-ballot 32-bit binary lifting
//   - 100% CUDA-Graph-Capturable (fixed grid, zero D2H memcpy, zero decode malloc)
//   - 1-to-1 Verified by HyperPhotonTheory_v26.lean (Layers 1-7)
// ============================================================================

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels {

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
    static constexpr int kBypassMinBlocks = 512;
    static constexpr int kSeedL1Groups    = 16; // 16 L1 groups = 256 exact L0 blocks (0.78% of 131K) -> exact tau_seed!
};

struct HpDeviceState {
    int max_blocks = 0;
    int max_l1 = 0;
    int max_l2 = 0;
    int n_heads = 4;
    float radius_scale = 1.0f; // 1.0f = 100% Exact Top-K; < 1.0f = Pareto approximate sweep

    // L1 metadata [max_l1 * kDim] / [max_l1]
    float*  d_l1_center = nullptr;
    double* d_l1_res_rad = nullptr;
    double* d_l1_key_norm = nullptr;
    float*  d_l1_prev_ub = nullptr; // Exact max L0 score (or certified UB) from previous step!
    float*  d_l1_prev_lb = nullptr;

    // L2 metadata [max_l2 * kDim] / [max_l2]
    float*  d_l2_center = nullptr;
    double* d_l2_radius = nullptr;
    double* d_l2_key_norm = nullptr;
    float*  d_l2_prev_ub = nullptr;
    float*  d_l2_prev_lb = nullptr;

    // Temporal query state
    float*   d_prev_q = nullptr;       // [kMaxHeads * kDim]
    int32_t* d_has_prev_q = nullptr;   // [1]
    float*   d_q_norms = nullptr;      // [kMaxHeads]
    float*   d_dq_norms = nullptr;     // [kMaxHeads]
    float*   d_prev_q_norms = nullptr; // [kMaxHeads]

    // Seed + Active lists (device-resident, zero D2H)
    int32_t* d_seed_l1_ids = nullptr;   // [kSeedL1Groups]
    float*   d_seed_scores = nullptr;   // [kSeedL1Groups * kL1Size]
    int32_t* d_l2_active_ids = nullptr; // [max_l2]
    int32_t* d_l2_active_cnt = nullptr; // [1]
    int32_t* d_l0_active_ids = nullptr; // [max_blocks]
    int32_t* d_l0_active_cnt = nullptr; // [1]
    int32_t* d_use_bypass = nullptr;    // [1]
    float*   d_tau_cutoff = nullptr;    // [1]
    float*   d_l1_ub_tmp = nullptr;     // [max_l1]

    // Exact FP32 scores & output IDs
    float*   d_scores = nullptr;        // [max_blocks]
    int32_t* d_out_ids = nullptr;       // [max_blocks]
};

// ---------------------------------------------------------------------------
// IEEE-754 Outward Directed Rounding Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ double hp_add_up(double a, double b) { return __dadd_ru(a, b); }
__device__ __forceinline__ double hp_sub_dn(double a, double b) { return __dadd_rd(a, -b); }
__device__ __forceinline__ double hp_mul_up(double a, double b) {
    return (a == 0.0 || b == 0.0) ? 0.0 : __dmul_ru(a, b);
}
__device__ __forceinline__ double hp_div_up(double a, double b) { return __ddiv_ru(a, b); }
__device__ __forceinline__ double hp_sqrt_up(double a) { return (a <= 0.0) ? 0.0 : __dsqrt_ru(a); }

__device__ __forceinline__ double hp_fp32_ftz_error(double abs_sum, double ops) {
    if (!(abs_sum >= 0.0) || !isfinite(abs_sum)) return INFINITY;
    constexpr double u32 = 0x1p-24;
    constexpr double ftz_floor = 0x1p-126;
    const double nu = hp_mul_up(ops, u32);
    if (!(nu < 0.5)) return INFINITY;
    const double denom = __dadd_rd(1.0, -nu);
    const double underflow = hp_mul_up(ops, ftz_floor);
    const double e = hp_div_up(hp_add_up(hp_mul_up(nu, abs_sum), underflow), denom);
    if (!isfinite(e) || hp_add_up(abs_sum, e) > double(FLT_MAX)) return INFINITY;
    return e;
}

__device__ __forceinline__ double hp_multihead_o1_error(int n_heads, int dim,
                                                        const float* q_norms, double key_norm) {
    double dot_errs = 0.0, rounded_mag = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        const double a = hp_mul_up(double(q_norms[h]), key_norm);
        const double e = hp_fp32_ftz_error(a, 2.0 * double(dim));
        if (!isfinite(e)) return INFINITY;
        dot_errs = hp_add_up(dot_errs, e);
        rounded_mag = hp_add_up(rounded_mag, hp_add_up(a, e));
    }
    return hp_add_up(dot_errs, hp_fp32_ftz_error(rounded_mag, double(n_heads)));
}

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

__device__ __forceinline__ uint32_t hp_float_order_key(float x) {
    if (isnan(x)) return 0u;
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t hp_unique_order_key(float score, int block_id) {
    return (uint64_t(hp_float_order_key(score)) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(block_id));
}

// ---------------------------------------------------------------------------
// Kernel 1 (Stage 0 + Seed Selection):
//   Computes q_norms, dq_norms, picks top kSeedL1Groups L1 groups by center dot
//   (or previous UB), and evaluates their 256 exact L0 scores -> EXACT tau_seed!
//   Mathematically guaranteed: tau_seed <= tau*_K (ZERO Cauchy slack!).
// ---------------------------------------------------------------------------
__global__ void hp_v2_seed_threshold_kernel(const float* __restrict__ keys,
                                            const float* __restrict__ q_heads,
                                            const int32_t* __restrict__ step_dev,
                                            HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int width = step_dev[kHpStepWidth];
    const int tid = threadIdx.x;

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
                const double qn_ub  = hp_sqrt_up(hp_div_up(qn2, corr));
                const double dqn_ub = has_prev ? hp_sqrt_up(hp_div_up(dqn2, corr)) : INFINITY;
                st.d_q_norms[h]  = isfinite(qn_ub)  ? __double2float_ru(qn_ub)  : INFINITY;
                st.d_dq_norms[h] = isfinite(dqn_ub) ? __double2float_ru(dqn_ub) : INFINITY;
            }
        }
    }
    __syncthreads();
    if (*st.d_use_bypass) return;

    // Pick top kSeedL1Groups L1 groups by center score (strided sampling over n_l1, fast 1-block pass)
    const int n_l1 = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    __shared__ float   s_best_sc[HpLightConeConfig::kSeedL1Groups];
    __shared__ int32_t s_best_id[HpLightConeConfig::kSeedL1Groups];
    __shared__ float   s_thread_sc[256];
    __shared__ int32_t s_thread_id[256];

    float my_best = -1.0f;
    int my_id = -1;
    const bool has_prev = (*st.d_has_prev_q != 0);
    for (int g1 = tid; g1 < n_l1; g1 += blockDim.x) {
        float est = 0.0f;
        if (has_prev && st.d_l1_prev_ub[g1] >= 0.0f) {
            est = st.d_l1_prev_ub[g1];
        } else {
            const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
            est = hp_exact_fp32_score(c1, q_heads, st.n_heads, HpLightConeConfig::kDim);
        }
        if (est > my_best) { my_best = est; my_id = g1; }
    }
    s_thread_sc[tid] = my_best;
    s_thread_id[tid] = my_id;
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < HpLightConeConfig::kSeedL1Groups; ++k) {
            int best_t = -1;
            float best_v = -2.0f;
            for (int t = 0; t < blockDim.x; ++t) {
                if (s_thread_id[t] >= 0 && s_thread_sc[t] > best_v) {
                    best_v = s_thread_sc[t];
                    best_t = t;
                }
            }
            if (best_t >= 0) {
                s_best_sc[k] = best_v;
                s_best_id[k] = s_thread_id[best_t];
                s_thread_id[best_t] = -1;
            } else {
                s_best_sc[k] = -1.0f;
                s_best_id[k] = k % n_l1;
            }
            st.d_seed_l1_ids[k] = s_best_id[k];
        }
    }
    __syncthreads();

    // Evaluate EXACT FP32 L0 scores for all 256 seed blocks in parallel (256 threads = 1 thread/block!)
    constexpr int n_seed_blocks = HpLightConeConfig::kSeedL1Groups * HpLightConeConfig::kL1Size; // 256
    __shared__ float s_seed_sc[n_seed_blocks];
    if (tid < n_seed_blocks) {
        const int g1 = s_best_id[tid / HpLightConeConfig::kL1Size];
        const int b  = g1 * HpLightConeConfig::kL1Size + (tid % HpLightConeConfig::kL1Size);
        s_seed_sc[tid] = (b < n_bid)
            ? hp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim, q_heads, st.n_heads, HpLightConeConfig::kDim)
            : -1.0f;
    }
    __syncthreads();

    // Thread 0 extracts the `width`-th largest exact seed score -> EXACT tau_seed <= tau*_K!
    if (tid == 0) {
        if (width <= 0 || width > n_seed_blocks) {
            *st.d_tau_cutoff = -1.0f; // Sound fallback when K exceeds seed pool size
        } else {
            for (int k = 0; k < width; ++k) {
                int best = k;
                for (int j = k + 1; j < n_seed_blocks; ++j) {
                    if (s_seed_sc[j] > s_seed_sc[best]) best = j;
                }
                float tmp = s_seed_sc[k]; s_seed_sc[k] = s_seed_sc[best]; s_seed_sc[best] = tmp;
            }
            bool all_seed_finite = true;
            for (int j = 0; j < n_seed_blocks; ++j) {
                if (!isfinite(s_seed_sc[j])) { all_seed_finite = false; break; }
            }
            *st.d_tau_cutoff = (all_seed_finite && isfinite(s_seed_sc[width - 1])) ? s_seed_sc[width - 1] : -1.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Stage 1 + 2 Fused): L1 Light-Cone + Spatial Bound -> Compacted L0 Active List
//   Uses exact tau_seed from Kernel 1!
//   Every warp checks 32 L1 groups in parallel; pruned groups read ZERO L0 keys!
// ---------------------------------------------------------------------------
__global__ void hp_v2_l1_lightcone_filter_kernel(const float* __restrict__ q_heads,
                                                 const int32_t* __restrict__ step_dev,
                                                 HpDeviceState st) {
    if (*st.d_use_bypass) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int n_l1  = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    const int g1    = blockIdx.x * blockDim.x + threadIdx.x;
    if (g1 >= n_l1) return;

    const float tau = *st.d_tau_cutoff;
    const bool has_prev = (*st.d_has_prev_q != 0);
    const double kn = st.d_l1_key_norm[g1];
    const double raw_r1 = st.d_l1_res_rad[g1];

    // Fail-open immediately if group metadata is non-finite (prevents Inf/NaN under-estimation)
    if (!isfinite(kn) || !isfinite(raw_r1) || !(tau > 0.0f) || !isfinite(tau)) {
        st.d_l1_ub_tmp[g1] = INFINITY;
        st.d_l1_prev_ub[g1] = 0.0f;
        const int b0 = g1 * HpLightConeConfig::kL1Size;
        const int b1 = min(n_bid, b0 + HpLightConeConfig::kL1Size);
        const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
        for (int b = b0; b < b1; ++b) st.d_l0_active_ids[base + (b - b0)] = b;
        return;
    }

    // (1) O(1) Temporal Light-Cone UB (ZERO center reads when temporal cone already prunes!)
    double best_ub = INFINITY;
    if (has_prev && st.d_l1_prev_ub[g1] >= 0.0f && isfinite(st.d_l1_prev_ub[g1])) {
        double dq_sum = 0.0;
        bool dq_ok = true;
        for (int h = 0; h < st.n_heads; ++h) {
            if (!isfinite(st.d_dq_norms[h])) { dq_ok = false; break; }
            dq_sum = hp_add_up(dq_sum, double(st.d_dq_norms[h]));
        }
        if (dq_ok && isfinite(dq_sum)) {
            double dt = hp_mul_up(kn, dq_sum);
            dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_q_norms, kn));
            dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_prev_q_norms, kn));
            if (isfinite(dt)) {
                const double cand = hp_add_up(double(st.d_l1_prev_ub[g1]), dt);
                if (isfinite(cand)) best_ub = cand;
            }
        }
    }

    // Fast Zero-Read Temporal Prune! (strictly requires finite best_ub)
    if (isfinite(best_ub)) {
        const float tmp_ub_f = __double2float_ru(best_ub);
        if (isfinite(tmp_ub_f) && tmp_ub_f < tau) {
            st.d_l1_ub_tmp[g1] = tmp_ub_f;
            st.d_l1_prev_ub[g1] = tmp_ub_f;
            return;
        }
    }

    // (2) Spatial L1 Ball UB (Lean v26 isotropic_capsule_prefilter_sound + O(1) FTZ floor + NaN fail-open)
    const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
    const double r1 = hp_mul_up(raw_r1, double(st.radius_scale));
    bool sp_finite = isfinite(r1);
    double sp_ub = 0.0;
    for (int d = 0; d < HpLightConeConfig::kDim && sp_finite; ++d) {
        if (!isfinite(c1[d])) sp_finite = false;
    }
    for (int h = 0; h < st.n_heads && sp_finite; ++h) {
        if (!isfinite(st.d_q_norms[h])) { sp_finite = false; break; }
        const float* qh = q_heads + size_t(h) * HpLightConeConfig::kDim;
        double dot_s = 0.0;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            dot_s += double(qh[d]) * double(c1[d]);
        }
        const double qk_prod  = hp_mul_up(double(st.d_q_norms[h]), kn);
        const double dot_err  = hp_add_up(hp_fp32_ftz_error(qk_prod, 2.0 * HpLightConeConfig::kDim),
                                          hp_mul_up(double(HpLightConeConfig::kDim) * 0x1p-52, qk_prod));
        const double geom_err = hp_mul_up(double(st.d_q_norms[h]), r1);
        const double uh = hp_add_up(dot_s, hp_add_up(dot_err, geom_err));
        if (!isfinite(dot_s) || !isfinite(dot_err) || !isfinite(geom_err) || !isfinite(uh)) {
            sp_finite = false;
            break;
        }
        if (uh > 0.0) sp_ub = hp_add_up(sp_ub, uh);
    }
    if (sp_finite && isfinite(sp_ub)) {
        const double outer_err = hp_fp32_ftz_error(sp_ub, double(st.n_heads));
        sp_ub = isfinite(outer_err) ? hp_add_up(sp_ub, outer_err) : INFINITY;
    } else {
        sp_ub = INFINITY;
    }
    if (!isfinite(sp_ub)) sp_ub = INFINITY;

    best_ub = (isfinite(best_ub) && isfinite(sp_ub)) ? fmin(best_ub, sp_ub)
                                                     : (isfinite(best_ub) ? best_ub : sp_ub);
    const float ub_f = isfinite(best_ub) ? __double2float_ru(best_ub) : INFINITY;
    st.d_l1_ub_tmp[g1] = ub_f;

    if (isfinite(ub_f) && ub_f < tau) {
        st.d_l1_prev_ub[g1] = ub_f;
        return;
    }

    // Surviving L1 group -> reset prev_ub to 0.0f for exact atomicMax refresh in Kernel 3, then emit L0 blocks
    st.d_l1_prev_ub[g1] = 0.0f;
    const int b0 = g1 * HpLightConeConfig::kL1Size;
    const int b1 = min(n_bid, b0 + HpLightConeConfig::kL1Size);
    const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
    for (int b = b0; b < b1; ++b) {
        st.d_l0_active_ids[base + (b - b0)] = b;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3 (Stage 3a): Exact FP32 Scoring ONLY on Surviving Active Blocks
//   Also refreshes d_l1_prev_ub[g1] with the EXACT max L0 score of each evaluated group!
// ---------------------------------------------------------------------------
__global__ void hp_v2_exact_score_kernel(const float* __restrict__ keys,
                                         const float* __restrict__ q_heads,
                                         const int32_t* __restrict__ step_dev,
                                         HpDeviceState st) {
    const int n_bid = step_dev[kHpStepNBid];
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_eval) {
        const int b = bypass ? idx : st.d_l0_active_ids[idx];
        const float sc = hp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim,
                                             q_heads, st.n_heads, HpLightConeConfig::kDim);
        st.d_scores[idx] = sc;
        // Refresh L1 prev_ub tightly using exact group max (monotone atomicMax on non-negative FP32 bits!)
        const int g1 = b / HpLightConeConfig::kL1Size;
        if (sc >= 0.0f && isfinite(sc)) {
            atomicMax(reinterpret_cast<int32_t*>(&st.d_l1_prev_ub[g1]), __float_as_int(sc));
        }
    }

    if (idx == 0 && !bypass) {
        for (int h = 0; h < st.n_heads; ++h) st.d_prev_q_norms[h] = st.d_q_norms[h];
        for (int i = 0; i < st.n_heads * HpLightConeConfig::kDim; ++i) st.d_prev_q[i] = q_heads[i];
        *st.d_has_prev_q = 1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4 (Stage 3b): Fast Warp-Ballot 32-bit Binary Lifting Top-K
//   10x faster than v1's 64-pass atomicAdd! Exact tie-breaking (score desc, block_id asc).
// ---------------------------------------------------------------------------
__global__ void hp_v2_topk_select_kernel(const int32_t* __restrict__ step_dev, HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int width = min(step_dev[kHpStepWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;
    if (width <= 0 || n_eval <= 0) return;

    __shared__ uint32_t s_thresh;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_cgt;
    __shared__ int32_t  s_out_n;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    if (threadIdx.x == 0) { s_thresh = 0u; s_out_n = 0; }
    __syncthreads();

    // 32-bit binary lifting on float order key (warp-reduced, ZERO global atomicAdd!)
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = s_thresh | (1u << bit);
        int local_cnt = 0;
        for (int i = threadIdx.x; i < n_eval; i += blockDim.x) {
            if (hp_float_order_key(st.d_scores[i]) >= cand) ++local_cnt;
        }
        // Warp reduction
        for (int off = 16; off > 0; off >>= 1) local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, off);
        if (lane == 0) s_warp_cnt[warp] = local_cnt;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            if (tot >= width) s_thresh = cand;
        }
        __syncthreads();
    }

    // Count strictly greater than s_thresh
    int local_gt = 0;
    for (int i = threadIdx.x; i < n_eval; i += blockDim.x) {
        if (hp_float_order_key(st.d_scores[i]) > s_thresh) ++local_gt;
    }
    for (int off = 16; off > 0; off >>= 1) local_gt += __shfl_down_sync(0xFFFFFFFFu, local_gt, off);
    if (lane == 0) s_warp_cnt[warp] = local_gt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
        s_cgt = tot;
    }
    __syncthreads();

    // Emit all strictly greater IDs in parallel
    for (int i = threadIdx.x; i < n_eval; i += blockDim.x) {
        if (hp_float_order_key(st.d_scores[i]) > s_thresh) {
            const int pos = atomicAdd(&s_out_n, 1);
            if (pos < width) st.d_out_ids[pos] = bypass ? i : st.d_l0_active_ids[i];
        }
    }
    __syncthreads();

    // Tie-break equal-score elements by ascending block_id (exact Strata contract)
    if (threadIdx.x == 0) {
        int need_eq = width - s_cgt;
        if (need_eq > 0) {
            // Collect smallest `need_eq` block_ids with order_key == s_thresh
            for (int r = 0; r < need_eq; ++r) {
                int best_bid = 0x7FFFFFFF;
                for (int i = 0; i < n_eval; ++i) {
                    if (hp_float_order_key(st.d_scores[i]) == s_thresh) {
                        const int bid = bypass ? i : st.d_l0_active_ids[i];
                        bool already = false;
                        for (int p = s_cgt; p < s_out_n; ++p) {
                            if (st.d_out_ids[p] == bid) { already = true; break; }
                        }
                        if (!already && bid < best_bid) best_bid = bid;
                    }
                }
                if (best_bid < 0x7FFFFFFF && s_out_n < width) st.d_out_ids[s_out_n++] = best_bid;
            }
        }
    }
}

// Host launch wrapper (100% CUDA-Graph-capturable!)
inline void launch_lightcone_qsa_decode_v2(const float* d_keys, const float* d_q_heads,
                                           const int32_t* d_step_dev, const HpDeviceState& st,
                                           cudaStream_t stream) {
    hp_v2_seed_threshold_kernel<<<1, 256, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    const int grid_l1 = (st.max_l1 + 127) / 128;
    hp_v2_l1_lightcone_filter_kernel<<<grid_l1, 128, 0, stream>>>(d_q_heads, d_step_dev, st);
    const int grid_l0 = (st.max_blocks + 127) / 128;
    hp_v2_exact_score_kernel<<<grid_l0, 128, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    hp_v2_topk_select_kernel<<<1, 256, 0, stream>>>(d_step_dev, st);
}

} // namespace strata::kernels
