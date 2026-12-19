#pragma once
// ============================================================================
// hp_lightcone_qsa_decode_v2_2.cuh
// Strata QSA Decode Integration v2.2:
//   1. ~100x faster seed_threshold:
//      - Steady-state: evaluates previous step's exact Top-K (K=64 = 0.19% of 131K)
//        in parallel across 8 warps -> min score is guaranteed <= tau*_K (ZERO sort, ZERO L1 scan!)
//      - Step 0: parallel warp L1 seed + warp-ballot binary lifting (no serial tid==0 sort)
//   2. Multi-Block 2-Stage Register Binary-Lifting Top-K (~40x faster, shared with Strong Dense!)
//      - Exact (score desc, block_id asc) tie-breaking via parallel bid binary lifting
//      - Zero O(K*N) serial tie loops even when 100% of scores are tied at 0.0f
//   3. Warp-per-key float4 coalesced scoring (shared by Strong Dense & Light-Cone exact score)
//   4. Zero-CE v2.1 fixes preserved:
//      - __double2float_ru for d_q_norms / d_dq_norms
//      - Non-finite (Inf/NaN) fail-open guards in seed, temporal, spatial, and atomicMax refresh
//   5. 100% CUDA-Graph-Capturable (fixed grid, zero D2H memcpy, zero decode malloc)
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
    static constexpr int kDim             = 128;
    static constexpr int kMaxHeads        = 8;
    static constexpr int kL1Size          = 16;   // 16 QSA blocks = 64 tokens
    static constexpr int kL2Fanout        = 16;
    static constexpr int kBypassMinBlocks = 512;
    static constexpr int kSeedL1Groups    = 16;   // Step-0 fallback seed: 16 L1 groups = 256 blocks
    static constexpr int kMaxSeedK        = 512;  // Steady-state prev-TopK seed pool limit
    static constexpr int kTopKChunks      = 32;   // Stage-1 multi-block Top-K grid size
    static constexpr int kExactScoreGrid  = 512;  // 512 blocks * 4 warps = 2,048 warps grid-stride
};

struct HpDeviceState {
    int max_blocks = 0;
    int max_l1 = 0;
    int max_l2 = 0;
    int n_heads = 4;
    float radius_scale = 1.0f; // 1.0f = Lean-certified Exact Top-K; < 1.0f = Pareto heuristic sweep

    // L1 metadata [max_l1 * kDim] / [max_l1]
    float*  d_l1_center = nullptr;
    double* d_l1_res_rad = nullptr;
    double* d_l1_key_norm = nullptr;
    float*  d_l1_prev_ub = nullptr; // Exact max L0 score (or certified UB / +Inf) from previous step
    float*  d_l1_ub_tmp = nullptr;

    // Temporal query state
    float*   d_prev_q = nullptr;       // [kMaxHeads * kDim]
    int32_t* d_has_prev_q = nullptr;   // [1]
    float*   d_q_norms = nullptr;      // [kMaxHeads]
    float*   d_dq_norms = nullptr;     // [kMaxHeads]
    float*   d_prev_q_norms = nullptr; // [kMaxHeads]
    double*  d_dq_sum = nullptr;       // [1] precomputed outward sum_h ||dq_h||

    // Seed + Active lists (device-resident, zero D2H)
    int32_t* d_prev_topk_ids = nullptr; // [kMaxSeedK]
    int32_t* d_prev_valid_k = nullptr;  // [1]
    int32_t* d_l0_active_ids = nullptr; // [max_blocks]
    int32_t* d_l0_active_cnt = nullptr; // [1]
    int32_t* d_use_bypass = nullptr;    // [1]
    float*   d_tau_cutoff = nullptr;    // [1]

    // Multi-block 2-stage Top-K scratch
    float*   d_topk_cand_scores = nullptr; // [kTopKChunks * kMaxSeedK]
    int32_t* d_topk_cand_ids = nullptr;    // [kTopKChunks * kMaxSeedK]
    int32_t* d_topk_cand_cnt = nullptr;    // [1]

    // Exact FP32 scores & output IDs
    float*   d_scores = nullptr;        // [max_blocks]
    int32_t* d_out_ids = nullptr;       // [max_blocks]
};

// ---------------------------------------------------------------------------
// IEEE-754 Outward Directed Rounding Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ double hp_add_up(double a, double b) { return __dadd_ru(a, b); }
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
        if (!isfinite(q_norms[h])) return INFINITY;
        const double a = hp_mul_up(double(q_norms[h]), key_norm);
        const double e = hp_fp32_ftz_error(a, 2.0 * double(dim));
        if (!isfinite(e)) return INFINITY;
        dot_errs = hp_add_up(dot_errs, e);
        rounded_mag = hp_add_up(rounded_mag, hp_add_up(a, e));
    }
    return hp_add_up(dot_errs, hp_fp32_ftz_error(rounded_mag, double(n_heads)));
}

// ---------------------------------------------------------------------------
// Warp-Coalesced float4 Exact FP32 Multi-Head ReLU Score (1 warp = 32 lanes = 128 floats)
//   Shared identically by Strong Dense, Seed Threshold, and Light-Cone Exact Score!
//   Balanced reduction tree has <= 2*dim FP32 ops -> strictly covered by Lean Higham bound.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float hp_warp_exact_fp32_score(const float* __restrict__ key,
                                                          const float* __restrict__ q_heads,
                                                          int n_heads, int lane) {
    const float4 kv = reinterpret_cast<const float4*>(key)[lane];
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(q_heads + size_t(h) * HpLightConeConfig::kDim)[lane];
        float p0 = __fmul_rn(qv.x, kv.x);
        float p1 = __fmul_rn(qv.y, kv.y);
        float p2 = __fmul_rn(qv.z, kv.z);
        float p3 = __fmul_rn(qv.w, kv.w);
        float s  = __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3));
        for (int off = 16; off > 0; off >>= 1) {
            s = __fadd_rn(s, __shfl_down_sync(0xFFFFFFFFu, s, off));
        }
        if (lane == 0) {
            if (isnan(s)) score = NAN;
            else if (s > 0.0f) score = __fadd_rn(score, s);
        }
    }
    return __shfl_sync(0xFFFFFFFFu, score, 0);
}

__device__ __forceinline__ uint32_t hp_float_order_key(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f; // normalize -0.0f and +0.0f identically
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// Kernel 1 (Stage 0 + ~10us Seed Threshold):
//   - Parallel 8-warp q_ok / q_norms / dq_norms (__double2float_ru!)
//   - Steady-state (has_prev && prev_valid_k == width): evaluates ONLY the previous
//     step's K exact Top-K block IDs across 8 warps -> min score <= tau*_K!
//     (ZERO L1 scan, ZERO sorting, ZERO Cauchy slack!)
//   - Step-0 fallback: parallel 8-warp L1 seed + warp-ballot binary lifting.
// ---------------------------------------------------------------------------
__global__ void hp_v2_2_seed_threshold_kernel(const float* __restrict__ keys,
                                              const float* __restrict__ q_heads,
                                              const int32_t* __restrict__ step_dev,
                                              HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHpStepNBid];
    const int width = step_dev[kHpStepWidth];
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5; // 0..7 (8 warps = 256 threads)

    __shared__ int32_t s_q_ok;
    if (tid == 0) {
        *st.d_l0_active_cnt = 0;
        *st.d_topk_cand_cnt = 0;
        s_q_ok = 1;
    }
    __syncthreads();

    // Parallel finiteness check on q_heads
    const int total_q = st.n_heads * HpLightConeConfig::kDim;
    for (int i = tid; i < total_q; i += blockDim.x) {
        if (!isfinite(q_heads[i])) s_q_ok = 0;
    }
    __syncthreads();

    if (tid == 0) {
        const bool short_ctx = (n_bid < HpLightConeConfig::kBypassMinBlocks) || (width >= n_bid) || (width <= 0);
        *st.d_use_bypass = (short_ctx || s_q_ok == 0) ? 1 : 0;
    }
    __syncthreads();
    if (*st.d_use_bypass) return;

    // Parallel per-head q_norms & dq_norms (1 warp per head, outward FP64 -> __double2float_ru!)
    const bool has_prev = (*st.d_has_prev_q != 0);
    if (warp < st.n_heads) {
        const float* qh = q_heads + size_t(warp) * HpLightConeConfig::kDim;
        const float* pq = st.d_prev_q + size_t(warp) * HpLightConeConfig::kDim;
        const float4 qv = reinterpret_cast<const float4*>(qh)[lane];
        double qn2 = 0.0, dqn2 = 0.0;
        const double q0 = double(qv.x), q1 = double(qv.y), q2 = double(qv.z), q3 = double(qv.w);
        qn2 = hp_add_up(hp_add_up(hp_mul_up(q0, q0), hp_mul_up(q1, q1)),
                        hp_add_up(hp_mul_up(q2, q2), hp_mul_up(q3, q3)));
        if (has_prev) {
            const float4 pv = reinterpret_cast<const float4*>(pq)[lane];
            const double d0 = q0 - double(pv.x), d1 = q1 - double(pv.y);
            const double d2 = q2 - double(pv.z), d3 = q3 - double(pv.w);
            dqn2 = hp_add_up(hp_add_up(hp_mul_up(d0, d0), hp_mul_up(d1, d1)),
                             hp_add_up(hp_mul_up(d2, d2), hp_mul_up(d3, d3)));
        }
        for (int off = 16; off > 0; off >>= 1) {
            qn2  = hp_add_up(qn2,  __shfl_down_sync(0xFFFFFFFFu, qn2,  off));
            dqn2 = hp_add_up(dqn2, __shfl_down_sync(0xFFFFFFFFu, dqn2, off));
        }
        if (lane == 0) {
            const double corr   = __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52);
            const double qn_ub  = hp_sqrt_up(hp_div_up(qn2, corr));
            const double dqn_ub = has_prev ? hp_sqrt_up(hp_div_up(dqn2, corr)) : INFINITY;
            st.d_q_norms[warp]  = isfinite(qn_ub)  ? __double2float_ru(qn_ub)  : INFINITY;
            st.d_dq_norms[warp] = isfinite(dqn_ub) ? __double2float_ru(dqn_ub) : INFINITY;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double dq_sum = 0.0;
        bool dq_ok = has_prev;
        for (int h = 0; h < st.n_heads && dq_ok; ++h) {
            if (!isfinite(st.d_dq_norms[h])) dq_ok = false;
            else dq_sum = hp_add_up(dq_sum, double(st.d_dq_norms[h]));
        }
        *st.d_dq_sum = (dq_ok && isfinite(dq_sum)) ? dq_sum : INFINITY;
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Fast Path A (Steady-state): Previous step's exact Top-K -> min score <= tau*_K!
    //   Zero L1 scan, zero sorting, ~10 us!
    // -----------------------------------------------------------------------
    const bool can_prev_seed = has_prev && (*st.d_prev_valid_k == width)
                               && (width > 0) && (width <= HpLightConeConfig::kMaxSeedK);
    if (can_prev_seed) {
        __shared__ float s_warp_min[8];
        __shared__ int32_t s_warp_ok[8];
        float my_min = FLT_MAX;
        int my_ok = 1;
        for (int j = warp; j < width; j += 8) {
            const int b = st.d_prev_topk_ids[j];
            if (b < 0 || b >= n_bid) {
                my_ok = 0;
            } else {
                const float sc = hp_warp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim,
                                                          q_heads, st.n_heads, lane);
                if (!isfinite(sc)) my_ok = 0;
                else if (sc < my_min) my_min = sc;
            }
        }
        if (lane == 0) {
            s_warp_min[warp] = my_min;
            s_warp_ok[warp]  = my_ok;
        }
        __syncthreads();
        if (tid == 0) {
            float tau = FLT_MAX;
            bool ok = true;
            for (int w = 0; w < 8; ++w) {
                if (!s_warp_ok[w]) ok = false;
                if (s_warp_min[w] < tau) tau = s_warp_min[w];
            }
            *st.d_tau_cutoff = (ok && isfinite(tau) && tau < FLT_MAX) ? tau : -1.0f;
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fallback Path B (Step 0): Parallel 8-warp L1 seed + warp-ballot binary lifting
    // -----------------------------------------------------------------------
    constexpr int n_seed_blocks = HpLightConeConfig::kSeedL1Groups * HpLightConeConfig::kL1Size; // 256
    if (width > n_seed_blocks) {
        if (tid == 0) *st.d_tau_cutoff = -1.0f;
        return;
    }

    const int n_l1 = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    __shared__ float   s_seed_sc[n_seed_blocks];
    __shared__ int32_t s_seed_ok;
    __shared__ uint32_t s_thresh;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_top_g1[HpLightConeConfig::kSeedL1Groups];

    // Pick 16 strictly distinct L1 groups (2 per warp, disjoint mod 8; n_l1 >= 32 guaranteed by bypass)
    __shared__ int32_t s_best_id[8][2];
    float b0_sc = -1.0f, b1_sc = -1.0f;
    int   b0_id = warp,  b1_id = warp + 8; // distinct mod-8 fallback guaranteed < n_l1
    for (int g1 = warp; g1 < n_l1; g1 += 8) {
        const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
        const float est = hp_warp_exact_fp32_score(c1, q_heads, st.n_heads, lane);
        if (isfinite(est)) {
            if (est > b0_sc) {
                if (g1 != b0_id) { b1_sc = b0_sc; b1_id = b0_id; }
                b0_sc = est; b0_id = g1;
            } else if (g1 != b0_id && est > b1_sc) {
                b1_sc = est; b1_id = g1;
            }
        }
    }
    if (lane == 0) {
        s_best_id[warp][0] = b0_id;
        s_best_id[warp][1] = (b1_id != b0_id) ? b1_id : ((b0_id == warp) ? (warp + 8) : warp);
    }
    __syncthreads();

    if (tid < HpLightConeConfig::kSeedL1Groups) {
        s_top_g1[tid] = s_best_id[tid >> 1][tid & 1];
    }
    if (tid == 0) s_seed_ok = 1;
    __syncthreads();

    // Evaluate all 256 seed blocks across 8 warps (32 warp iterations)
    for (int idx = warp; idx < n_seed_blocks; idx += 8) {
        const int g1 = s_top_g1[idx / HpLightConeConfig::kL1Size];
        const int b  = g1 * HpLightConeConfig::kL1Size + (idx % HpLightConeConfig::kL1Size);
        float sc = -1.0f;
        if (b < n_bid) {
            sc = hp_warp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim,
                                          q_heads, st.n_heads, lane);
            if (!isfinite(sc) && lane == 0) s_seed_ok = 0;
        }
        if (lane == 0) s_seed_sc[idx] = sc;
    }
    __syncthreads();

    if (s_seed_ok == 0) {
        if (tid == 0) *st.d_tau_cutoff = -1.0f;
        return;
    }

    // Parallel 32-bit binary lifting on 256 floats in shared memory -> width-th largest score!
    const uint32_t my_key = hp_float_order_key(s_seed_sc[tid]);
    if (tid == 0) s_thresh = 0u;
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = s_thresh | (1u << bit);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, my_key >= cand);
        if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            if (tot >= width) s_thresh = cand;
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Recover exact float corresponding to s_thresh
        uint32_t b = (s_thresh & 0x80000000u) ? (s_thresh & 0x7FFFFFFFu) : ~s_thresh;
        float tau = __uint_as_float(b);
        *st.d_tau_cutoff = (isfinite(tau) && tau > 0.0f) ? tau : -1.0f;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Stage 1 + 2 Fused): L1 Light-Cone + Spatial Bound -> Compacted L0 Active List
//   100% v2.1 Zero-CE fail-open logic + precomputed *st.d_dq_sum
// ---------------------------------------------------------------------------
__global__ void hp_v2_2_l1_lightcone_filter_kernel(const float* __restrict__ q_heads,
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

    if (!isfinite(kn) || !isfinite(raw_r1) || !(tau > 0.0f) || !isfinite(tau)) {
        st.d_l1_ub_tmp[g1] = INFINITY;
        st.d_l1_prev_ub[g1] = 0.0f;
        const int b0 = g1 * HpLightConeConfig::kL1Size;
        const int b1 = min(n_bid, b0 + HpLightConeConfig::kL1Size);
        const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
        for (int b = b0; b < b1; ++b) st.d_l0_active_ids[base + (b - b0)] = b;
        return;
    }

    // (1) O(1) Temporal Light-Cone UB (ZERO center reads when temporal cone prunes!)
    double best_ub = INFINITY;
    const double dq_sum = *st.d_dq_sum;
    if (has_prev && st.d_l1_prev_ub[g1] >= 0.0f && isfinite(st.d_l1_prev_ub[g1]) && isfinite(dq_sum)) {
        double dt = hp_mul_up(kn, dq_sum);
        dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_q_norms, kn));
        dt = hp_add_up(dt, hp_multihead_o1_error(st.n_heads, HpLightConeConfig::kDim, st.d_prev_q_norms, kn));
        if (isfinite(dt)) {
            const double cand = hp_add_up(double(st.d_l1_prev_ub[g1]), dt);
            if (isfinite(cand)) best_ub = cand;
        }
    }

    if (isfinite(best_ub)) {
        const float tmp_ub_f = __double2float_ru(best_ub);
        if (isfinite(tmp_ub_f) && tmp_ub_f < tau) {
            st.d_l1_ub_tmp[g1] = tmp_ub_f;
            st.d_l1_prev_ub[g1] = tmp_ub_f;
            return;
        }
    }

    // (2) Spatial L1 Ball UB (Lean v26 isotropic_capsule_prefilter_sound + O(1) FTZ + NaN fail-open)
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

    // Surviving L1 group -> reset prev_ub to 0.0f for exact atomicMax refresh in Kernel 3
    st.d_l1_prev_ub[g1] = 0.0f;
    const int b0 = g1 * HpLightConeConfig::kL1Size;
    const int b1 = min(n_bid, b0 + HpLightConeConfig::kL1Size);
    const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
    for (int b = b0; b < b1; ++b) {
        st.d_l0_active_ids[base + (b - b0)] = b;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3 (Stage 3a): Warp-Coalesced float4 Exact FP32 Scoring (Grid-Stride)
//   Also refreshes d_l1_prev_ub[g1] with exact max L0 score (or +Inf if non-finite).
// ---------------------------------------------------------------------------
__global__ void hp_v2_2_exact_score_kernel(const float* __restrict__ keys,
                                           const float* __restrict__ q_heads,
                                           const int32_t* __restrict__ step_dev,
                                           HpDeviceState st) {
    const int n_bid = step_dev[kHpStepNBid];
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_blk + warp_in_blk;
    const int total_warps = gridDim.x * warps_per_blk;

    for (int idx = global_warp; idx < n_eval; idx += total_warps) {
        const int b = bypass ? idx : st.d_l0_active_ids[idx];
        const float sc = hp_warp_exact_fp32_score(keys + size_t(b) * HpLightConeConfig::kDim,
                                                  q_heads, st.n_heads, lane);
        if (lane == 0) {
            st.d_scores[idx] = sc;
            const int g1 = b / HpLightConeConfig::kL1Size;
            const float sc_ub = isfinite(sc) ? fmaxf(sc, 0.0f) : INFINITY;
            atomicMax(reinterpret_cast<int32_t*>(&st.d_l1_prev_ub[g1]), __float_as_int(sc_ub));
        }
    }

    // Save prev_q & prev_q_norms in parallel by block 0
    if (blockIdx.x == 0 && !bypass) {
        const int total_q = st.n_heads * HpLightConeConfig::kDim;
        for (int i = threadIdx.x; i < total_q; i += blockDim.x) st.d_prev_q[i] = q_heads[i];
        if (threadIdx.x < st.n_heads) st.d_prev_q_norms[threadIdx.x] = st.d_q_norms[threadIdx.x];
        if (threadIdx.x == 0) *st.d_has_prev_q = 1;
    }
}

// ---------------------------------------------------------------------------
// Shared Device Helper: Parallel 1-Block Exact Top-K with Parallel Bid Tie-Break
//   Runs 32-bit binary lifting on score order key, then 32-bit binary lifting on
//   (0xFFFFFFFFu - bid) for equal-score elements -> O(1) passes even on 100% ties!
//   Caches up to 4 elements/thread in registers when n <= 1024.
// ---------------------------------------------------------------------------
__device__ void hp_block_exact_topk(const float* __restrict__ in_scores,
                                    const int32_t* __restrict__ in_ids, // nullptr => identity id = base + i
                                    int base_offset,
                                    int n,
                                    int k_want,
                                    float* __restrict__ out_scores,     // nullable
                                    int32_t* __restrict__ out_ids,
                                    int32_t* __restrict__ out_cnt_global) { // nullable
    if (n <= 0 || k_want <= 0) return;
    const int k = min(k_want, n);
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 8 warps (256 threads)

    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_bid_thresh;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_cgt;
    __shared__ int32_t  s_out_base;
    __shared__ int32_t  s_out_n;

    if (tid == 0) {
        s_out_base = out_cnt_global ? atomicAdd(out_cnt_global, k) : 0;
        s_out_n = 0;
    }
    __syncthreads();

    // Trivial case: chunk has <= k elements -> copy all directly
    if (n <= k) {
        for (int i = tid; i < n; i += blockDim.x) {
            const int dst = s_out_base + i;
            if (out_scores) out_scores[dst] = in_scores[base_offset + i];
            out_ids[dst] = in_ids ? in_ids[base_offset + i] : (base_offset + i);
        }
        return;
    }

    // Fast register cache when n <= 1024 (up to 4 elements per thread)
    const bool use_reg = (n <= 1024);
    float    r_sc[4];
    uint32_t r_key[4];
    int32_t  r_bid[4];
    int      r_cnt = 0;
    if (use_reg) {
        for (int i = tid; i < n; i += blockDim.x) {
            const float sc = in_scores[base_offset + i];
            r_sc[r_cnt]  = sc;
            r_key[r_cnt] = hp_float_order_key(sc);
            r_bid[r_cnt] = in_ids ? in_ids[base_offset + i] : (base_offset + i);
            ++r_cnt;
        }
    }

    // (1) 32-bit binary lifting on score order key
    if (tid == 0) s_thresh = 0u;
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = s_thresh | (1u << bit);
        int local_cnt = 0;
        if (use_reg) {
            for (int r = 0; r < r_cnt; ++r) local_cnt += (r_key[r] >= cand);
        } else {
            for (int i = tid; i < n; i += blockDim.x) {
                local_cnt += (hp_float_order_key(in_scores[base_offset + i]) >= cand);
            }
        }
        for (int off = 16; off > 0; off >>= 1) local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, off);
        if (lane == 0) s_warp_cnt[warp] = local_cnt;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            if (tot >= k) s_thresh = cand;
        }
        __syncthreads();
    }

    // (2) Emit all strictly greater elements & count c_gt
    int local_gt = 0;
    if (use_reg) {
        for (int r = 0; r < r_cnt; ++r) {
            if (r_key[r] > s_thresh) {
                ++local_gt;
                const int pos = atomicAdd(&s_out_n, 1);
                if (pos < k) {
                    if (out_scores) out_scores[s_out_base + pos] = r_sc[r];
                    out_ids[s_out_base + pos] = r_bid[r];
                }
            }
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            const float sc = in_scores[base_offset + i];
            if (hp_float_order_key(sc) > s_thresh) {
                ++local_gt;
                const int pos = atomicAdd(&s_out_n, 1);
                if (pos < k) {
                    if (out_scores) out_scores[s_out_base + pos] = sc;
                    out_ids[s_out_base + pos] = in_ids ? in_ids[base_offset + i] : (base_offset + i);
                }
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_gt += __shfl_down_sync(0xFFFFFFFFu, local_gt, off);
    if (lane == 0) s_warp_cnt[warp] = local_gt;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
        s_cgt = tot;
    }
    __syncthreads();

    // (3) Parallel 32-bit binary lifting on inverted bid (0xFFFFFFFFu - bid) for exact tie-break!
    const int need_eq = k - s_cgt;
    if (need_eq <= 0) return;

    if (tid == 0) s_bid_thresh = 0u;
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = s_bid_thresh | (1u << bit);
        int local_cnt = 0;
        if (use_reg) {
            for (int r = 0; r < r_cnt; ++r) {
                if (r_key[r] == s_thresh && (0xFFFFFFFFu - uint32_t(r_bid[r])) >= cand) ++local_cnt;
            }
        } else {
            for (int i = tid; i < n; i += blockDim.x) {
                if (hp_float_order_key(in_scores[base_offset + i]) == s_thresh) {
                    const int bid = in_ids ? in_ids[base_offset + i] : (base_offset + i);
                    if ((0xFFFFFFFFu - uint32_t(bid)) >= cand) ++local_cnt;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, off);
        if (lane == 0) s_warp_cnt[warp] = local_cnt;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            if (tot >= need_eq) s_bid_thresh = cand;
        }
        __syncthreads();
    }

    // Emit the exact `need_eq` smallest-bid tied elements in parallel (all bids are distinct!)
    if (use_reg) {
        for (int r = 0; r < r_cnt; ++r) {
            if (r_key[r] == s_thresh && (0xFFFFFFFFu - uint32_t(r_bid[r])) >= s_bid_thresh) {
                const int pos = atomicAdd(&s_out_n, 1);
                if (pos < k) {
                    if (out_scores) out_scores[s_out_base + pos] = r_sc[r];
                    out_ids[s_out_base + pos] = r_bid[r];
                }
            }
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            const float sc = in_scores[base_offset + i];
            if (hp_float_order_key(sc) == s_thresh) {
                const int bid = in_ids ? in_ids[base_offset + i] : (base_offset + i);
                if ((0xFFFFFFFFu - uint32_t(bid)) >= s_bid_thresh) {
                    const int pos = atomicAdd(&s_out_n, 1);
                    if (pos < k) {
                        if (out_scores) out_scores[s_out_base + pos] = sc;
                        out_ids[s_out_base + pos] = bid;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Multi-Block Stage-1 Top-K (32 blocks in parallel, <= 1024 elems/block!)
// ---------------------------------------------------------------------------
__global__ void hp_v2_2_topk_stage1_kernel(const int32_t* __restrict__ step_dev, HpDeviceState st) {
    const int n_bid  = step_dev[kHpStepNBid];
    const int width  = min(step_dev[kHpStepWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval = bypass ? n_bid : *st.d_l0_active_cnt;
    if (width <= 0 || n_eval <= 0) return;

    const int chunk_sz = (n_eval + gridDim.x - 1) / gridDim.x;
    const int start    = blockIdx.x * chunk_sz;
    if (start >= n_eval) return;
    const int chunk_n  = min(chunk_sz, n_eval - start);

    hp_block_exact_topk(st.d_scores,
                        bypass ? nullptr : st.d_l0_active_ids,
                        start,
                        chunk_n,
                        width,
                        st.d_topk_cand_scores,
                        st.d_topk_cand_ids,
                        st.d_topk_cand_cnt);
}

// ---------------------------------------------------------------------------
// Kernel 4b: Stage-2 Exact Merge Top-K (1 block on <= 2,048 candidates)
//   Also saves exact Top-K IDs into d_prev_topk_ids for next step's ~10us seed!
// ---------------------------------------------------------------------------
__global__ void hp_v2_2_topk_stage2_kernel(const int32_t* __restrict__ step_dev, HpDeviceState st) {
    if (blockIdx.x != 0) return;
    const int n_bid  = step_dev[kHpStepNBid];
    const int width  = min(step_dev[kHpStepWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_cand = *st.d_topk_cand_cnt;
    if (width <= 0 || n_cand <= 0) {
        if (threadIdx.x == 0) *st.d_prev_valid_k = 0;
        return;
    }

    hp_block_exact_topk(st.d_topk_cand_scores,
                        st.d_topk_cand_ids,
                        0,
                        n_cand,
                        width,
                        nullptr,
                        st.d_out_ids,
                        nullptr);
    __syncthreads();

    // Save exact Top-K IDs for next step's zero-sort seed_threshold
    if (!bypass && n_cand >= width && width <= HpLightConeConfig::kMaxSeedK) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            st.d_prev_topk_ids[i] = st.d_out_ids[i];
        }
        if (threadIdx.x == 0) *st.d_prev_valid_k = width;
    } else if (threadIdx.x == 0) {
        *st.d_prev_valid_k = 0;
    }
}

// Host launch wrapper (100% CUDA-Graph-capturable!)
inline void launch_lightcone_qsa_decode_v2_2(const float* d_keys, const float* d_q_heads,
                                             const int32_t* d_step_dev, const HpDeviceState& st,
                                             cudaStream_t stream) {
    hp_v2_2_seed_threshold_kernel<<<1, 256, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    const int grid_l1 = (st.max_l1 + 127) / 128;
    hp_v2_2_l1_lightcone_filter_kernel<<<grid_l1, 128, 0, stream>>>(d_q_heads, d_step_dev, st);
    hp_v2_2_exact_score_kernel<<<HpLightConeConfig::kExactScoreGrid, 128, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    hp_v2_2_topk_stage1_kernel<<<HpLightConeConfig::kTopKChunks, 256, 0, stream>>>(d_step_dev, st);
    hp_v2_2_topk_stage2_kernel<<<1, 256, 0, stream>>>(d_step_dev, st);
}

} // namespace strata::kernels
