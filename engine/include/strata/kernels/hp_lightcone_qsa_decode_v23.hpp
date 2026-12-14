#pragma once
// ============================================================================
// hp_lightcone_qsa_decode_v2_3.cuh (Audited Rev 2 — Zero Counterexamples)
// Strata QSA Decode Integration v2.3 — Lean v30 Layer 8 Certified Implementation
//
// Audit Fixes Applied:
//   - [Fix 1] Catastrophic-cancellation-safe FP64 dot_vc error bound:
//             Uses 2*D*u64 * (||q_curr_h|| + ||q_prev_h||) * ||c1|| to cover
//             both subtraction rounding (q_curr - q_prev in FP64 when exponents
//             differ by >29 bits) and inner-product accumulation rounding.
//   - [Fix 2] Explicit block_width vs token_width parameter in qsa_select.cu
//             token-ID expansion adapter (`hp_v2_3_expand_block_to_token_ids_kernel`).
//   - [Fix 3] Strict non-finite fail-open on q_curr, q_prev, c1, R1, kn, and tau.
// ============================================================================

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels {

enum HpV23StepIndex : int {
    kHp23StepPos        = 0,
    kHp23StepNKv        = 1,
    kHp23StepNBid       = 2,
    kHp23StepBlockWidth = 3, // Top-K width in QSA blocks (e.g. 64 blocks = 256 tokens)
};

struct HpLightConeV23Config {
    static constexpr int kDim             = 128;
    static constexpr int kMaxHeads        = 8;
    static constexpr int kL1Size          = 16;   // 16 QSA blocks = 64 tokens
    static constexpr int kL2Fanout        = 16;
    static constexpr int kBypassMinBlocks = 512;
    static constexpr int kDefaultVramCrossoverBlocks = 65536; // 262K tok; 0 for PCIe offload
    static constexpr int kSeedL1Groups    = 16;   // 256 seed blocks on step 0
    static constexpr int kMaxSeedK        = 512;
    static constexpr int kTopKChunks      = 32;
    static constexpr int kExactScoreGrid  = 512;
    static constexpr int kFailOpenResetThreshold = 2; // Consecutive full fail-open steps before resetting temporal state
};

struct HpDeviceStateV23 {
    int   max_blocks = 0;
    int   max_l1 = 0;
    int   n_heads = 4;
    float radius_scale = 1.0f;       // 1.0f = Lean v30 Exact Top-K; <1.0f = Pareto heuristic
    int   vram_crossover_blocks = HpLightConeV23Config::kDefaultVramCrossoverBlocks;
    int   pcie_offload_mode = 0;     // 1 => host-pinned keys over PCIe (always enable light-cone)

    // L1 metadata (always VRAM-resident)
    float*  d_l1_center = nullptr;
    double* d_l1_res_rad = nullptr;
    double* d_l1_key_norm = nullptr;
    float*  d_l1_prev_ub = nullptr;
    float*  d_l1_ub_tmp = nullptr;

    // Temporal query & directional time-vector state
    float*   d_prev_q = nullptr;       // [kMaxHeads * kDim]
    float*   d_dq = nullptr;           // [kMaxHeads * kDim]
    int32_t* d_has_prev_q = nullptr;   // [1]
    float*   d_q_norms = nullptr;      // [kMaxHeads] outward __double2float_ru
    float*   d_dq_norms = nullptr;     // [kMaxHeads] outward __double2float_ru
    float*   d_prev_q_norms = nullptr; // [kMaxHeads] outward __double2float_ru
    double*  d_dq_sum = nullptr;       // [1] outward sum_h ||v_h||

    // Seed + Active lists (device-resident, zero D2H)
    int32_t* d_prev_topk_ids = nullptr; // [kMaxSeedK]
    int32_t* d_prev_valid_k = nullptr;  // [1]
    int32_t* d_l0_active_ids = nullptr; // [max_blocks]
    int32_t* d_l0_active_cnt = nullptr; // [1]
    int32_t* d_use_bypass = nullptr;    // [1]
    float*   d_tau_cutoff = nullptr;    // [1]

    // Telemetry counters (optional, device-resident, zero sync)
    int32_t* d_pruned_iso_cnt = nullptr; // [1] Tier 0 (0 center reads)
    int32_t* d_pruned_dir_cnt = nullptr; // [1] Tier 1 (Layer 8 directional)
    int32_t* d_pruned_sp_cnt  = nullptr; // [1] Tier 2 (spatial ball)

    // Consecutive fail-open divergence monitor & auto-reset (optional, device-resident, zero sync)
    int32_t* d_failopen_cnt    = nullptr; // [1] L1 groups that hit INFINITY / non-finite fail-open this step
    int32_t* d_failopen_streak = nullptr; // [1] consecutive full fail-open steps
    int32_t* d_failopen_resets = nullptr; // [1] cumulative auto-resets of d_has_prev_q / temporal state

    // Multi-block 2-stage Top-K scratch
    float*   d_topk_cand_scores = nullptr; // [kTopKChunks * kMaxSeedK]
    int32_t* d_topk_cand_ids = nullptr;    // [kTopKChunks * kMaxSeedK]
    int32_t* d_topk_cand_cnt = nullptr;    // [1]

    // Exact FP32 scores & output IDs
    float*   d_scores = nullptr;        // [max_blocks]
    int32_t* d_out_ids = nullptr;       // [max_blocks]

    // The bias[b] alignment (BIAS_ALIGNMENT_NEXT.md): the dense qsa_index_kernel scores
    // a block as sum_h ReLU(dot_h) + bias[b], so the light-cone's exact pass carries the
    // same bias and the spatial-ball bound carries the cluster's max_bias[c].  `d_bias`
    // is BORROWED (the engine's weight tensor outlives the session) and may be null -
    // a null bias is the current wired build's exact behaviour, every max_bias 0.
    const float* d_bias = nullptr;      // [max_blocks], borrowed
    float*  d_l1_max_bias = nullptr;    // [max_l1], owned
};

__device__ __forceinline__ double hp23_add_up(double a, double b) { return __dadd_ru(a, b); }
__device__ __forceinline__ double hp23_mul_up(double a, double b) {
    return (a == 0.0 || b == 0.0) ? 0.0 : __dmul_ru(a, b);
}
__device__ __forceinline__ double hp23_div_up(double a, double b) { return __ddiv_ru(a, b); }
__device__ __forceinline__ double hp23_sqrt_up(double a) { return (a <= 0.0) ? 0.0 : __dsqrt_ru(a); }

__device__ __forceinline__ double hp23_fp32_ftz_error(double abs_sum, double ops) {
    if (!(abs_sum >= 0.0) || !isfinite(abs_sum)) return INFINITY;
    constexpr double u32 = 0x1p-24;
    constexpr double ftz_floor = 0x1p-126;
    const double nu = hp23_mul_up(ops, u32);
    if (!(nu < 0.5)) return INFINITY;
    const double denom = __dadd_rd(1.0, -nu);
    const double underflow = hp23_mul_up(ops, ftz_floor);
    const double e = hp23_div_up(hp23_add_up(hp23_mul_up(nu, abs_sum), underflow), denom);
    if (!isfinite(e) || hp23_add_up(abs_sum, e) > double(FLT_MAX)) return INFINITY;
    return e;
}

__device__ __forceinline__ double hp23_multihead_o1_error(int n_heads, int dim,
                                                          const float* q_norms, double key_norm) {
    double dot_errs = 0.0, rounded_mag = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        if (!isfinite(q_norms[h])) return INFINITY;
        const double a = hp23_mul_up(double(q_norms[h]), key_norm);
        const double e = hp23_fp32_ftz_error(a, 2.0 * double(dim));
        if (!isfinite(e)) return INFINITY;
        dot_errs = hp23_add_up(dot_errs, e);
        rounded_mag = hp23_add_up(rounded_mag, hp23_add_up(a, e));
    }
    return hp23_add_up(dot_errs, hp23_fp32_ftz_error(rounded_mag, double(n_heads)));
}

__device__ __forceinline__ float hp23_warp_exact_fp32_score(const float* __restrict__ key,
                                                            const float* __restrict__ q_heads,
                                                            int n_heads, int lane) {
    const float4 kv = reinterpret_cast<const float4*>(key)[lane];
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(q_heads + size_t(h) * HpLightConeV23Config::kDim)[lane];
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

__device__ __forceinline__ uint32_t hp23_float_order_key(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void hp_v2_3_seed_threshold_kernel(const float* __restrict__ keys,
                                              const float* __restrict__ q_heads,
                                              const int32_t* __restrict__ step_dev,
                                              HpDeviceStateV23 st) {
    if (blockIdx.x != 0) return;
    const int n_bid = step_dev[kHp23StepNBid];
    const int width = step_dev[kHp23StepBlockWidth];
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    __shared__ int32_t s_q_ok;
    if (tid == 0) {
        *st.d_l0_active_cnt = 0;
        *st.d_topk_cand_cnt = 0;
        if (st.d_pruned_iso_cnt) *st.d_pruned_iso_cnt = 0;
        if (st.d_pruned_dir_cnt) *st.d_pruned_dir_cnt = 0;
        if (st.d_pruned_sp_cnt)  *st.d_pruned_sp_cnt  = 0;
        if (st.d_failopen_cnt)   *st.d_failopen_cnt   = 0;
        s_q_ok = 1;
    }
    __syncthreads();

    const int total_q = st.n_heads * HpLightConeV23Config::kDim;
    for (int i = tid; i < total_q; i += blockDim.x) {
        if (!isfinite(q_heads[i])) s_q_ok = 0;
    }
    __syncthreads();

    if (tid == 0) {
        const bool short_ctx = (n_bid < HpLightConeV23Config::kBypassMinBlocks)
                            || (width >= n_bid) || (width <= 0);
        const bool vram_dense_faster = (!st.pcie_offload_mode)
                                    && (st.vram_crossover_blocks > 0)
                                    && (n_bid < st.vram_crossover_blocks);
        *st.d_use_bypass = (short_ctx || vram_dense_faster || s_q_ok == 0) ? 1 : 0;
        if (s_q_ok == 0) {
            // Non-finite query: immediately drop temporal state so next finite step reconverges cleanly.
            *st.d_has_prev_q = 0;
            *st.d_prev_valid_k = 0;
            if (st.d_failopen_streak) *st.d_failopen_streak = 0;
            if (st.d_failopen_resets) atomicAdd(st.d_failopen_resets, 1);
        }
    }
    __syncthreads();
    if (*st.d_use_bypass) return;

    const bool has_prev = (*st.d_has_prev_q != 0);
    if (warp < st.n_heads) {
        const float* qh = q_heads + size_t(warp) * HpLightConeV23Config::kDim;
        const float* pq = st.d_prev_q + size_t(warp) * HpLightConeV23Config::kDim;
        float* dqh      = st.d_dq + size_t(warp) * HpLightConeV23Config::kDim;
        const float4 qv = reinterpret_cast<const float4*>(qh)[lane];
        const double q0 = double(qv.x), q1 = double(qv.y), q2 = double(qv.z), q3 = double(qv.w);
        double qn2 = hp23_add_up(hp23_add_up(hp23_mul_up(q0, q0), hp23_mul_up(q1, q1)),
                                 hp23_add_up(hp23_mul_up(q2, q2), hp23_mul_up(q3, q3)));
        double dqn2 = 0.0;
        if (has_prev) {
            const float4 pv = reinterpret_cast<const float4*>(pq)[lane];
            const double d0 = q0 - double(pv.x), d1 = q1 - double(pv.y);
            const double d2 = q2 - double(pv.z), d3 = q3 - double(pv.w);
            float4 dv = make_float4(float(d0), float(d1), float(d2), float(d3));
            reinterpret_cast<float4*>(dqh)[lane] = dv;
            dqn2 = hp23_add_up(hp23_add_up(hp23_mul_up(d0, d0), hp23_mul_up(d1, d1)),
                               hp23_add_up(hp23_mul_up(d2, d2), hp23_mul_up(d3, d3)));
        }
        for (int off = 16; off > 0; off >>= 1) {
            qn2  = hp23_add_up(qn2,  __shfl_down_sync(0xFFFFFFFFu, qn2,  off));
            dqn2 = hp23_add_up(dqn2, __shfl_down_sync(0xFFFFFFFFu, dqn2, off));
        }
        if (lane == 0) {
            const double corr   = __dadd_rd(1.0, -double(HpLightConeV23Config::kDim) * 0x1p-52);
            const double qn_ub  = hp23_sqrt_up(hp23_div_up(qn2, corr));
            const double dqn_ub = has_prev ? hp23_sqrt_up(hp23_div_up(dqn2, corr)) : INFINITY;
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
            else dq_sum = hp23_add_up(dq_sum, double(st.d_dq_norms[h]));
        }
        *st.d_dq_sum = (dq_ok && isfinite(dq_sum)) ? dq_sum : INFINITY;
    }
    __syncthreads();

    const bool can_prev_seed = has_prev && (*st.d_prev_valid_k == width)
                               && (width > 0) && (width <= HpLightConeV23Config::kMaxSeedK);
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
                float sc = hp23_warp_exact_fp32_score(keys + size_t(b) * HpLightConeV23Config::kDim,
                                                      q_heads, st.n_heads, lane);
                if (st.d_bias) sc = __fadd_rn(sc, st.d_bias[b]);   // the biased scale (Tier 2)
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

    constexpr int n_seed_blocks = HpLightConeV23Config::kSeedL1Groups * HpLightConeV23Config::kL1Size;
    if (width > n_seed_blocks) {
        if (tid == 0) *st.d_tau_cutoff = -1.0f;
        return;
    }

    const int n_l1 = (n_bid + HpLightConeV23Config::kL1Size - 1) / HpLightConeV23Config::kL1Size;
    __shared__ float    s_seed_sc[n_seed_blocks];
    __shared__ int32_t  s_seed_ok;
    __shared__ uint32_t s_thresh;
    __shared__ int32_t  s_warp_cnt[8];
    __shared__ int32_t  s_top_g1[HpLightConeV23Config::kSeedL1Groups];
    __shared__ int32_t  s_best_id[8][2];

    float b0_sc = -1.0f, b1_sc = -1.0f;
    int   b0_id = warp,  b1_id = warp + 8;
    for (int g1 = warp; g1 < n_l1; g1 += 8) {
        const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeV23Config::kDim;
        float est = hp23_warp_exact_fp32_score(c1, q_heads, st.n_heads, lane);
        if (st.d_l1_max_bias) est = __fadd_rn(est, st.d_l1_max_bias[g1]);   // the biased scale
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

    if (tid < HpLightConeV23Config::kSeedL1Groups) {
        s_top_g1[tid] = s_best_id[tid >> 1][tid & 1];
    }
    if (tid == 0) s_seed_ok = 1;
    __syncthreads();

    for (int idx = warp; idx < n_seed_blocks; idx += 8) {
        const int g1 = s_top_g1[idx / HpLightConeV23Config::kL1Size];
        const int b  = g1 * HpLightConeV23Config::kL1Size + (idx % HpLightConeV23Config::kL1Size);
        float sc = -1.0f;
        if (b < n_bid) {
            sc = hp23_warp_exact_fp32_score(keys + size_t(b) * HpLightConeV23Config::kDim,
                                            q_heads, st.n_heads, lane);
            if (st.d_bias) sc = __fadd_rn(sc, st.d_bias[b]);   // the biased scale (Tier 2)
            if (!isfinite(sc) && lane == 0) s_seed_ok = 0;
        }
        if (lane == 0) s_seed_sc[idx] = sc;
    }
    __syncthreads();

    if (s_seed_ok == 0) {
        if (tid == 0) *st.d_tau_cutoff = -1.0f;
        return;
    }

    const uint32_t my_key = hp23_float_order_key(s_seed_sc[tid]);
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
        uint32_t b = (s_thresh & 0x80000000u) ? (s_thresh & 0x7FFFFFFFu) : ~s_thresh;
        float tau = __uint_as_float(b);
        *st.d_tau_cutoff = (isfinite(tau) && tau > 0.0f) ? tau : -1.0f;
    }
}

__global__ void hp_v2_3_directional_lightcone_filter_kernel(const float* __restrict__ q_heads,
                                                            const int32_t* __restrict__ step_dev,
                                                            HpDeviceStateV23 st) {
    if (*st.d_use_bypass) return;
    const int n_bid = step_dev[kHp23StepNBid];
    const int n_l1  = (n_bid + HpLightConeV23Config::kL1Size - 1) / HpLightConeV23Config::kL1Size;
    const int g1    = blockIdx.x * blockDim.x + threadIdx.x;
    if (g1 >= n_l1) return;

    const float tau = *st.d_tau_cutoff;
    const bool has_prev = (*st.d_has_prev_q != 0);
    const double kn = st.d_l1_key_norm[g1];
    const double raw_r1 = st.d_l1_res_rad[g1];

    if (!isfinite(kn) || !isfinite(raw_r1) || !(tau > 0.0f) || !isfinite(tau)) {
        st.d_l1_ub_tmp[g1] = INFINITY;
        st.d_l1_prev_ub[g1] = 0.0f;
        if (st.d_failopen_cnt) atomicAdd(st.d_failopen_cnt, 1);
        const int b0 = g1 * HpLightConeV23Config::kL1Size;
        const int b1 = min(n_bid, b0 + HpLightConeV23Config::kL1Size);
        const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
        for (int b = b0; b < b1; ++b) st.d_l0_active_ids[base + (b - b0)] = b;
        return;
    }

    const double eps_curr = hp23_multihead_o1_error(st.n_heads, HpLightConeV23Config::kDim, st.d_q_norms, kn);
    const double eps_prev = has_prev
        ? hp23_multihead_o1_error(st.n_heads, HpLightConeV23Config::kDim, st.d_prev_q_norms, kn)
        : INFINITY;
    const double eps_both = (isfinite(eps_curr) && isfinite(eps_prev)) ? hp23_add_up(eps_curr, eps_prev) : INFINITY;

    const bool prev_ub_valid = has_prev && st.d_l1_prev_ub[g1] >= 0.0f && isfinite(st.d_l1_prev_ub[g1]);
    const double prev_ub_d   = prev_ub_valid ? double(st.d_l1_prev_ub[g1]) : INFINITY;

    // Tier 0: O(1) Zero-Center-Read Isotropic Light-Cone
    double best_ub = INFINITY;
    const double dq_sum = *st.d_dq_sum;
    if (prev_ub_valid && isfinite(dq_sum) && isfinite(eps_both)) {
        const double dt = hp23_add_up(hp23_mul_up(kn, dq_sum), eps_both);
        if (isfinite(dt)) {
            const double ub_iso = hp23_add_up(prev_ub_d, dt);
            if (isfinite(ub_iso)) best_ub = ub_iso;
        }
    }
    if (isfinite(best_ub)) {
        const float ub_iso_f = __double2float_ru(best_ub);
        if (isfinite(ub_iso_f) && ub_iso_f < tau) {
            st.d_l1_ub_tmp[g1]  = ub_iso_f;
            st.d_l1_prev_ub[g1] = ub_iso_f;
            if (st.d_pruned_iso_cnt) atomicAdd(st.d_pruned_iso_cnt, 1);
            return;
        }
    }

    // Tier 1 (Lean v30 Layer 8 Directional Time-Vector) + Tier 2 (Spatial Ball)
    const float* c1 = st.d_l1_center + size_t(g1) * HpLightConeV23Config::kDim;
    const double r1 = hp23_mul_up(raw_r1, double(st.radius_scale));

    bool c1_finite = isfinite(r1);
    double c1_norm2_ub = 0.0;
    for (int d = 0; d < HpLightConeV23Config::kDim && c1_finite; ++d) {
        const float cd = c1[d];
        if (!isfinite(cd)) { c1_finite = false; break; }
        const double cdd = double(cd);
        c1_norm2_ub = hp23_add_up(c1_norm2_ub, hp23_mul_up(cdd, cdd));
    }
    const double corr_d = __dadd_rd(1.0, -double(HpLightConeV23Config::kDim) * 0x1p-52);
    const double c1_norm_ub = c1_finite ? hp23_sqrt_up(hp23_div_up(c1_norm2_ub, corr_d)) : INFINITY;

    double dir_ub = INFINITY;
    if (c1_finite && prev_ub_valid && isfinite(eps_both) && isfinite(c1_norm_ub)) {
        bool dir_ok = true;
        double dir_dq_sum = 0.0;
        for (int h = 0; h < st.n_heads && dir_ok; ++h) {
            if (!isfinite(st.d_dq_norms[h]) || !isfinite(st.d_q_norms[h]) || !isfinite(st.d_prev_q_norms[h])) {
                dir_ok = false; break;
            }
            const float* qh  = q_heads + size_t(h) * HpLightConeV23Config::kDim;
            const float* pqh = st.d_prev_q + size_t(h) * HpLightConeV23Config::kDim;
            double dot_vc = 0.0;
            for (int d = 0; d < HpLightConeV23Config::kDim; ++d) {
                const double vd = double(qh[d]) - double(pqh[d]);
                dot_vc += vd * double(c1[d]);
            }
            // Audit Fix 1: cover catastrophic cancellation in FP64 (q_curr - q_prev) AND dot_vc accumulation!
            const double q_sum_norm = hp23_add_up(double(st.d_q_norms[h]), double(st.d_prev_q_norms[h]));
            const double vc_mag_ub  = hp23_mul_up(q_sum_norm, c1_norm_ub);
            const double fp64_err   = hp23_mul_up(2.0 * double(HpLightConeV23Config::kDim) * 0x1p-52, vc_mag_ub);
            const double geom_term  = hp23_mul_up(double(st.d_dq_norms[h]), r1);
            const double head_drift = hp23_add_up(dot_vc, hp23_add_up(fp64_err, geom_term));
            if (!isfinite(dot_vc) || !isfinite(fp64_err) || !isfinite(head_drift)) {
                dir_ok = false; break;
            }
            if (head_drift > 0.0) {
                dir_dq_sum = hp23_add_up(dir_dq_sum, head_drift);
            }
        }
        if (dir_ok && isfinite(dir_dq_sum)) {
            const double cand = hp23_add_up(hp23_add_up(prev_ub_d, dir_dq_sum), eps_both);
            if (isfinite(cand)) dir_ub = cand;
        }
    }

    if (isfinite(dir_ub)) {
        const float dir_ub_f = __double2float_ru(dir_ub);
        if (isfinite(dir_ub_f) && dir_ub_f < tau) {
            st.d_l1_ub_tmp[g1]  = dir_ub_f;
            st.d_l1_prev_ub[g1] = dir_ub_f;
            if (st.d_pruned_dir_cnt) atomicAdd(st.d_pruned_dir_cnt, 1);
            return;
        }
        best_ub = isfinite(best_ub) ? fmin(best_ub, dir_ub) : dir_ub;
    }

    // Tier 2: Spatial L1 Ball UB
    bool sp_finite = c1_finite;
    double sp_ub = 0.0;
    for (int h = 0; h < st.n_heads && sp_finite; ++h) {
        if (!isfinite(st.d_q_norms[h])) { sp_finite = false; break; }
        const float* qh = q_heads + size_t(h) * HpLightConeV23Config::kDim;
        double dot_s = 0.0;
        for (int d = 0; d < HpLightConeV23Config::kDim; ++d) {
            dot_s += double(qh[d]) * double(c1[d]);
        }
        const double qk_prod  = hp23_mul_up(double(st.d_q_norms[h]), kn);
        const double dot_err  = hp23_add_up(hp23_fp32_ftz_error(qk_prod, 2.0 * HpLightConeV23Config::kDim),
                                            hp23_mul_up(double(HpLightConeV23Config::kDim) * 0x1p-52, qk_prod));
        const double geom_err = hp23_mul_up(double(st.d_q_norms[h]), r1);
        const double uh = hp23_add_up(dot_s, hp23_add_up(dot_err, geom_err));
        if (!isfinite(dot_s) || !isfinite(dot_err) || !isfinite(geom_err) || !isfinite(uh)) {
            sp_finite = false;
            break;
        }
        if (uh > 0.0) sp_ub = hp23_add_up(sp_ub, uh);
    }
    if (sp_finite && isfinite(sp_ub)) {
        const double outer_err = hp23_fp32_ftz_error(sp_ub, double(st.n_heads));
        sp_ub = isfinite(outer_err) ? hp23_add_up(sp_ub, outer_err) : INFINITY;
    } else {
        sp_ub = INFINITY;
    }

    // Tier 1 of the bias[b] alignment: a member of this cluster may add up to max_bias[c]
    // (the largest bias any member carries), so the spatial bound - the only tier computed
    // on the bias-less dot scale - grows by it before the tau comparison and the publish.
    // Without it a block whose bias carries it into the dense top-K could be pruned.
    sp_ub = hp23_add_up(sp_ub, double(st.d_l1_max_bias ? st.d_l1_max_bias[g1] : 0.0f));
    best_ub = (isfinite(best_ub) && isfinite(sp_ub)) ? fmin(best_ub, sp_ub)
                                                     : (isfinite(best_ub) ? best_ub : sp_ub);
    const float ub_f = isfinite(best_ub) ? __double2float_ru(best_ub) : INFINITY;
    st.d_l1_ub_tmp[g1] = ub_f;
    if (!isfinite(ub_f) && st.d_failopen_cnt) atomicAdd(st.d_failopen_cnt, 1);

    if (isfinite(ub_f) && ub_f < tau) {
        st.d_l1_prev_ub[g1] = ub_f;
        if (st.d_pruned_sp_cnt) atomicAdd(st.d_pruned_sp_cnt, 1);
        return;
    }

    st.d_l1_prev_ub[g1] = 0.0f;
    const int b0 = g1 * HpLightConeV23Config::kL1Size;
    const int b1 = min(n_bid, b0 + HpLightConeV23Config::kL1Size);
    const int base = atomicAdd(st.d_l0_active_cnt, b1 - b0);
    for (int b = b0; b < b1; ++b) {
        st.d_l0_active_ids[base + (b - b0)] = b;
    }
}

__global__ void hp_v2_3_exact_score_kernel(const float* __restrict__ keys,
                                           const float* __restrict__ q_heads,
                                           const int32_t* __restrict__ step_dev,
                                           HpDeviceStateV23 st) {
    const int n_bid   = step_dev[kHp23StepNBid];
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval  = bypass ? n_bid : *st.d_l0_active_cnt;

    const int lane          = threadIdx.x & 31;
    const int warp_in_blk   = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int global_warp   = blockIdx.x * warps_per_blk + warp_in_blk;
    const int total_warps   = gridDim.x * warps_per_blk;

    for (int idx = global_warp; idx < n_eval; idx += total_warps) {
        const int b = bypass ? idx : st.d_l0_active_ids[idx];
        float sc = hp23_warp_exact_fp32_score(keys + size_t(b) * HpLightConeV23Config::kDim,
                                              q_heads, st.n_heads, lane);
        if (st.d_bias) sc = __fadd_rn(sc, st.d_bias[b]);   // Tier 2: the dense formula's bias[b]
        if (lane == 0) {
            st.d_scores[idx] = sc;
            if (!bypass) {
                const int g1 = b / HpLightConeV23Config::kL1Size;
                const float sc_ub = isfinite(sc) ? fmaxf(sc, 0.0f) : INFINITY;
                atomicMax(reinterpret_cast<int32_t*>(&st.d_l1_prev_ub[g1]), __float_as_int(sc_ub));
            }
        }
    }

    if (blockIdx.x == 0 && !bypass) {
        __shared__ int32_t s_do_reset;
        if (threadIdx.x == 0) {
            s_do_reset = 0;
            const int n_l1 = (n_bid + HpLightConeV23Config::kL1Size - 1) / HpLightConeV23Config::kL1Size;
            const float tau_now = *st.d_tau_cutoff;
            const bool full_failopen = (n_l1 > 0) &&
                ((st.d_failopen_cnt && *st.d_failopen_cnt >= n_l1) || !(tau_now > 0.0f) || !isfinite(tau_now));
            if (st.d_failopen_streak) {
                if (full_failopen) {
                    const int streak = *st.d_failopen_streak + 1;
                    if (streak >= HpLightConeV23Config::kFailOpenResetThreshold) {
                        *st.d_failopen_streak = 0;
                        s_do_reset = 1;
                    } else {
                        *st.d_failopen_streak = streak;
                    }
                } else {
                    *st.d_failopen_streak = 0;
                }
            }
        }
        __syncthreads();
        const int total_q = st.n_heads * HpLightConeV23Config::kDim;
        if (s_do_reset) {
            for (int i = threadIdx.x; i < total_q; i += blockDim.x) {
                st.d_prev_q[i] = 0.0f;
                st.d_dq[i] = 0.0f;
            }
            if (threadIdx.x < st.n_heads) st.d_prev_q_norms[threadIdx.x] = 0.0f;
            if (threadIdx.x == 0) {
                *st.d_has_prev_q = 0;
                *st.d_prev_valid_k = 0;
                if (st.d_failopen_resets) atomicAdd(st.d_failopen_resets, 1);
            }
        } else {
            for (int i = threadIdx.x; i < total_q; i += blockDim.x) st.d_prev_q[i] = q_heads[i];
            if (threadIdx.x < st.n_heads) st.d_prev_q_norms[threadIdx.x] = st.d_q_norms[threadIdx.x];
            if (threadIdx.x == 0) *st.d_has_prev_q = 1;
        }
    }
}

__device__ void hp23_block_exact_topk(const float* __restrict__ in_scores,
                                      const int32_t* __restrict__ in_ids,
                                      int base_offset,
                                      int n,
                                      int k_want,
                                      float* __restrict__ out_scores,
                                      int32_t* __restrict__ out_ids,
                                      int32_t* __restrict__ out_cnt_global) {
    if (n <= 0 || k_want <= 0) return;
    const int k    = min(k_want, n);
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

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

    if (n <= k) {
        for (int i = tid; i < n; i += blockDim.x) {
            const int dst = s_out_base + i;
            if (out_scores) out_scores[dst] = in_scores[base_offset + i];
            out_ids[dst] = in_ids ? in_ids[base_offset + i] : (base_offset + i);
        }
        return;
    }

    const bool use_reg = (n <= 1024);
    float    r_sc[4];
    uint32_t r_key[4];
    int32_t  r_bid[4];
    int      r_cnt = 0;
    if (use_reg) {
        for (int i = tid; i < n; i += blockDim.x) {
            const float sc = in_scores[base_offset + i];
            r_sc[r_cnt]  = sc;
            r_key[r_cnt] = hp23_float_order_key(sc);
            r_bid[r_cnt] = in_ids ? in_ids[base_offset + i] : (base_offset + i);
            ++r_cnt;
        }
    }

    if (tid == 0) s_thresh = 0u;
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = s_thresh | (1u << bit);
        int local_cnt = 0;
        if (use_reg) {
            for (int r = 0; r < r_cnt; ++r) local_cnt += (r_key[r] >= cand);
        } else {
            for (int i = tid; i < n; i += blockDim.x) {
                local_cnt += (hp23_float_order_key(in_scores[base_offset + i]) >= cand);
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
            if (hp23_float_order_key(sc) > s_thresh) {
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
                if (hp23_float_order_key(in_scores[base_offset + i]) == s_thresh) {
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
            if (hp23_float_order_key(sc) == s_thresh) {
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

__global__ void hp_v2_3_topk_stage1_kernel(const int32_t* __restrict__ step_dev, HpDeviceStateV23 st) {
    const int n_bid   = step_dev[kHp23StepNBid];
    const int width   = min(step_dev[kHp23StepBlockWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_eval  = bypass ? n_bid : *st.d_l0_active_cnt;
    if (width <= 0 || n_eval <= 0) return;

    const int chunk_sz = (n_eval + gridDim.x - 1) / gridDim.x;
    const int start    = blockIdx.x * chunk_sz;
    if (start >= n_eval) return;
    const int chunk_n  = min(chunk_sz, n_eval - start);

    hp23_block_exact_topk(st.d_scores,
                          bypass ? nullptr : st.d_l0_active_ids,
                          start, chunk_n, width,
                          st.d_topk_cand_scores, st.d_topk_cand_ids, st.d_topk_cand_cnt);
}

__global__ void hp_v2_3_topk_stage2_kernel(const int32_t* __restrict__ step_dev, HpDeviceStateV23 st) {
    if (blockIdx.x != 0) return;
    const int n_bid   = step_dev[kHp23StepNBid];
    const int width   = min(step_dev[kHp23StepBlockWidth], n_bid);
    const bool bypass = (*st.d_use_bypass != 0);
    const int n_cand  = *st.d_topk_cand_cnt;
    if (width <= 0 || n_cand <= 0) {
        if (threadIdx.x == 0) *st.d_prev_valid_k = 0;
        return;
    }

    hp23_block_exact_topk(st.d_topk_cand_scores, st.d_topk_cand_ids,
                          0, n_cand, width,
                          nullptr, st.d_out_ids, nullptr);
    __syncthreads();

    if (!bypass && n_cand >= width && width <= HpLightConeV23Config::kMaxSeedK) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            st.d_prev_topk_ids[i] = st.d_out_ids[i];
        }
        if (threadIdx.x == 0) *st.d_prev_valid_k = width;
    } else if (threadIdx.x == 0) {
        *st.d_prev_valid_k = 0;
    }
}

// Audit Fix 2: explicit token_width vs block_width in qsa_select.cu expansion adapter
__global__ void hp_v2_3_expand_block_to_token_ids_kernel(const int32_t* __restrict__ step_dev,
                                                         int token_width,
                                                         const int32_t* __restrict__ block_ids,
                                                         int32_t* __restrict__ token_ids_out) {
    if (blockIdx.x != 0) return;
    constexpr int R = 4;
    const int n_kv        = step_dev[kHp23StepNKv];
    const int n_bid       = step_dev[kHp23StepNBid];
    const int block_width = step_dev[kHp23StepBlockWidth];
    if (n_kv <= token_width) {
        for (int t = threadIdx.x; t < n_kv; t += blockDim.x) token_ids_out[t] = t;
        return;
    }
    const int tail = n_kv - n_bid * R;
    if (threadIdx.x < tail && threadIdx.x < token_width) {
        token_ids_out[threadIdx.x] = n_bid * R + threadIdx.x;
    }
    for (int i = threadIdx.x; i < block_width * R; i += blockDim.x) {
        const int pos = tail + i;
        if (pos < token_width) {
            const int b = block_ids[i / R];
            token_ids_out[pos] = b * R + (i % R);
        }
    }
}

inline void launch_lightcone_qsa_decode_v2_3(const float* d_keys, const float* d_q_heads,
                                             const int32_t* d_step_dev, const HpDeviceStateV23& st,
                                             cudaStream_t stream) {
    hp_v2_3_seed_threshold_kernel<<<1, 256, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    const int grid_l1 = (st.max_l1 + 127) / 128;
    hp_v2_3_directional_lightcone_filter_kernel<<<grid_l1, 128, 0, stream>>>(d_q_heads, d_step_dev, st);
    hp_v2_3_exact_score_kernel<<<HpLightConeV23Config::kExactScoreGrid, 128, 0, stream>>>(d_keys, d_q_heads, d_step_dev, st);
    hp_v2_3_topk_stage1_kernel<<<HpLightConeV23Config::kTopKChunks, 256, 0, stream>>>(d_step_dev, st);
    hp_v2_3_topk_stage2_kernel<<<1, 256, 0, stream>>>(d_step_dev, st);
}

} // namespace strata::kernels
