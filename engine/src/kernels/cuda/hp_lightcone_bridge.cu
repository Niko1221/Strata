// src/kernels/cuda/hp_lightcone_bridge.cu - the host bridge between the QSA step decode and
// the light-cone v2.3 exact sparse selection (see hp_lightcone_bridge.hpp for the contract).
// The per-step orchestration mirrors the reference bench's run_part_a sequence exactly:
// state ensure -> launch_lightcone_qsa_decode_v2_3 -> the ids are on the device.
#include "strata/kernels/hp_lightcone_bridge.hpp"
#include "strata/kernels/hp_control.hpp"
#include "strata/kernels/hp_lightcone_qsa_decode_v23.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels {
// Allow the three partial-tail cells in a 2051-cell selection. The temporal
// seed has a separate limit of 512, even in this static-key benchmark.
constexpr int kHpCandidateBlocks = HpLightConeV23Config::kMaxSeedK + 1;

namespace {

constexpr float kBridgeAlpha = 1.0f;  // the Lean v30 exact setting (the Pareto alphas are the bench's business)

struct HpBridgeState {
    HpDeviceStateV23 st{};
    int max_blocks = 0;      // what the device state was sized for
    float radius_scale = 1.0f;
    // the host-side L1 metadata scratch (rebuilt on the growth)
    int32_t* d_step_bridge = nullptr;  // [4] the adapted step for the light-cone kernels
    std::vector<float> l1_center, l1_max_bias;
    std::vector<double> l1_res_rad, l1_key_norm;
};

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("hp_lightcone: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

// The bench's build_l1_metadata, ported verbatim (the host-side L1 centers/radii/norms
// from the per-block pooled keys; the FP64 division is the v2.1 Tail-7 fix).
void build_l1_metadata(const float* keys, int n_bid, std::vector<float>& l1_center,
                       std::vector<double>& l1_res_rad, std::vector<double>& l1_key_norm,
                       const float* bias, std::vector<float>& l1_max_bias) {
    constexpr int D = HpLightConeV23Config::kDim;
    constexpr int L1 = HpLightConeV23Config::kL1Size;
    const int n_l1 = (n_bid + L1 - 1) / L1;
    l1_center.assign(size_t(n_l1) * D, 0.0f);
    l1_res_rad.assign(n_l1, 0.0);
    l1_key_norm.assign(n_l1, 0.0);
    l1_max_bias.assign(n_l1, 0.0f);
    for (int g1 = 0; g1 < n_l1; ++g1) {
        const int b0 = g1 * L1;
        const int b1 = std::min(n_bid, b0 + L1);
        const int cnt = b1 - b0;
        for (int d = 0; d < D; ++d) {
            double s = 0.0;
            for (int b = b0; b < b1; ++b) s += double(keys[size_t(b) * D + d]);
            l1_center[size_t(g1) * D + d] = float(s / double(cnt));
        }
        double max_r2 = 0.0, max_k2 = 0.0, max_bias_c = 0.0;
        for (int b = b0; b < b1; ++b) {
            double r2 = 0.0, k2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double kd = double(keys[size_t(b) * D + d]);
                const double cd = double(l1_center[size_t(g1) * D + d]);
                const double diff = kd - cd;
                r2 += diff * diff;
                k2 += kd * kd;
            }
            max_r2 = std::max(max_r2, r2);
            max_k2 = std::max(max_k2, k2);
            if (bias) max_bias_c = std::max(max_bias_c, double(bias[b]));
        }
    l1_res_rad[g1] = std::sqrt(max_r2) * 1.0001 + 1e-6;
    l1_key_norm[g1] = std::sqrt(max_k2);
    l1_max_bias[g1] = float(max_bias_c);
}
}

}  // namespace

bool hp_lightcone_eligible(const QsaShapes& s) {
    return s.idx_n_head == 4 && s.idx_dim == 128 && s.idx_block == 4;
}

bool hp_lightcone_state_ensure(void** statep, const float* idx_pooled, int64_t max_blocks,
                               const float* bias, float radius_scale, cudaStream_t stream,
                               std::string& err) {
    (void) stream;
    auto* st = static_cast<HpBridgeState*>(*statep);
    if (st && st->max_blocks >= max_blocks && st->radius_scale == radius_scale) return true;

    hp_lightcone_state_free(statep);
    st = new HpBridgeState();
    st->max_blocks = int(max_blocks);
    st->radius_scale = radius_scale;
    st->st.max_blocks = int(max_blocks);
    st->st.max_l1 = (int(max_blocks) + HpLightConeV23Config::kL1Size - 1) / HpLightConeV23Config::kL1Size;
    st->st.n_heads = 4;                  // the Lean v30 model: four 128-dim query heads
    st->st.radius_scale = radius_scale;
    st->st.vram_crossover_blocks = 0;    // the gate means the caller wants the light-cone
    st->st.pcie_offload_mode = 0;
    st->st.d_bias = bias;              // borrowed; may be null (the no-bias behaviour)

    const auto& cfg = HpLightConeV23Config{};
    const size_t mb = size_t(max_blocks), ml1 = size_t(st->st.max_l1);
    if (!cuda_ok(cudaMalloc(&st->st.d_l1_center, ml1 * cfg.kDim * sizeof(float)), "l1_center", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l1_res_rad, ml1 * sizeof(double)), "l1_res_rad", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l1_key_norm, ml1 * sizeof(double)), "l1_key_norm", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l1_prev_ub, ml1 * sizeof(float)), "l1_prev_ub", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l1_ub_tmp, ml1 * sizeof(float)), "l1_ub_tmp", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_prev_q, cfg.kMaxHeads * cfg.kDim * sizeof(float)), "prev_q", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_dq, cfg.kMaxHeads * cfg.kDim * sizeof(float)), "dq", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_has_prev_q, sizeof(int32_t)), "has_prev_q", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_q_norms, cfg.kMaxHeads * sizeof(float)), "q_norms", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_dq_norms, cfg.kMaxHeads * sizeof(float)), "dq_norms", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_prev_q_norms, cfg.kMaxHeads * sizeof(float)), "prev_q_norms", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_dq_sum, sizeof(double)), "dq_sum", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_prev_topk_ids, cfg.kMaxSeedK * sizeof(int32_t)), "prev_topk_ids", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_prev_valid_k, sizeof(int32_t)), "prev_valid_k", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l0_active_ids, mb * sizeof(int32_t)), "l0_active_ids", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l0_active_cnt, sizeof(int32_t)), "l0_active_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_use_bypass, sizeof(int32_t)), "use_bypass", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_tau_cutoff, sizeof(float)), "tau_cutoff", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_pruned_iso_cnt, sizeof(int32_t)), "pruned_iso_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_pruned_dir_cnt, sizeof(int32_t)), "pruned_dir_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_pruned_sp_cnt, sizeof(int32_t)), "pruned_sp_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_failopen_cnt, sizeof(int32_t)), "failopen_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_failopen_streak, sizeof(int32_t)), "failopen_streak", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_failopen_resets, sizeof(int32_t)), "failopen_resets", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_topk_cand_scores, size_t(cfg.kTopKChunks) * kHpCandidateBlocks * sizeof(float)), "topk_cand_scores", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_topk_cand_ids, size_t(cfg.kTopKChunks) * kHpCandidateBlocks * sizeof(int32_t)), "topk_cand_ids", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_topk_cand_cnt, sizeof(int32_t)), "topk_cand_cnt", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_scores, mb * sizeof(float)), "scores", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_out_ids, mb * sizeof(int32_t)), "out_ids", err) ||
        !cuda_ok(cudaMalloc(&st->st.d_l1_max_bias, ml1 * sizeof(float)), "l1_max_bias", err) ||
        !cuda_ok(cudaMalloc(&st->d_step_bridge, 4 * sizeof(int32_t)), "step_bridge", err)) {
        hp_lightcone_state_free(statep);
        *statep = st;  // the caller frees via hp_lightcone_state_free
        return false;
    }
    cudaMemset(st->st.d_has_prev_q, 0, sizeof(int32_t));
    cudaMemset(st->st.d_prev_valid_k, 0, sizeof(int32_t));
    cudaMemset(st->st.d_failopen_cnt, 0, sizeof(int32_t));
    cudaMemset(st->st.d_failopen_streak, 0, sizeof(int32_t));
    cudaMemset(st->st.d_failopen_resets, 0, sizeof(int32_t));

    // (Re)build the L1 metadata from the engine's pooled keys: D2H the pooled block
    // vectors (amortised - the pool grows per page, not per step), the host compute
    // (the bench's build_l1_metadata port), H2D back.
    std::vector<float> keys(mb * cfg.kDim);
    if (!cuda_ok(cudaMemcpy(keys.data(), idx_pooled, keys.size() * sizeof(float),
                            cudaMemcpyDeviceToHost), "pooled D2H", err)) {
        hp_lightcone_state_free(statep);
        *statep = st;
        return false;
    }
    std::vector<float> bias_host;
    const float* bias_h = nullptr;
    if (bias) {
        bias_host.assign(mb, 0.0f);
        if (!cuda_ok(cudaMemcpy(bias_host.data(), bias, bias_host.size() * sizeof(float),
                                cudaMemcpyDeviceToHost), "bias D2H", err)) {
            hp_lightcone_state_free(statep);
            *statep = st;
            return false;
        }
        bias_h = bias_host.data();
    }
    build_l1_metadata(keys.data(), int(max_blocks), st->l1_center, st->l1_res_rad, st->l1_key_norm,
                      bias_h, st->l1_max_bias);
    if (!cuda_ok(cudaMemcpy(st->st.d_l1_center, st->l1_center.data(), st->l1_center.size() * sizeof(float),
                            cudaMemcpyHostToDevice), "l1_center H2D", err) ||
        !cuda_ok(cudaMemcpy(st->st.d_l1_res_rad, st->l1_res_rad.data(), st->l1_res_rad.size() * sizeof(double),
                            cudaMemcpyHostToDevice), "l1_res_rad H2D", err) ||
        !cuda_ok(cudaMemcpy(st->st.d_l1_key_norm, st->l1_key_norm.data(), st->l1_key_norm.size() * sizeof(double),
                            cudaMemcpyHostToDevice), "l1_key_norm H2D", err) ||
        !cuda_ok(cudaMemcpy(st->st.d_l1_max_bias, st->l1_max_bias.data(), st->l1_max_bias.size() * sizeof(float),
                            cudaMemcpyHostToDevice), "l1_max_bias H2D", err)) {
        hp_lightcone_state_free(statep);
        *statep = st;
        return false;
    }
    *statep = st;
    return true;
}

namespace {

// The engine's step is [pos, n_kv, n_bid, width_tokens]; the light-cone's kernels read
// [_, _, n_bid, BLOCK width].  One tiny kernel adapts the two on-device (zero sync): the
// block width is ceil(width_tokens / R), and the stage-2 min(n_bid) guard does the rest.
__global__ void hp_bridge_step_adapt_kernel(const int32_t* __restrict__ engine_step,
                                            int32_t* __restrict__ bridge_step) {
    constexpr int R = 4;
    bridge_step[0] = engine_step[0];
    bridge_step[1] = engine_step[1];
    bridge_step[2] = engine_step[2];
    const int width_tokens = engine_step[3];
    bridge_step[3] = min(kHpCandidateBlocks, (width_tokens + R - 1) / R);
}

}  // namespace

bool hp_lightcone_select(void* statep, const float* idx_pooled, const float* q_idx,
                         const int32_t* step, int32_t* ids_out, int64_t cap,
                         cudaStream_t stream, std::string& err) {
    auto* st = static_cast<HpBridgeState*>(statep);
    if (!st) {
        err = "hp_lightcone: the state is not initialised";
        return false;
    }
    if (!hp_legacy_width_fits(cap, kHpCandidateBlocks)) {
        err = "hp_lightcone: cell width exceeds the legacy per-chunk allocation";
        return false;
    }
    // The engine's `pooled` buffer IS the light-cone's keys (fp32 [n_bid, 128], device).
    // The step adapter runs on-device (zero D2H sync), then the light-cone pipeline, then
    // the block-id -> token-id expansion writes the caller's ids_out (the topk_512_step
    // contract: `cap` ascending token ids).  The selection is the block-granularity
    // SUPERSET of the token top-K - the Lean v30 soundness guarantee, not id-for-id.
    hp_bridge_step_adapt_kernel<<<1, 1, 0, stream>>>(step, st->d_step_bridge);
    launch_lightcone_qsa_decode_v2_3(idx_pooled, q_idx, st->d_step_bridge, st->st, stream);
    if (!cuda_ok(cudaGetLastError(), "launch_lightcone_qsa_decode_v2_3", err)) return false;
    hp_v2_3_expand_block_to_token_ids_kernel<<<1, 256, 0, stream>>>(
        st->d_step_bridge, int(cap), st->st.d_out_ids, ids_out);
    if (!cuda_ok(cudaGetLastError(), "expand_block_to_token_ids", err)) return false;
    return true;
}

void hp_lightcone_state_free(void** statep) {
    if (!statep || !*statep) return;
    auto* st = static_cast<HpBridgeState*>(*statep);
    auto rel = [](void* p) { if (p) { cudaFree(p); } };
    rel(st->st.d_l1_center); rel(st->st.d_l1_res_rad); rel(st->st.d_l1_key_norm);
    rel(st->st.d_l1_prev_ub); rel(st->st.d_l1_ub_tmp);
    rel(st->st.d_prev_q); rel(st->st.d_dq); rel(st->st.d_has_prev_q);
    rel(st->st.d_q_norms); rel(st->st.d_dq_norms); rel(st->st.d_prev_q_norms); rel(st->st.d_dq_sum);
    rel(st->st.d_prev_topk_ids); rel(st->st.d_prev_valid_k);
    rel(st->st.d_l0_active_ids); rel(st->st.d_l0_active_cnt); rel(st->st.d_use_bypass);
    rel(st->st.d_tau_cutoff);
    rel(st->st.d_pruned_iso_cnt); rel(st->st.d_pruned_dir_cnt); rel(st->st.d_pruned_sp_cnt);
    rel(st->st.d_failopen_cnt); rel(st->st.d_failopen_streak); rel(st->st.d_failopen_resets);
    rel(st->st.d_topk_cand_scores); rel(st->st.d_topk_cand_ids); rel(st->st.d_topk_cand_cnt);
    rel(st->st.d_scores); rel(st->st.d_out_ids); rel(st->st.d_l1_max_bias); rel(st->d_step_bridge);
    delete st;
    *statep = nullptr;
}

}  // namespace strata::kernels
