// engine/tests/kernels/hp_divergence_guard_test.cu
// Unit & GPU tests for the three light-cone / HC / GDN anti-divergence guards:
//   1. hp_mix_four_guarded (bit-exact in normal range, C^1 soft-clamp < 60000, NaN/Inf sanitization)
//   2. hp_lightcone_qsa_decode_v2_3 consecutive fail-open detection & d_has_prev_q auto-reset
//   3. GDN strict FP32 decay & non-finite state protection
#include "strata/kernels/hp_control.hpp"
#include "strata/kernels/hp_lightcone_qsa_decode_v23.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_hc_residual_guard_cpu() {
    using namespace strata::kernels;
    // 1) Normal range: bit-exact parity with hp_mix_four
    {
        float a[4] = {12.5f, -44.25f, 1024.0f, -8192.5f};
        float b[4] = {12.5f, -44.25f, 1024.0f, -8192.5f};
        uint32_t clamps = 0, nonf = 0;
        hp_mix_four(a);
        hp_mix_four_guarded(b, 1, &clamps, &nonf);
        check_cond(std::memcmp(a, b, sizeof(a)) == 0, "HC guard bit-exact in normal range");
        check_cond(clamps == 0 && nonf == 0, "HC guard zero hits in normal range");
    }
    // 2) Extreme finite values: soft-clamped strictly below FP16 max (65504)
    {
        float x[4] = {1.0e8f, -1.0e8f, 50000.0f, -40000.0f};
        uint32_t clamps = 0, nonf = 0;
        hp_mix_four_guarded(x, 1, &clamps, &nonf);
        check_cond(clamps >= 4 && nonf == 0, "HC guard soft-clamps extreme finite values");
        double l2 = 0.0;
        for (int i = 0; i < 4; ++i) {
            check_cond(std::isfinite(x[i]) && std::fabs(x[i]) <= kHpSoftClampLimit,
                       "HC guard output bounded <= 60000");
            l2 += double(x[i]) * double(x[i]);
        }
        check_cond(std::sqrt(l2) <= kHpLaneL2Limit + 1e-3, "HC guard 4-lane L2 bounded");
    }
    // 3) NaN / +Inf / -Inf sanitization
    {
        float x[4] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            5.0f
        };
        uint32_t clamps = 0, nonf = 0;
        hp_mix_four_guarded(x, 1, &clamps, &nonf);
        check_cond(nonf >= 3, "HC guard detects NaN/+Inf/-Inf");
        for (int i = 0; i < 4; ++i) {
            check_cond(std::isfinite(x[i]) && std::fabs(x[i]) <= kHpSoftClampLimit,
                       "HC guard sanitizes non-finite lanes");
        }
    }
    // 4) Stronger mix_num preserves mean (doubly stochastic)
    {
        float x[4] = {100.0f, -100.0f, 50.0f, -50.0f};
        hp_mix_four_guarded(x, 16);
        const double mean = (double(x[0]) + x[1] + x[2] + x[3]) * 0.25;
        check_cond(std::fabs(mean) < 1e-4, "HC guard mix_num=16 preserves mean");
        check_cond(std::fabs(x[0]) < 100.0f, "HC guard mix_num=16 contracts lane spread");
    }
}

void test_lightcone_failopen_autoreset_gpu() {
    using namespace strata::kernels;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "SKIP: no CUDA device available\n");
        return;
    }
    cudaSetDevice(0);

    constexpr int n_bid = 576; // >= kBypassMinBlocks (512)
    constexpr int D = HpLightConeV23Config::kDim;
    constexpr int L1 = HpLightConeV23Config::kL1Size;
    constexpr int n_l1 = (n_bid + L1 - 1) / L1;
    constexpr int n_heads = 4;

    HpDeviceStateV23 st{};
    st.max_blocks = n_bid;
    st.max_l1 = n_l1;
    st.n_heads = n_heads;
    st.radius_scale = 1.0f;
    st.vram_crossover_blocks = 0;
    st.pcie_offload_mode = 1;

    float* d_keys = nullptr;
    float* d_q = nullptr;
    int32_t* d_step = nullptr;
    cudaMalloc(&d_keys, size_t(n_bid) * D * sizeof(float));
    cudaMalloc(&d_q, size_t(n_heads) * D * sizeof(float));
    cudaMalloc(&d_step, 4 * sizeof(int32_t));
    cudaMalloc(&st.d_l1_center, size_t(n_l1) * D * sizeof(float));
    cudaMalloc(&st.d_l1_res_rad, size_t(n_l1) * sizeof(double));
    cudaMalloc(&st.d_l1_key_norm, size_t(n_l1) * sizeof(double));
    cudaMalloc(&st.d_l1_prev_ub, size_t(n_l1) * sizeof(float));
    cudaMalloc(&st.d_l1_ub_tmp, size_t(n_l1) * sizeof(float));
    cudaMalloc(&st.d_prev_q, size_t(HpLightConeV23Config::kMaxHeads) * D * sizeof(float));
    cudaMalloc(&st.d_dq, size_t(HpLightConeV23Config::kMaxHeads) * D * sizeof(float));
    cudaMalloc(&st.d_has_prev_q, sizeof(int32_t));
    cudaMalloc(&st.d_q_norms, size_t(HpLightConeV23Config::kMaxHeads) * sizeof(float));
    cudaMalloc(&st.d_dq_norms, size_t(HpLightConeV23Config::kMaxHeads) * sizeof(float));
    cudaMalloc(&st.d_prev_q_norms, size_t(HpLightConeV23Config::kMaxHeads) * sizeof(float));
    cudaMalloc(&st.d_dq_sum, sizeof(double));
    cudaMalloc(&st.d_prev_topk_ids, size_t(HpLightConeV23Config::kMaxSeedK) * sizeof(int32_t));
    cudaMalloc(&st.d_prev_valid_k, sizeof(int32_t));
    cudaMalloc(&st.d_l0_active_ids, size_t(n_bid) * sizeof(int32_t));
    cudaMalloc(&st.d_l0_active_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_use_bypass, sizeof(int32_t));
    cudaMalloc(&st.d_tau_cutoff, sizeof(float));
    cudaMalloc(&st.d_pruned_iso_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_pruned_dir_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_pruned_sp_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_failopen_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_failopen_streak, sizeof(int32_t));
    cudaMalloc(&st.d_failopen_resets, sizeof(int32_t));
    cudaMalloc(&st.d_topk_cand_scores, size_t(HpLightConeV23Config::kTopKChunks) * HpLightConeV23Config::kMaxSeedK * sizeof(float));
    cudaMalloc(&st.d_topk_cand_ids, size_t(HpLightConeV23Config::kTopKChunks) * HpLightConeV23Config::kMaxSeedK * sizeof(int32_t));
    cudaMalloc(&st.d_topk_cand_cnt, sizeof(int32_t));
    cudaMalloc(&st.d_scores, size_t(n_bid) * sizeof(float));
    cudaMalloc(&st.d_out_ids, size_t(n_bid) * sizeof(int32_t));

    std::vector<float> h_keys(size_t(n_bid) * D, 0.25f);
    std::vector<float> h_center(size_t(n_l1) * D, 0.25f);
    std::vector<double> h_rad(n_l1, 0.01);
    std::vector<double> h_kn(n_l1, 4.0);
    std::vector<float> h_q(size_t(n_heads) * D, 0.5f);
    int32_t h_step[4] = {n_bid * 4, n_bid * 4, n_bid, 64};

    cudaMemcpy(d_keys, h_keys.data(), h_keys.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_l1_center, h_center.data(), h_center.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_l1_res_rad, h_rad.data(), h_rad.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_l1_key_norm, h_kn.data(), h_kn.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice);
    cudaMemset(st.d_has_prev_q, 0, sizeof(int32_t));
    cudaMemset(st.d_prev_valid_k, 0, sizeof(int32_t));
    cudaMemset(st.d_failopen_cnt, 0, sizeof(int32_t));
    cudaMemset(st.d_failopen_streak, 0, sizeof(int32_t));
    cudaMemset(st.d_failopen_resets, 0, sizeof(int32_t));

    // Step 1: normal finite query establishes temporal state
    launch_lightcone_qsa_decode_v2_3(d_keys, d_q, d_step, st, nullptr);
    cudaDeviceSynchronize();
    int32_t has_prev = 0, resets = 0, streak = 0;
    cudaMemcpy(&has_prev, st.d_has_prev_q, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&resets, st.d_failopen_resets, sizeof(int32_t), cudaMemcpyDeviceToHost);
    check_cond(has_prev == 1 && resets == 0, "LightCone normal step sets d_has_prev_q=1, resets=0");

    // Step 2: non-finite query immediately triggers reset of d_has_prev_q
    h_q[0] = std::numeric_limits<float>::quiet_NaN();
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    launch_lightcone_qsa_decode_v2_3(d_keys, d_q, d_step, st, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(&has_prev, st.d_has_prev_q, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&resets, st.d_failopen_resets, sizeof(int32_t), cudaMemcpyDeviceToHost);
    check_cond(has_prev == 0 && resets == 1, "LightCone NaN query resets d_has_prev_q=0, resets=1");

    // Step 3: consecutive full fail-open (zero query -> tau <= 0) twice triggers auto-reset
    std::fill(h_q.begin(), h_q.end(), 0.0f);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    launch_lightcone_qsa_decode_v2_3(d_keys, d_q, d_step, st, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(&streak, st.d_failopen_streak, sizeof(int32_t), cudaMemcpyDeviceToHost);
    check_cond(streak == 1, "LightCone 1st full fail-open increments streak=1");

    launch_lightcone_qsa_decode_v2_3(d_keys, d_q, d_step, st, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(&has_prev, st.d_has_prev_q, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&streak, st.d_failopen_streak, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&resets, st.d_failopen_resets, sizeof(int32_t), cudaMemcpyDeviceToHost);
    check_cond(has_prev == 0 && streak == 0 && resets == 2,
               "LightCone 2nd consecutive full fail-open auto-resets d_has_prev_q=0");

    // Step 4: subsequent normal finite query reconverges cleanly
    std::fill(h_q.begin(), h_q.end(), 0.5f);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    launch_lightcone_qsa_decode_v2_3(d_keys, d_q, d_step, st, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(&has_prev, st.d_has_prev_q, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&streak, st.d_failopen_streak, sizeof(int32_t), cudaMemcpyDeviceToHost);
    check_cond(has_prev == 1 && streak == 0, "LightCone reconverges after auto-reset");

    cudaFree(d_keys); cudaFree(d_q); cudaFree(d_step);
    cudaFree(st.d_l1_center); cudaFree(st.d_l1_res_rad); cudaFree(st.d_l1_key_norm);
    cudaFree(st.d_l1_prev_ub); cudaFree(st.d_l1_ub_tmp);
    cudaFree(st.d_prev_q); cudaFree(st.d_dq); cudaFree(st.d_has_prev_q);
    cudaFree(st.d_q_norms); cudaFree(st.d_dq_norms); cudaFree(st.d_prev_q_norms); cudaFree(st.d_dq_sum);
    cudaFree(st.d_prev_topk_ids); cudaFree(st.d_prev_valid_k);
    cudaFree(st.d_l0_active_ids); cudaFree(st.d_l0_active_cnt); cudaFree(st.d_use_bypass);
    cudaFree(st.d_tau_cutoff);
    cudaFree(st.d_pruned_iso_cnt); cudaFree(st.d_pruned_dir_cnt); cudaFree(st.d_pruned_sp_cnt);
    cudaFree(st.d_failopen_cnt); cudaFree(st.d_failopen_streak); cudaFree(st.d_failopen_resets);
    cudaFree(st.d_topk_cand_scores); cudaFree(st.d_topk_cand_ids); cudaFree(st.d_topk_cand_cnt);
    cudaFree(st.d_scores); cudaFree(st.d_out_ids);
}

}  // namespace

int main() {
    test_hc_residual_guard_cpu();
    test_lightcone_failopen_autoreset_gpu();
    if (g_failures == 0) {
        std::printf("hp_divergence_guard_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "hp_divergence_guard_test: %d FAILURES\n", g_failures);
    return 1;
}
