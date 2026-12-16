// engine/src/kernels/echoroute_parity.cu - GPU parity test for STRATA_ECHOROUTE (echoroute.cu) against the serial CPU
// reference across both NE=512 K=10 and NE=256 K=8 shapes, degenerate rows (#5655), and speculative commit rollback.
// Run: echoroute_parity   (ctest: echoroute_parity; GPU, synthetic, no model; SKIP_RETURN_CODE 77 without a card)
#include "strata/kernels/echoroute.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;

namespace {

int g_checks = 0;
int g_fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void run_shape(int kE, int kK, const EchoRouteConfig& cfg, const std::string& tag) {
    constexpr int kT = 8;
    constexpr int kKeep = 4;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    std::mt19937 rng(777 + kE * 13 + (cfg.res_gate ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 2.0f);

    std::vector<int32_t> h_res((size_t) kE);
    for (int e = 0; e < kE; ++e) h_res[(size_t) e] = (e % 3 == 0) ? e : -1;

    // Build an 8-row window mixing normal rows, partial NaN, all-NaN, -Inf, +Inf, and ties.
    std::vector<float> h_logits((size_t) kT * (size_t) kE);
    for (int t = 0; t < kT; ++t) {
        float* row = h_logits.data() + (size_t) t * (size_t) kE;
        for (int e = 0; e < kE; ++e) row[e] = nd(rng);
        if (t == 1) row[5] = nan;                        // 1 NaN among finite (rankable)
        if (t == 2) std::fill(row, row + kE, nan);       // all NaN (unrankable -> keep router row & state)
        if (t == 3) row[17] = inf;                       // +Inf (unrankable)
        if (t == 5) std::fill(row, row + kE, -inf);      // all -Inf (unrankable)
        if (t == 6) {
            for (int e = 0; e < kE; ++e) row[e] = (float) (e % 5);   // tie groups
        }
    }

    std::vector<int32_t> init_ids((size_t) kT * (size_t) kK);
    std::vector<float> init_w((size_t) kT * (size_t) kK);
    for (int t = 0; t < kT; ++t) {
        for (int r = 0; r < kK; ++r) {
            init_ids[(size_t) t * (size_t) kK + (size_t) r] = kE - 1 - r - (t % 5);
            init_w[(size_t) t * (size_t) kK + (size_t) r] = 1.0f / (float) kK;
        }
    }

    // CPU reference
    std::vector<float> cpu_state((size_t) kE, 0.0f);
    std::vector<float> cpu_hist((size_t) kT * (size_t) kE, 0.0f);
    std::vector<int32_t> cpu_ids = init_ids;
    std::vector<float> cpu_w = init_w;
    echoroute_cpu_window(h_logits.data(), h_res.data(), cpu_state.data(), cpu_hist.data(),
                         cpu_ids.data(), cpu_w.data(), kT, kE, kK, cfg);

    // GPU run
    float* d_logits = nullptr;
    int32_t* d_res = nullptr;
    float* d_state = nullptr;
    float* d_hist = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    int32_t* d_commit = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "malloc logits");
    ck(cudaMalloc(&d_res, h_res.size() * sizeof(int32_t)), "malloc res");
    ck(cudaMalloc(&d_state, (size_t) kE * sizeof(float)), "malloc state");
    ck(cudaMalloc(&d_hist, (size_t) kT * (size_t) kE * sizeof(float)), "malloc hist");
    ck(cudaMalloc(&d_ids, init_ids.size() * sizeof(int32_t)), "malloc ids");
    ck(cudaMalloc(&d_w, init_w.size() * sizeof(float)), "malloc w");
    ck(cudaMalloc(&d_commit, 2 * sizeof(int32_t)), "malloc commit");

    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d logits");
    ck(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d res");
    ck(cudaMemcpy(d_ids, init_ids.data(), init_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
    ck(cudaMemcpy(d_w, init_w.data(), init_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w");

    echoroute_reset(d_state, 1, kE, nullptr);
    echoroute_window(d_logits, d_res, d_state, d_hist, d_ids, d_w, kT, kE, kK, cfg, nullptr);
    ck(cudaGetLastError(), "window launch");
    ck(cudaDeviceSynchronize(), "window sync");

    std::vector<int32_t> gpu_ids(init_ids.size());
    std::vector<float> gpu_w(init_w.size());
    std::vector<float> gpu_state((size_t) kE);
    ck(cudaMemcpy(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ids");
    ck(cudaMemcpy(gpu_w.data(), d_w, gpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h w");
    ck(cudaMemcpy(gpu_state.data(), d_state, gpu_state.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h state");

    bool ids_ok = (gpu_ids == cpu_ids);
    float max_w_err = 0.0f;
    for (size_t i = 0; i < cpu_w.size(); ++i)
        max_w_err = std::max(max_w_err, std::fabs(gpu_w[i] - cpu_w[i]));
    float max_st_err = 0.0f;
    for (size_t i = 0; i < cpu_state.size(); ++i)
        max_st_err = std::max(max_st_err, std::fabs(gpu_state[i] - cpu_state[i]));
    check(ids_ok, tag + ": GPU ids match CPU reference bit-for-bit across normal/degenerate/tie rows");
    check(max_w_err <= 1e-5f, tag + ": GPU weights within 1e-5 of CPU reference");
    check(max_st_err <= 1e-5f, tag + ": GPU end-of-window state within 1e-5 of CPU reference");

    // Verify commit rollback on GPU matches CPU rollback!
    const int32_t commit_vals[2] = {kKeep, kKeep - 1};
    ck(cudaMemcpy(d_commit, commit_vals, sizeof(commit_vals), cudaMemcpyHostToDevice), "h2d commit");
    echoroute_commit_layers(d_state, d_hist, 1, kE, kT, d_commit, nullptr);
    ck(cudaGetLastError(), "commit launch");
    ck(cudaDeviceSynchronize(), "commit sync");
    ck(cudaMemcpy(gpu_state.data(), d_state, gpu_state.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rollback");
    echoroute_cpu_commit(cpu_state.data(), cpu_hist.data(), 1, kE, kT, kKeep);
    float max_rb_err = 0.0f;
    for (size_t i = 0; i < cpu_state.size(); ++i)
        max_rb_err = std::max(max_rb_err, std::fabs(gpu_state[i] - cpu_state[i]));
    check(max_rb_err <= 1e-5f, tag + ": GPU commit rollback matches CPU reference");

    cudaFree(d_logits);
    cudaFree(d_res);
    cudaFree(d_state);
    cudaFree(d_hist);
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_commit);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no card");
        return 77;
    }
    run_shape(512, 10, EchoRouteConfig::preset_res(), "512x10-res");
    run_shape(512, 10, EchoRouteConfig::preset_balanced(), "512x10-bal");
    run_shape(256, 8, EchoRouteConfig::preset_res(), "256x8-res");
    run_shape(256, 8, EchoRouteConfig::preset_fast(), "256x8-fast");
    std::printf("echoroute_parity: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
