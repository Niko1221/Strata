// engine/src/inkling2/cuda/ink_router_topk8_test.cu - Regression test for #12708 (k_ink_router_select_topk8 small-M tail-skip zeroing)
// Exercises M = 1, 2, 3, 4, 5, 8, 16 with tail-skip ON (first_rank0=6, visit=20, stats=1) across 10 iterations each.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_moe_cuda.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::ink;

static void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: CUDA error %d (%s)\n", what, (int)e, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("ink_router_topk8_test: skipped (no CUDA device)\n");
        return 77;
    }

    constexpr int kMaxM = 16;
    float* d_logits = nullptr;
    float* d_bias = nullptr;
    int32_t* d_idx = nullptr;
    float* d_w = nullptr;
    float* d_ypair = nullptr;
    unsigned long long* d_cnt = nullptr;

    check_cuda(cudaMalloc(&d_logits, (size_t)kMaxM * kInkExperts * sizeof(float)), "malloc logits");
    check_cuda(cudaMalloc(&d_bias, (size_t)kInkExperts * sizeof(float)), "malloc bias");
    check_cuda(cudaMalloc(&d_idx, (size_t)kMaxM * kInkTopK * sizeof(int32_t)), "malloc idx");
    check_cuda(cudaMalloc(&d_w, (size_t)kMaxM * kInkTopK * sizeof(float)), "malloc w");
    check_cuda(cudaMalloc(&d_ypair, (size_t)kMaxM * kInkTopK * kInkHidden * sizeof(float)), "malloc ypair");
    check_cuda(cudaMalloc(&d_cnt, (size_t)kInkTailVisits * kInkTailStatW * sizeof(unsigned long long)), "malloc cnt");

    std::vector<float> h_logits((size_t)kMaxM * kInkExperts);
    std::vector<float> h_bias(kInkExperts, 0.0f);
    for (int m = 0; m < kMaxM; ++m) {
        for (int e = 0; e < kInkExperts; ++e) {
            // Make ranks 0..5 strong (~0.95) and ranks 6..7 weak (~0.01) so tail-skip always drops ranks 6 and 7.
            float v = -8.0f;
            if (e < 6) v = 4.0f - 0.1f * (float)e + 0.01f * (float)m;
            else if (e == 6 || e == 7) v = -4.5f + 0.01f * (float)m;
            h_logits[(size_t)m * kInkExperts + e] = v;
        }
    }
    check_cuda(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d logits");
    check_cuda(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bias");

    const int ms[] = {1, 2, 3, 4, 5, 8, 16};
    for (int M : ms) {
        for (int it = 0; it < 10; ++it) {
            std::vector<float> h_y_init((size_t)M * kInkTopK * kInkHidden, 7.25f);
            check_cuda(cudaMemcpy(d_ypair, h_y_init.data(), h_y_init.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ypair");
            check_cuda(cudaMemset(d_cnt, 0, (size_t)kInkTailVisits * kInkTailStatW * sizeof(unsigned long long)), "memset cnt");

            InkTailArgs ta{};
            ta.on = 1;
            ta.first_rank0 = 6;
            ta.renorm = 1;
            ta.visit = 20;
            ta.thr = 0.08f;
            ta.cap = 0.0f;
            ta.y_pair = d_ypair;
            ta.cnt = d_cnt;
            ta.ip = 8;

            k_ink_router_select_topk8<<<M, 32>>>(d_logits, d_bias, d_idx, d_w, kInkRouteScale, M, ta);
            check_cuda(cudaGetLastError(), "launch k_ink_router_select_topk8");
            check_cuda(cudaDeviceSynchronize(), "sync k_ink_router_select_topk8");

            std::vector<int32_t> h_idx((size_t)M * kInkTopK);
            std::vector<float> h_w((size_t)M * kInkTopK);
            std::vector<float> h_y((size_t)M * kInkTopK * kInkHidden);
            check_cuda(cudaMemcpy(h_idx.data(), d_idx, h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h idx");
            check_cuda(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h w");
            check_cuda(cudaMemcpy(h_y.data(), d_ypair, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ypair");

            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < kInkTopK; ++k) {
                    const bool dropped = (k >= 6);
                    if (dropped) {
                        if (h_idx[m * kInkTopK + k] >= 0 || h_w[m * kInkTopK + k] != 0.0f) {
                            std::fprintf(stderr, "FAIL M=%d m=%d k=%d expected dropped slot (idx=%d w=%f)\n",
                                         M, m, k, h_idx[m * kInkTopK + k], h_w[m * kInkTopK + k]);
                            return 1;
                        }
                    }
                    const float expected_y = dropped ? 0.0f : 7.25f;
                    const float* row = h_y.data() + ((size_t)m * kInkTopK + k) * kInkHidden;
                    for (int d = 0; d < kInkHidden; ++d) {
                        if (row[d] != expected_y) {
                            std::fprintf(stderr, "FAIL M=%d m=%d k=%d d=%d got %f expected %f\n",
                                         M, m, k, d, row[d], expected_y);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_idx);
    cudaFree(d_w);
    cudaFree(d_ypair);
    cudaFree(d_cnt);
    std::printf("ink_router_topk8_test: PASS (M=1,2,3,4,5,8,16 x 10 iters, tail-skip ON)\n");
    return 0;
}
