// Synthetic one-GPU gate for a future, isolated build. Link against the same
// libraries and compile definitions as the common strata target.
#include "strata/core/geometry.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int E = 256, K = strata::core::kCompiledGeometry.n_expert_used, T = 5;
static_assert(strata::core::kCompiledGeometry.n_expert == E && (K == 8 || K == 16));
struct Output {
    int32_t ids[T * K + 1];
    float weights[T * K + 1];
};
#define CUDA(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (false)
}

int main(int argc, char** argv) {
    // Use an independent expected mode so missing compiler definitions fail.
    if (argc != 2) return 2;
    const bool calibrated = !std::strcmp(argv[1], "alpha");
    const int expected = !std::strcmp(argv[1], "stock") ? 8 :
                         (calibrated || !std::strcmp(argv[1], "plain") ? 16 : 0);
    if (K != expected) return 2;
    std::vector<float> logits(T * E, 0.0f);
    for (int j = 0; j < E; ++j) {
        logits[E + j] = j < 8 ? 1.f : 0.f;
        logits[2 * E + j] = float(((j * 79) % E) - 127) / 32;
        logits[3 * E + j] = (j == 255 ? 80.f : -80.f);
        logits[4 * E + j] = j % 32 == 31 ? 4.f : (j % 32 == 14 ? 3.f : -2.f);
    }
    float* gpu_logits = nullptr;
    Output* gpu = nullptr;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    CUDA(cudaMalloc(&gpu_logits, logits.size() * sizeof(float)));
    CUDA(cudaMalloc(&gpu, sizeof(Output)));
    CUDA(cudaMemcpy(gpu_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    Output prev{}, out{};
    for (int phase = 0; phase < 3; ++phase) {
        CUDA(cudaMemsetAsync(gpu, 0xff, sizeof(Output), stream));
        if (phase == 0)
            strata::prefill::route(gpu_logits, gpu->ids, gpu->weights, T, E, stream);
        else if (phase == 1)
            strata::kernels::router_top10(gpu_logits, T, E, K, gpu->ids, gpu->weights, stream);
        else for (int t = 0; t < T; ++t)
            strata::kernels::router_top10(gpu_logits + t * E, 1, E, K,
                                           gpu->ids + t * K, gpu->weights + t * K, stream);
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(&out, gpu, sizeof(out), cudaMemcpyDeviceToHost));
        if (out.ids[T * K] != -1 || !std::isnan(out.weights[T * K])) return 3;
        if (K == 16 && phase && std::memcmp(&out, &prev, sizeof(out))) return 4;
        for (int t = 0; t < T; ++t) {
            const float* x = logits.data() + t * E;
            std::vector<int> order(E);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [x](int i, int j) { return x[i] > x[j]; });
            const double peak = x[order.front()];
            double denom = 0;
            for (int r = 0; r < (calibrated ? 8 : K); ++r) denom += std::exp(x[order[r]] - peak);
            for (int r = 0; r < K; ++r) {
                const double want = std::exp(x[order[r]] - peak) / denom;
                const int p = t * K + r;
                if (out.ids[p] != order[r] || !std::isfinite(out.weights[p]) ||
                    std::abs(out.weights[p] - want) > 2e-6) {
                    std::fprintf(stderr, "phase=%d token=%d rank=%d id=%d/%d weight=%.9g/%.9g\n",
                                 phase, t, r, out.ids[p], order[r], out.weights[p], want);
                    return 5;
                }
            }
        }
        prev = out;
    }
    CUDA(cudaFree(gpu_logits));
    CUDA(cudaFree(gpu));
    CUDA(cudaStreamDestroy(stream));
    std::printf("%s: prefill, window and decode passed\n", argv[1]);
}
