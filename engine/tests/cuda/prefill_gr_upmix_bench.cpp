// tests/cuda/prefill_gr_upmix_bench.cpp - the hyper-connection up projection with its mix epilogue (gr_upmix: lo16 x w_up^T, BF16, FP32
// accumulate, then gr_mix_r's mix into `mixed` and its BF16 / FP16 images) timed at the prompt path's shapes (the compiled geometry), with an
// output checksum so a variant can be compared bit for bit.  Not a ctest.
//   prefill_gr_upmix_bench [T=8192] [reps=20]
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <random>
#include <vector>

namespace {
constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC,
                  LR = strata::core::kCompiledGeometry.hc_lr;
uint64_t fnv(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e)); return false; }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t T = argc > 1 ? std::atoll(argv[1]) : 8192;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { std::printf("no device: skipped\n"); return 77; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::vector<uint16_t> lo((size_t) (T * LR)), wu((size_t) (HC * N * LR));
    std::vector<float> R((size_t) (T * D)), rs((size_t) (T * HC)), w((size_t) (HC * N));
    for (auto& v : lo) v = bf16(nrm(rng));
    for (auto& v : wu) v = bf16(0.05f * nrm(rng));
    for (auto& v : R) v = nrm(rng);
    for (auto& v : rs) v = 0.5f + 0.1f * std::abs(nrm(rng));
    for (auto& v : w) v = 1.0f + 0.1f * nrm(rng);
    uint16_t *dlo = nullptr, *dwu = nullptr, *dm16 = nullptr, *dmh = nullptr;
    float *dR = nullptr, *drs = nullptr, *dw = nullptr, *dm = nullptr;
    bool ok = ck(cudaMalloc(&dlo, lo.size() * 2), "lo16") && ck(cudaMalloc(&dwu, wu.size() * 2), "w_up") &&
              ck(cudaMalloc(&dR, R.size() * 4), "R") && ck(cudaMalloc(&drs, rs.size() * 4), "rs") && ck(cudaMalloc(&dw, w.size() * 4), "w") &&
              ck(cudaMalloc(&dm, (size_t) (T * N) * 4), "mixed") && ck(cudaMalloc(&dm16, (size_t) (T * N) * 2), "mixed16") &&
              ck(cudaMalloc(&dmh, (size_t) (T * N) * 2), "mixed_h");
    if (!ok) return 1;
    cudaMemcpy(dlo, lo.data(), lo.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (!strata::prefill::gr_upmix(dlo, dwu, dR, drs, dw, dm, dm16, dmh, T, s)) { std::printf("gr_upmix: not on this card: skipped\n"); return 77; }
    if (!ck(cudaStreamSynchronize(s), "gr_upmix")) return 1;
    std::vector<float> om((size_t) (T * N));
    std::vector<uint16_t> o16((size_t) (T * N)), oh((size_t) (T * N));
    cudaMemcpy(om.data(), dm, om.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o16.data(), dm16, o16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(oh.data(), dmh, oh.size() * 2, cudaMemcpyDeviceToHost);
    std::printf("checksum mixed %016llx mixed16 %016llx mixed_h %016llx\n", (unsigned long long) fnv(om.data(), om.size() * 4),
                (unsigned long long) fnv(o16.data(), o16.size() * 2), (unsigned long long) fnv(oh.data(), oh.size() * 2));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    double best = 1e30, sum = 0;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a, s);
        strata::prefill::gr_upmix(dlo, dwu, dR, drs, dw, dm, dm16, dmh, T, s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, (double) ms);
        sum += ms;
    }
    const double flop = 2.0 * (double) T * (double) (HC * N) * (double) LR;
    const double gb = ((double) T * D * 4 + (double) T * N * (4 + 2 + 2) + (double) T * LR * 2 + (double) HC * N * LR * 2) / 1e9;
    std::printf("gr_upmix T=%lld (N %lld, HC %lld, LR %lld): best %.3f ms, mean %.3f ms, %.1f TFLOPS, %.0f GB/s at best (%.2f GB moved)\n",
                (long long) T, (long long) N, (long long) HC, (long long) LR, best, sum / reps, flop / (best * 1e-3) / 1e12, gb / (best * 1e-3), gb);
    return 0;
}
