// tests/ling32/ling32_bench.cu - timings of the Ling-3.2-Air GPU kernels at the shapes of the real model (random weights: speed only, no result is checked here).
//   ling32_bench [gemm|moe|attn|all]
#include "../../src/ling32/ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::ling32;
using namespace strata::ling32::gpu;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static int sbytes(int code) { return code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

// random superblocks: fp16 D around 1e-3, scales u in 1..255, random payload
static uint8_t* make_w(size_t rows, int K, int code) {
    const size_t nsb = rows * (K / 256), sb = sbytes(code);
    std::vector<uint8_t> h(nsb * sb);
    std::mt19937 rng(7);
    for (auto& b : h) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < nsb; ++i) {
        const __half d = __float2half(1e-3f * (1.0f + (rng() & 15) / 16.0f));
        std::memcpy(&h[i * sb], &d, 2);
        for (int g = 0; g < 4; ++g) h[i * sb + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
    }
    uint8_t* d;
    CK(cudaMalloc(&d, h.size()));
    CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return d;
}

template <class F>
static double time_ms(F f, int reps = 20) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    if (what == "gemm" || what == "all") {
        std::printf("[trunk GEMM: S8_K [20480 x 2560] (the KDA q|k|v|f|g stack) and S6_K [2560 x 4096]; ms per call, GB/s of weights, TFLOP/s]\n");
        struct Shape { int rows, K, code; };
        for (const Shape sh : {Shape{20480, 2560, 8}, Shape{2560, 4096, 8}, Shape{6144, 2560, 8}}) {
            uint8_t* W = make_w(sh.rows, sh.K, sh.code);
            const double wbytes = double(sh.rows) * (sh.K / 256) * sbytes(sh.code);
            for (int N : {1, 4, 16, 64, 256, 1024}) {
                float *x, *o;
                CK(cudaMalloc(&x, size_t(N) * sh.K * 4));
                CK(cudaMalloc(&o, size_t(N) * sh.rows * 4));
                CK(cudaMemset(x, 0, size_t(N) * sh.K * 4));
                const double t_f = time_ms([&] { g_tc_min_n = 0; gemv_sk(W, sh.code, sh.rows, sh.K, x, false, N, o, sh.rows, false, 0); });
                const double t_t = N >= 16 ? time_ms([&] { gemm_sk_tc(W, sh.code, sh.rows, sh.K, x, N, o, sh.rows, false, 0); }) : 0.0;
                const double fl = 2.0 * N * sh.rows * sh.K;
                std::printf("  S%d [%5d x %4d] N=%4d  float/dp4a %8.3f ms (%6.0f GB/s, %5.2f TF)   tensor-core %8.3f ms (%5.2f TF)\n", sh.code, sh.rows, sh.K, N, t_f, wbytes / (t_f * 1e6),
                            fl / (t_f * 1e9), t_t, t_t > 0 ? fl / (t_t * 1e9) : 0.0);
                cudaFree(x);
                cudaFree(o);
            }
            cudaFree(W);
        }
    }

    if (what == "moe" || what == "all") {
        const int D = 2560, I = 768, E = 512, top_k = 8;
        std::printf("[routed experts of one MoE layer: %d experts, S5_K gate/up + S5_K down, slab %.2f MB; per-pair kernels vs grouped tensor-core tiles; ms per layer]\n", E, 3.82);
        const size_t gu_b = size_t(2 * I) * (D / 256) * sbytes(5), dn_b = size_t(D) * (I / 256) * sbytes(5), slab = 2 * I + gu_b + dn_b;
        std::vector<uint8_t> h(slab * E);
        std::mt19937 rng(11);
        for (auto& b : h) b = static_cast<uint8_t>(rng());
        std::vector<ExpertDesc> descs(E);
        for (int e = 0; e < E; ++e) {
            uint8_t* sl = h.data() + slab * e;
            for (int i = 0; i < I; ++i) { const __half v = __float2half(1.0f + (rng() & 7) / 8.0f); std::memcpy(sl + 2 * i, &v, 2); }
            auto fix = [&](uint8_t* base, size_t nsb) {
                for (size_t i = 0; i < nsb; ++i) {
                    const __half d = __float2half(1e-3f);
                    std::memcpy(base + i * sbytes(5), &d, 2);
                    for (int g = 0; g < 4; ++g) base[i * sbytes(5) + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
                }
            };
            fix(sl + 2 * I, size_t(2 * I) * (D / 256));
            fix(sl + 2 * I + gu_b, size_t(D) * (I / 256));
            descs[e] = ExpertDesc{slab * e, 5, 5, int(2 * I + gu_b), int(slab)};
        }
        uint8_t* dsec;
        ExpertDesc* dd;
        CK(cudaMalloc(&dsec, h.size()));
        CK(cudaMemcpy(dsec, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd, E * sizeof(ExpertDesc)));
        CK(cudaMemcpy(dd, descs.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        for (int N : {1, 4, 16, 64, 256, 1024}) {
            const int P = N * top_k;
            std::vector<int> idx(P), perm(E);
            for (int t = 0; t < N; ++t) {
                for (int e = 0; e < E; ++e) perm[e] = e;
                for (int k = 0; k < top_k; ++k) std::swap(perm[k], perm[k + rng() % (E - k)]);
                for (int k = 0; k < top_k; ++k) idx[t * top_k + k] = perm[k];
            }
            int* didx;
            float *x, *act, *gu, *ye;
            CK(cudaMalloc(&didx, P * 4));
            CK(cudaMemcpy(didx, idx.data(), P * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&x, size_t(N) * D * 4));
            CK(cudaMalloc(&act, size_t(P) * I * 4));
            CK(cudaMalloc(&gu, size_t(P) * 2 * I * 4));
            CK(cudaMalloc(&ye, size_t(P) * D * 4));
            CK(cudaMemset(x, 0, size_t(N) * D * 4));
            CK(cudaMemset(act, 0, size_t(P) * I * 4));
            const double t_pair = time_ms([&] { moe_gu(dsec, dd, 0, didx, N, top_k, E, D, I, x, false, gu, 0); moe_dn(dsec, dd, 0, didx, N, top_k, E, D, I, act, false, ye, 0); }, 5);
            MoeTcWork w;
            moe_tc_alloc(w, P, E);
            const double t_grp = time_ms([&] { moe_tc_route(w, didx, P, 0); moe_tc_gu(w, dsec, dd, 0, nullptr, P, top_k, D, I, x, gu, 0); moe_tc_dn(w, dsec, dd, 0, nullptr, P, top_k, D, I, act, ye, 0); }, 5);
            std::set<int> used(idx.begin(), idx.end());
            const double gb = used.size() * double(slab) / 1e9;
            std::printf("  N=%5d (%3zu experts touched, %.2f GB of slabs)  per-pair %8.3f ms   grouped %8.3f ms (%5.0f GB/s)\n", N, used.size(), gb, t_pair, t_grp, gb / (t_grp * 1e-3));
            moe_tc_free(w);
            cudaFree(didx); cudaFree(x); cudaFree(act); cudaFree(gu); cudaFree(ye);
        }
        cudaFree(dsec);
        cudaFree(dd);
    }
    return 0;
}
