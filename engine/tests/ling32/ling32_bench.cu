// tests/ling32/ling32_bench.cu - timings of the Ling-3.2-Air GPU kernels at the shapes of the real model (random weights: speed only, no result is checked here).
//   ling32_bench [gemm|moe|attn|all]
#include "../../src/ling32/ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
    return 0;
}
