// ling32_cpu_expert_test: the CPU's S_K row dot (ling32_cpu_expert.cpp) against the GPU kernel (gemv_sk with float activations), bit for bit.
#include "ling32_cpu_expert.hpp"
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ling32;

int main() {
    int fails = 0, total = 0;
    for (int code : {4, 5, 6, 8}) {
        for (int seed = 1; seed <= 6; ++seed) {
            std::mt19937 rng(static_cast<unsigned>(code * 100 + seed));
            const int rows = 40 + 8 * seed, nsb = 3 + (seed % 4);
            const int K = nsb * 256, kb = cpu_sk_bytes(code);
            std::vector<uint8_t> W(static_cast<size_t>(rows) * nsb * kb);
            for (auto& b : W) b = static_cast<uint8_t>(rng() & 0xFF);
            std::uniform_real_distribution<float> dd(0.001f, 0.3f), xx(-4.0f, 4.0f);
            for (int r = 0; r < rows; ++r)
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = W.data() + (static_cast<size_t>(r) * nsb + sb) * kb;
                    const __half h = __float2half_rn(dd(rng));
                    std::memcpy(blk, &h, 2);
                }
            std::vector<float> x(K);
            for (auto& v : x) v = xx(rng);
            std::vector<float> xT(K), cpu(rows);
            sk_transpose_x(x.data(), K, xT.data());
            sk_rows_exact(W.data(), code, nsb, 0, rows, xT.data(), cpu.data());
            uint8_t* dW = nullptr;
            float *dx = nullptr, *dout = nullptr;
            cudaMalloc(reinterpret_cast<void**>(&dW), W.size());
            cudaMalloc(reinterpret_cast<void**>(&dx), K * sizeof(float));
            cudaMalloc(reinterpret_cast<void**>(&dout), rows * sizeof(float));
            cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
            gpu::gemv_sk(dW, code, rows, K, dx, false, 1, dout, rows, false, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> gpuout(rows);
            cudaMemcpy(gpuout.data(), dout, rows * sizeof(float), cudaMemcpyDeviceToHost);
            int diff = 0;
            double maxrel = 0;
            for (int r = 0; r < rows; ++r) {
                if (std::memcmp(&cpu[r], &gpuout[r], 4) != 0) {
                    ++diff;
                    const double d = std::abs(static_cast<double>(cpu[r]) - gpuout[r]) / (std::abs(static_cast<double>(gpuout[r])) + 1e-12);
                    maxrel = std::max(maxrel, d);
                }
            }
            ++total;
            if (diff) { ++fails; std::printf("code %d seed %d: %d of %d rows differ (max rel %.3g)\n", code, seed, diff, rows, maxrel); }
            cudaFree(dW); cudaFree(dx); cudaFree(dout);
        }
    }
    std::printf(fails ? "ling32_cpu_expert_test: %d of %d cases FAILED\n" : "ling32_cpu_expert_test: all %d cases bit-identical\n", fails ? fails : total, total);
    return fails ? 1 : 0;
}
