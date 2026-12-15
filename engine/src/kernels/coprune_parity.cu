// src/kernels/coprune_parity.cu - GPU vs CPU parity and microbench for STRATA_COPRUNE (256x8 + 512x10 + 512x16)
// plus zero-skip combine NaN-safety parity. Exit 0 pass, 1 fail, 77 no GPU.
#include "strata/kernels/coprune.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("coprune_parity: no CUDA device (skip)\n");
        return 77;
    }
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    std::mt19937 rng(12345);
    const int shapes[][2] = {{256, 8}, {512, 10}, {512, 16}};
    const strata::kernels::CoPruneConfig cfgs[] = {
        strata::kernels::CoPruneConfig::preset_safe(),
        strata::kernels::CoPruneConfig::preset_balanced(),
        strata::kernels::CoPruneConfig::preset_turbo(),
    };

    int32_t* d_ids = nullptr;
    float*   d_w   = nullptr;
    cudaMalloc(&d_ids, 1024 * sizeof(int32_t));
    cudaMalloc(&d_w,   1024 * sizeof(float));

    int64_t mismatches = 0;
    float max_abs = 0.0f;
    strata::kernels::CoPruneStats total{};

    for (auto& sh : shapes) {
        const int ne = sh[0], k = sh[1];
        for (const auto& cfg : cfgs) {
            if (cfg.k_min >= k) continue;
            for (int trial = 0; trial < 200; ++trial) {
                const int n_tok = 2 + (trial % 7);
                const int n = n_tok * k;
                std::vector<int32_t> h_ids((size_t) n), cpu_ids, gpu_ids((size_t) n);
                std::vector<float>   h_w((size_t) n),   cpu_w,   gpu_w((size_t) n);
                std::uniform_int_distribution<int32_t> ed(0, ne - 1);
                std::uniform_real_distribution<float>  wd(0.01f, 1.0f);
                for (int t = 0; t < n_tok; ++t) {
                    float s = 0.0f;
                    for (int r = 0; r < k; ++r) {
                        h_ids[(size_t) t * (size_t) k + (size_t) r] = ed(rng);
                        float v = wd(rng) * std::pow(0.68f, (float) r);
                        h_w[(size_t) t * (size_t) k + (size_t) r] = v;
                        s += v;
                    }
                    for (int r = 0; r < k; ++r) h_w[(size_t) t * (size_t) k + (size_t) r] /= s;
                }
                cpu_ids = h_ids;
                cpu_w   = h_w;
                strata::kernels::coprune_cpu_window(cpu_ids.data(), cpu_w.data(), n_tok, k, cfg, &total);

                cudaMemcpyAsync(d_ids, h_ids.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_w,   h_w.data(),   (size_t) n * sizeof(float),   cudaMemcpyHostToDevice, st);
                strata::kernels::coprune_window(d_ids, d_w, n_tok, k, cfg, st);
                cudaMemcpyAsync(gpu_ids.data(), d_ids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(gpu_w.data(),   d_w,   (size_t) n * sizeof(float),   cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);

                for (int i = 0; i < n; ++i) {
                    if (gpu_ids[(size_t) i] != cpu_ids[(size_t) i]) ++mismatches;
                    const float diff = std::fabs(gpu_w[(size_t) i] - cpu_w[(size_t) i]);
                    if (diff > max_abs) max_abs = diff;
                    if (diff > 1e-6f) ++mismatches;
                }
            }
        }
    }

    // Verify zero-skip combine ignores NaN in unwritten pruned slots (w == 0.0f)
    {
        const int n_tok = 4, k = 8, n_embd = 256;
        std::vector<float> h_parts((size_t) n_tok * (size_t) k * (size_t) n_embd, 1.0f);
        std::vector<float> h_w((size_t) n_tok * (size_t) k, 0.25f);
        std::vector<float> h_sh((size_t) n_tok * (size_t) n_embd, 0.5f);
        std::vector<float> h_out((size_t) n_tok * (size_t) n_embd, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            for (int e = 4; e < k; ++e) {
                h_w[(size_t) t * (size_t) k + (size_t) e] = 0.0f;
                for (int c = 0; c < n_embd; ++c)
                    h_parts[((size_t) t * (size_t) k + (size_t) e) * (size_t) n_embd + (size_t) c] = NAN;
            }
        }
        float *dp = nullptr, *dw = nullptr, *ds = nullptr, *dout = nullptr;
        cudaMalloc(&dp,   h_parts.size() * sizeof(float));
        cudaMalloc(&dw,   h_w.size()     * sizeof(float));
        cudaMalloc(&ds,   h_sh.size()    * sizeof(float));
        cudaMalloc(&dout, h_out.size()   * sizeof(float));
        cudaMemcpy(dp, h_parts.data(), h_parts.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, h_w.data(),     h_w.size()     * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, h_sh.data(),    h_sh.size()    * sizeof(float), cudaMemcpyHostToDevice);
        strata::kernels::native_moe_combine_multi_skip_zero(dp, dw, ds, dout, n_embd, k, n_tok, st);
        cudaStreamSynchronize(st);
        cudaMemcpy(h_out.data(), dout, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (float v : h_out) {
            if (!std::isfinite(v) || std::fabs(v - 1.5f) > 1e-6f) ++mismatches;
        }
        cudaFree(dp); cudaFree(dw); cudaFree(ds); cudaFree(dout);
    }

    const double dist_pct = total.raw_distinct > 0
        ? -100.0 * (double)(total.raw_distinct - total.kept_distinct) / (double)total.raw_distinct : 0.0;
    std::printf("coprune_parity: %lld/%lld entries dropped, distinct %lld -> %lld (%.1f%%), max_abs=%.3e, %lld mismatches\n",
                (long long) total.dropped, (long long) total.entries,
                (long long) total.raw_distinct, (long long) total.kept_distinct,
                dist_pct, (double) max_abs, (long long) mismatches);

    if (do_bench) {
        for (int k : {8, 10}) {
            const int n_tok = 8, n = n_tok * k;
            std::vector<int32_t> h_ids((size_t) n);
            std::vector<float>   h_w((size_t) n, 1.0f / (float) k);
            for (int i = 0; i < n; ++i) h_ids[(size_t) i] = (i * 17) % 256;
            cudaMemcpy(d_ids, h_ids.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w,   h_w.data(),   (size_t) n * sizeof(float),   cudaMemcpyHostToDevice);
            const auto cfg = strata::kernels::CoPruneConfig::preset_safe();
            for (int i = 0; i < 50; ++i) strata::kernels::coprune_window(d_ids, d_w, n_tok, k, cfg, st);
            cudaStreamSynchronize(st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            const int iters = 2000;
            for (int i = 0; i < iters; ++i) strata::kernels::coprune_window(d_ids, d_w, n_tok, k, cfg, st);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("coprune_parity: bench 8-token window, top %d: %.2f us per launch\n",
                        k, (double) ms * 1000.0 / (double) iters);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
    }

    cudaFree(d_ids);
    cudaFree(d_w);
    cudaStreamDestroy(st);
    return mismatches == 0 ? 0 : 1;
}
