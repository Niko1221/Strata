// src/kernels/mmvf_wave_parity.cpp - STRATA_MMVF_WAVE's BF16 GEMV (bf16_gemv_fp32_mmvf_wave: one wave32 per row) against
//   1. the default kernels (bf16_gemv_fp32_mmvf for one row, bf16_gemv_fp32_mmvf_multi for 2..8): BITWISE, every output;
//   2. a double-precision host reference (|err| <= 1e-5 x sum |terms|).
// Shapes: Qwen4-35B-A3B's router 2048 -> 256, its indexer's 2048 -> 128 / 512 / 8192, and 2560 -> 256, 4096 -> 64.
// `--bench` adds both kernels' times (weights cycled through more than the last-level cache).
#include "strata/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
float bf(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
struct Shape { int n_in, n_out; };
void run_default(const float* x, const uint16_t* w, float* y, Shape s, int nt) {
    if (nt == 1) k::bf16_gemv_fp32_mmvf(x, w, y, s.n_in, s.n_out, nullptr);
    else k::bf16_gemv_fp32_mmvf_multi(x, s.n_in, w, y, s.n_out, s.n_in, s.n_out, nt, nullptr);
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
#if !defined(_WIN32)
    unsetenv("STRATA_MMVF_WAVE");
    unsetenv("STRATA_MMVF_ROWS");
#endif
    const Shape shapes[] = {{2048, 256}, {2048, 128}, {2048, 512}, {2048, 8192}, {2560, 256}, {4096, 64}};
    const int toks[] = {1, 2, 3, 4, 6, 8};
    std::mt19937 rng(99);
    int fail = 0;
    for (const Shape s : shapes) {
        std::vector<uint16_t> hw(size_t(s.n_in) * s.n_out);
        for (auto& v : hw) v = uint16_t(0x3c00 + (rng() % 0x0800)) ^ uint16_t((rng() & 1) << 15);   // |w| in [2^-7, 2^-5)
        std::vector<float> hx(size_t(8) * s.n_in);
        for (auto& v : hx) v = float(int(rng() % 20001) - 10000) / 3000.0f;
        uint16_t* dw = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr;
        ck(cudaMalloc(&dw, hw.size() * 2), "w");
        ck(cudaMalloc(&dx, hx.size() * 4), "x");
        ck(cudaMalloc(&y0, size_t(8) * s.n_out * 4), "y0");
        ck(cudaMalloc(&y1, size_t(8) * s.n_out * 4), "y1");
        ck(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "w up");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
        for (int nt : toks) {
            ck(cudaMemset(y0, 0xff, size_t(8) * s.n_out * 4), "clr0");
            ck(cudaMemset(y1, 0xee, size_t(8) * s.n_out * 4), "clr1");
            run_default(dx, dw, y0, s, nt);
            if (!k::bf16_gemv_fp32_mmvf_wave(dx, s.n_in, dw, y1, s.n_out, s.n_in, s.n_out, nt, nullptr)) {
                std::printf("FAIL %d -> %d rows %d: the wave kernel declined the shape\n", s.n_in, s.n_out, nt);
                ++fail;
                continue;
            }
            ck(cudaDeviceSynchronize(), "run");
            std::vector<float> a(size_t(nt) * s.n_out), b(a.size());
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "y0");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "y1");
            int diff = 0, bad = 0;
            double worst = 0;
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < s.n_out; ++r) {
                    const size_t o = size_t(t) * s.n_out + r;
                    if (std::memcmp(&a[o], &b[o], 4) != 0) ++diff;
                    double ref = 0, mag = 0;
                    for (int i = 0; i < s.n_in; ++i) {
                        const double p = double(bf(hw[size_t(r) * s.n_in + i])) * double(hx[size_t(t) * s.n_in + i]);
                        ref += p;
                        mag += std::fabs(p);
                    }
                    const double err = std::fabs(double(b[o]) - ref) / (mag > 0 ? mag : 1.0);
                    if (!(err <= 1e-5)) ++bad;
                    if (err > worst) worst = err;
                }
            const bool ok = diff == 0 && bad == 0;
            if (!ok) ++fail;
            std::printf("%s %5d -> %5d  rows %d: %d of %d outputs differ from the default kernel, %d off the double reference "
                        "(worst %.2e of sum |terms|)\n", ok ? "ok  " : "FAIL", s.n_in, s.n_out, nt, diff, nt * s.n_out, bad, worst);
        }
        if (bench) {
            const size_t bytes = hw.size() * 2;
            std::vector<uint16_t*> ws{dw};
            for (size_t tot = bytes; tot < (size_t(256) << 20); tot += bytes) {
                uint16_t* c = nullptr;
                ck(cudaMalloc(&c, bytes), "copy");
                ck(cudaMemcpy(c, dw, bytes, cudaMemcpyDeviceToDevice), "copy");
                ws.push_back(c);
            }
            for (int nt = 1; nt <= 3; ++nt) {
                double us[2];
                for (int m = 0; m < 2; ++m) {
                    auto go = [&](int i) {
                        if (m == 0) run_default(dx, ws[i % ws.size()], y0, s, nt);
                        else k::bf16_gemv_fp32_mmvf_wave(dx, s.n_in, ws[i % ws.size()], y1, s.n_out, s.n_in, s.n_out, nt, nullptr);
                    };
                    for (int i = 0; i < 20; ++i) go(i);
                    ck(cudaDeviceSynchronize(), "warm");
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0);
                    for (int i = 0; i < 500; ++i) go(i);
                    cudaEventRecord(e1);
                    ck(cudaEventSynchronize(e1), "time");
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    us[m] = ms * 1000.0 / 500;
                }
                std::printf("     %5d -> %5d  rows %d: default %7.2f us (%4.0f GB/s), wave %7.2f us (%4.0f GB/s)\n", s.n_in, s.n_out, nt,
                            us[0], bytes / us[0] / 1e3, us[1], bytes / us[1] / 1e3);
            }
            for (size_t i = 1; i < ws.size(); ++i) cudaFree(ws[i]);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(y0); cudaFree(y1);
    }
    std::printf(fail ? "mmvf_wave_parity: %d FAILURES\n" : "mmvf_wave_parity OK\n", fail);
    return fail ? 1 : 0;
}
