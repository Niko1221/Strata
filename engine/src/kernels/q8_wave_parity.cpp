// src/kernels/q8_wave_parity.cpp - STRATA_Q8_WAVE's dense Q8_0 GEMV (native_q8_0_wave_mmvq: one wave32 per row) against
//   1. the default kernels (native_q8_0_mmvq with the switch off): BITWISE, every column, 1..4 columns;
//   2. a double-precision host reference from the same Q8_0 weights and q8_1 activations (|err| <= 1e-5 x sum |terms|).
// Shapes: Qwen4-35B-A3B's (q4_lite) 512 -> 2048, 2048 -> 512 / 4096 / 8192, 4096 -> 2048, and Flash-Next's 2560 -> 640, 6144 -> 2560.
// `--bench` adds both kernels' times (weights cycled through more than the last-level cache).
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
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

cudaStream_t g_stream = nullptr;   // native_mmvq refuses the legacy null stream

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}
uint16_t float_to_half_rough(float f) {   // positive normal values only (the scales below)
    int e = 0;
    const float m = std::frexp(f, &e);    // f = m 2^e, m in [0.5, 1)
    const uint32_t mant = uint32_t(std::lround((m * 2.0f - 1.0f) * 1024.0f)) & 1023u;
    return uint16_t(((e - 1 + 15) << 10) | mant);
}

struct Shape { int n_in, n_out; };

double time_us(bool wave, const std::vector<void*>& ws, const void* xq, float* y, Shape s, int ncols) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto run = [&](int i) {
        if (wave) k::native_q8_0_wave_mmvq(ws[i % ws.size()], xq, y, s.n_in, s.n_out, ncols, g_stream);
        else k::native_q8_0_mmvq(ws[i % ws.size()], xq, y, s.n_in, s.n_out, ncols, g_stream);
    };
    for (int i = 0; i < 20; ++i) run(i);
    ck(cudaDeviceSynchronize(), "warm");
    const int iters = 500;
    cudaEventRecord(a, g_stream);
    for (int i = 0; i < iters; ++i) run(i);
    cudaEventRecord(b, g_stream);
    ck(cudaEventSynchronize(b), "time");
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return 1000.0 * ms / iters;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
#if defined(_WIN32)
    _putenv("STRATA_Q8_WAVE=");
#else
    unsetenv("STRATA_Q8_WAVE");   // native_q8_0_mmvq: the default kernels
    unsetenv("STRATA_Q8_PACKED");
#endif
    ck(cudaStreamCreate(&g_stream), "stream");
    const Shape shapes[] = {{512, 2048}, {2048, 512}, {2048, 4096}, {2048, 8192}, {4096, 2048}, {2560, 640}, {6144, 2560}};
    std::mt19937 rng(1234);
    int fail = 0;
    for (const Shape s : shapes) {
        const int nb = s.n_in / 32;
        // weights: GGUF Q8_0 blocks (fp16 d, 32 int8)
        std::vector<uint8_t> hw(size_t(s.n_out) * nb * 34);
        for (size_t blk = 0; blk < size_t(s.n_out) * nb; ++blk) {
            const uint16_t d = float_to_half_rough(0.0005f + 0.002f * float(rng() % 1000) / 1000.0f);
            std::memcpy(&hw[blk * 34], &d, 2);
            for (int q = 0; q < 32; ++q) hw[blk * 34 + 2 + q] = uint8_t(int8_t(int(rng() % 255) - 127));
        }
        void* dw = nullptr;
        ck(cudaMalloc(&dw, hw.size()), "w");
        ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w up");
        // activations: 4 columns of floats, quantized by the engine's own q8_1 kernel
        std::vector<float> hx(size_t(4) * s.n_in);
        for (auto& v : hx) v = float(int(rng() % 20001) - 10000) / 2500.0f;
        float* dx = nullptr;
        void* dq = nullptr;
        float *y0 = nullptr, *y1 = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "x");
        ck(cudaMalloc(&dq, size_t(4) * nb * 36), "xq");
        ck(cudaMalloc(&y0, size_t(4) * s.n_out * 4), "y0");
        ck(cudaMalloc(&y1, size_t(4) * s.n_out * 4), "y1");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
        k::native_quantize_q8_1(dx, dq, s.n_in, 4, g_stream);
        std::vector<uint8_t> hq(size_t(4) * nb * 36);
        ck(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost), "xq down");
        for (int ncols = 1; ncols <= 4; ++ncols) {
            ck(cudaMemset(y0, 0xff, size_t(4) * s.n_out * 4), "clr0");
            ck(cudaMemset(y1, 0xee, size_t(4) * s.n_out * 4), "clr1");
            k::native_q8_0_mmvq(dw, dq, y0, s.n_in, s.n_out, ncols, g_stream);
            if (!k::native_q8_0_wave_mmvq(dw, dq, y1, s.n_in, s.n_out, ncols, nullptr)) {
                std::printf("FAIL %d->%d ncols %d: the wave kernel declined the shape\n", s.n_in, s.n_out, ncols);
                ++fail;
                continue;
            }
            ck(cudaDeviceSynchronize(), "run");
            std::vector<float> a(size_t(ncols) * s.n_out), b(a.size());
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "y0 down");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "y1 down");
            int diff = 0, bad = 0;
            double worst = 0;
            for (int j = 0; j < ncols; ++j)
                for (int r = 0; r < s.n_out; ++r) {
                    const size_t o = size_t(j) * s.n_out + r;
                    if (std::memcmp(&a[o], &b[o], 4) != 0) ++diff;
                    double ref = 0, mag = 0;
                    for (int kb = 0; kb < nb; ++kb) {
                        const uint8_t* wb = &hw[(size_t(r) * nb + kb) * 34];
                        const uint8_t* xb = &hq[(size_t(j) * nb + kb) * 36];
                        uint16_t dwh, dxh;
                        std::memcpy(&dwh, wb, 2);
                        std::memcpy(&dxh, xb, 2);   // q8_1: ds.x = d (low half)
                        long long si = 0;
                        long long sa = 0;
                        for (int q = 0; q < 32; ++q) {
                            si += (long long) int8_t(wb[2 + q]) * int8_t(xb[4 + q]);
                            sa += std::llabs((long long) int8_t(wb[2 + q]) * int8_t(xb[4 + q]));
                        }
                        const double sc = double(half_to_float(dwh)) * double(half_to_float(dxh));
                        ref += sc * double(si);
                        mag += std::fabs(sc) * double(sa);
                    }
                    const double err = std::fabs(double(b[o]) - ref) / (mag > 0 ? mag : 1.0);
                    if (!(err <= 1e-5)) ++bad;
                    if (err > worst) worst = err;
                }
            const bool ok = diff == 0 && bad == 0;
            if (!ok) ++fail;
            std::printf("%s %5d -> %5d  ncols %d: %d of %d outputs differ from the default kernel, %d off the double reference "
                        "(worst %.2e of sum |terms|)\n", ok ? "ok  " : "FAIL", s.n_in, s.n_out, ncols, diff, ncols * s.n_out, bad, worst);
        }
        if (bench) {
            const size_t bytes = hw.size();
            std::vector<void*> ws{dw};
            for (size_t tot = bytes; tot < (size_t(256) << 20); tot += bytes) {
                void* c = nullptr;
                ck(cudaMalloc(&c, bytes), "copy");
                ck(cudaMemcpy(c, dw, bytes, cudaMemcpyDeviceToDevice), "copy");
                ws.push_back(c);
            }
            for (int ncols = 1; ncols <= 3; ++ncols) {
                const double t0 = time_us(false, ws, dq, y0, s, ncols), t1 = time_us(true, ws, dq, y1, s, ncols);
                std::printf("     %5d -> %5d  ncols %d: default %7.2f us (%4.0f GB/s), wave %7.2f us (%4.0f GB/s)\n", s.n_in, s.n_out,
                            ncols, t0, bytes / t0 / 1e3, t1, bytes / t1 / 1e3);
            }
            for (size_t i = 1; i < ws.size(); ++i) cudaFree(ws[i]);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(y0); cudaFree(y1);
    }
    std::printf(fail ? "q8_wave_parity: %d FAILURES\n" : "q8_wave_parity OK\n", fail);
    return fail ? 1 : 0;
}
