// src/kernels/vhead_q6k16_parity.cpp - the verify head's one-pass Q6_K matvec of 9..16 columns (vhead_q6k16) against
// the calls it replaces: groups of at most 8 columns through native_mmvq_il (native_mmvq where il declines), memcmp.
// The real head shape (2048 inputs, 248320 rows), random Q6_K blocks and activations; then the time of each.
// GPU, synthetic, no model.  Where vhead_q6k16 does not apply (another card, a narrow build) it reports a skip.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_q6k16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

int main(int argc, char** argv) {
    const int n_in = 2048, n_out = argc > 1 ? std::atoi(argv[1]) : 248320;
    const size_t blk = 210, nblk = (size_t) n_out * (n_in / 256);
    std::mt19937 g(7);
    std::vector<uint8_t> w(nblk * blk);
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = w.data() + b * blk;
        for (int i = 0; i < 208; ++i) p[i] = (uint8_t) g();
        for (int i = 192; i < 208; ++i) p[i] = (uint8_t) (int8_t) ((int) (g() % 64) - 32);   // scales
        const __half h = __float2half(0.0005f + 0.002f * (float) (g() % 1000) / 1000.0f);
        std::memcpy(p + 208, &h, 2);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) 16 * n_in);
    for (float& v : x) v = nd(g);
    void *dw, *dxq, *dil, *dil16;
    float *dx, *dy0, *dy1;
    ck(cudaMalloc(&dw, w.size()), "w"); ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMalloc((void**) &dx, x.size() * 4), "x"); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dxq, k::native_q8_1_bytes(n_in, 16)), "xq");
    ck(cudaMalloc(&dil, k::native_q8_1_il_bytes(n_in, 8)), "il");
    ck(cudaMalloc(&dil16, k::vhead_q6k16_il_bytes(n_in) + 64), "il16");
    ck(cudaMalloc((void**) &dy0, (size_t) 16 * n_out * 4), "y0"); ck(cudaMalloc((void**) &dy1, (size_t) 16 * n_out * 4), "y1");
    cudaStream_t s; ck(cudaStreamCreate(&s), "s");
    k::native_quantize_q8_1(dx, dxq, n_in, 16, s);
    const size_t colb = (size_t) (n_in / 32) * 36;
    auto groups = [&](int T) {   // verify.cpp's head at T columns, groups of 8 (the replaced calls)
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int CT = std::min(T - c0, 8);
            const uint8_t* xc = (const uint8_t*) dxq + c0 * colb;
            float* yc = dy0 + (size_t) c0 * n_out;
            if (k::native_mmvq_il_supported(14, CT, n_out)) {
                if (CT >= 2) k::native_q8_1_interleave(xc, dil, n_in, CT, s);
                k::native_mmvq_il(14, dw, xc, dil, yc, n_in, n_out, CT, s);
            } else {
                k::native_mmvq(14, dw, xc, yc, n_in, n_out, CT, s);
            }
        }
    };
    if (!k::vhead_q6k16_supported()) { std::printf("vhead_q6k16_parity: skip (not on this card / build)\n"); return 0; }
    std::printf("il supported at 8 columns: %d\n", (int) k::native_mmvq_il_supported(14, 8, n_out));
    int failures = 0;
    for (int T = 9; T <= 16; ++T) {
        cudaMemset(dy0, 0xff, (size_t) 16 * n_out * 4); cudaMemset(dy1, 0xee, (size_t) 16 * n_out * 4);
        groups(T);
        if (!k::vhead_q6k16(dw, dxq, dil16, dy1, n_in, n_out, T, s)) { std::printf("T %d: vhead_q6k16 declined\n", T); ++failures; continue; }
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> a((size_t) T * n_out), b((size_t) T * n_out);
        cudaMemcpy(a.data(), dy0, a.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), dy1, b.size() * 4, cudaMemcpyDeviceToHost);
        size_t nd_ = 0, first = 0;
        for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) { if (!nd_) first = i; ++nd_; }
        float ms0 = 0, ms1 = 0;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int it = 20;
        cudaEventRecord(e0, s); for (int i = 0; i < it; ++i) groups(T); cudaEventRecord(e1, s); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms0, e0, e1);
        cudaEventRecord(e0, s); for (int i = 0; i < it; ++i) k::vhead_q6k16(dw, dxq, dil16, dy1, n_in, n_out, T, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms1, e0, e1);
        std::printf("T %2d: one pass %s the groups of 8 (%zu of %zu differ%s) | groups %.3f ms, one pass %.3f ms\n", T,
                    nd_ ? "DIFFERS from" : "bitwise equal to", nd_, a.size(), nd_ ? (", first col " + std::to_string(first / n_out) + " row " + std::to_string(first % n_out)).c_str() : "",
                    ms0 / it, ms1 / it);
        if (nd_) ++failures;
    }
    std::printf("vhead_q6k16_parity: %d differing\n", failures);
    return failures ? 1 : 0;
}
