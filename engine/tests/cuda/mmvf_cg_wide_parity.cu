// tests/cuda/mmvf_cg_wide_parity.cu - cuda/wide64: bf16_gemv_fp32_mmvf_multi at 17..kWindowMaxT activation rows, whose whole
// groups of 16 rows now run in one launch (blockIdx.y the group).  The reference is the rows cut into calls of 16 (what a
// 16-row window does) and every row alone: bit for bit.  Shapes: rows kernel (n_out >= 64) and the multi kernel (n_out < 64,
// the shared expert's gate), a strided ldx / ldy.  MMVF_CG_TIME=1: us a call at T 64, one call vs pieces of 16.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "mmvf_cg_wide_parity: %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

int main() {
    if (K::kWindowMaxT <= 16) { std::printf("mmvf_cg_wide_parity: a %d-row build, skipped\n", K::kWindowMaxT); return 77; }
    struct S { int in, out, ldx_pad, ldy_pad; } shapes[] = {
        {2048, 256, 0, 0}, {2048, 64, 0, 0}, {2048, 1, 0, 0}, {2048, 32, 0, 0}, {2048, 1040, 0, 0}, {2048, 2048, 0, 0},
        {2560, 256, 0, 0}, {512, 128, 0, 0}, {2048, 256, 8, 4}, {2048, 1, 0, 7}};
    const int Ts[] = {17, 20, 31, 32, 33, 40, 47, 48, 49, 57, 63, 64};
    const int TMAX = K::kWindowMaxT;
    const bool timing = std::getenv("MMVF_CG_TIME") != nullptr;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(29);
    int bad = 0, runs = 0;
    for (const S& c : shapes) {
        const int64_t ldx = c.in + c.ldx_pad, ldy = c.out + c.ldy_pad;
        std::vector<uint16_t> w((size_t) c.in * c.out);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : w) { float f = 0.02f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
        std::vector<float> x((size_t) TMAX * ldx);
        for (auto& v : x) v = nd(rng);
        uint16_t* dw; float* dx; float* dy;
        ck(cudaMalloc(&dw, w.size() * 2), "w"); ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "w");
        ck(cudaMalloc(&dx, x.size() * 4), "x"); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        const size_t ny = (size_t) TMAX * ldy;
        ck(cudaMalloc(&dy, ny * 4), "y");
        auto run = [&](int t0, int tn) {
            K::bf16_gemv_fp32_mmvf_multi(dx + (size_t) t0 * ldx, ldx, dw, dy + (size_t) t0 * ldy, ldy, c.in, c.out, tn, s);
        };
        if (timing && TMAX >= 64) {
            cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            std::printf("%4d -> %4d:", c.in, c.out);
            for (int form = 0; form < 2; ++form) {
                auto call = [&]() { if (form == 0) run(0, 64); else for (int t0 = 0; t0 < 64; t0 += 16) run(t0, 16); };
                for (int i = 0; i < 16; ++i) call();
                const int it = 300;
                ck(cudaEventRecord(e0, s), "rec");
                for (int i = 0; i < it; ++i) call();
                ck(cudaEventRecord(e1, s), "rec"); ck(cudaEventSynchronize(e1), "sync");
                float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                std::printf("  T64 %s %6.1f", form ? "x16" : "one", 1000.f * ms / it);
            }
            std::printf("  (us)\n");
        }
        for (int T : Ts) {
            if (T > TMAX) continue;
            const size_t n = (size_t) T * ldy;
            std::vector<float> wide(n), r16(n), r1(n);
            ck(cudaMemsetAsync(dy, 0xff, ny * 4, s), "ms"); run(0, T); ck(cudaStreamSynchronize(s), "run");
            ck(cudaMemcpy(wide.data(), dy, n * 4, cudaMemcpyDeviceToHost), "cp");
            ck(cudaMemsetAsync(dy, 0xff, ny * 4, s), "ms");
            for (int t0 = 0; t0 < T; t0 += 16) run(t0, std::min(16, T - t0));
            ck(cudaStreamSynchronize(s), "run"); ck(cudaMemcpy(r16.data(), dy, n * 4, cudaMemcpyDeviceToHost), "cp");
            ck(cudaMemsetAsync(dy, 0xff, ny * 4, s), "ms");
            for (int t0 = 0; t0 < T; ++t0) run(t0, 1);
            ck(cudaStreamSynchronize(s), "run"); ck(cudaMemcpy(r1.data(), dy, n * 4, cudaMemcpyDeviceToHost), "cp");
            size_t d16 = 0, d1 = 0;
            for (int t = 0; t < T; ++t)
                for (int o = 0; o < c.out; ++o) {
                    const size_t i = (size_t) t * ldy + o;
                    d16 += std::memcmp(&wide[i], &r16[i], 4) != 0; d1 += std::memcmp(&wide[i], &r1[i], 4) != 0;
                }
            size_t pad = 0;   // the padding between rows stays untouched
            for (int t = 0; t < T; ++t) for (int64_t o = c.out; o < ldy; ++o) pad += std::memcmp(&wide[(size_t) t * ldy + o], &r16[(size_t) t * ldy + o], 4) != 0;
            runs += 2;
            if (d16 || d1 || pad) {
                std::fprintf(stderr, "FAIL %d->%d ldx %lld ldy %lld T%d: %zu (vs 16) / %zu (vs 1) of %zu differ, pad %zu\n", c.in, c.out,
                             (long long) ldx, (long long) ldy, T, d16, d1, (size_t) T * c.out, pad);
                bad += (d16 != 0) + (d1 != 0) + (pad != 0);
            }
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }
    std::printf("mmvf_cg_wide_parity: %d comparisons (T 17..%d vs pieces of 16 and rows of 1), %d differ\n", runs, TMAX, bad);
    return bad ? 1 : 0;
}
