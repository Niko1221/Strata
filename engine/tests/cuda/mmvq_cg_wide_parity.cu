// tests/cuda/mmvq_cg_wide_parity.cu - cuda/wide64: native_mmvq at 17..kWindowMaxT columns for the small_mmvq formats
// (Q8_0, Q4_0, Q5_0), whose whole groups of 8 columns now run in one launch (blockIdx.y the group).
//
// The reference for a window wider than 16 is the window cut into columns of 16 (the calls a 16-row window makes); every
// column of native_mmvq_multi_kernel is the single-column result, so the wide call must equal both the pieces of 16 and
// every column alone, bit for bit.  Shapes below 1024 outputs (the dp4a path; 1024 and up take the INT8 TC kernel).
// MMVQ_CG_TIME=1: us a call, one call vs pieces of 16, at T 32 / 64.  Exit 77 in a <= 16-row build.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_cg_wide_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

// random 32-element blocks with a sane fp16 scale first (Q8_0 34 B, Q4_0 18 B, Q5_0 22 B)
void fill(int type, int n_in, int n_out, std::vector<uint8_t>& w, std::mt19937& rng) {
    const size_t bpb = type == 8 ? 34 : type == 2 ? 18 : 22;
    w.resize(bpb * (size_t) (n_in / 32) * (size_t) n_out);
    for (auto& b : w) b = (uint8_t) (rng() & 0xffu);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (size_t k = 0; k < w.size() / bpb; ++k) {
        const uint16_t d = __half_as_ushort(__float2half_rn(ud(rng)));
        std::memcpy(w.data() + k * bpb, &d, 2);
    }
}

}  // namespace

int main() {
    if (K::kWindowMaxT <= 16) { std::printf("mmvq_cg_wide_parity: a %d-row build, skipped\n", K::kWindowMaxT); return 77; }
    struct S { int type, in, out; } shapes[] = {
        {8, 2048, 512}, {8, 2048, 256}, {8, 4096, 512}, {8, 512, 512}, {8, 2048, 1000}, {2, 2048, 512}, {2, 2048, 2048},
        {6, 2048, 512}};
    const int Ts[] = {17, 18, 23, 24, 25, 31, 32, 33, 40, 41, 47, 48, 49, 57, 63, 64};
    const int TMAX = K::kWindowMaxT;
    const bool timing = std::getenv("MMVQ_CG_TIME") != nullptr;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(23);
    int bad = 0, runs = 0;
    for (const S& c : shapes) {
        std::vector<uint8_t> w;
        fill(c.type, c.in, c.out, w, rng);
        void* dw = nullptr;
        ck(cudaMalloc(&dw, w.size()), "w");
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w copy");
        std::vector<float> x((size_t) TMAX * c.in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        float* xf = nullptr;
        void* xq = nullptr;
        float* y = nullptr;
        ck(cudaMalloc(&xf, x.size() * 4), "x");
        ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, (size_t) TMAX * (c.in / 32) * 36), "xq");
        K::quantize_q8_1_rows(xf, TMAX, c.in, xq, s);
        ck(cudaMalloc(&y, (size_t) TMAX * c.out * 4), "y");
        const size_t xblk = (size_t) (c.in / 32) * 36;
        auto run = [&](int t0, int tn, float* dst) {
            K::native_mmvq(c.type, dw, (const uint8_t*) xq + (size_t) t0 * xblk, dst, c.in, c.out, tn, s);
        };
        if (timing) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            std::printf("type %d %4d -> %4d:", c.type, c.in, c.out);
            for (int T : {16, 32, 64}) {
                if (T > TMAX) continue;
                for (int form = 0; form < 2; ++form) {
                    auto call = [&]() {
                        if (form == 0) { run(0, T, y); return; }
                        for (int t0 = 0; t0 < T; t0 += 16) run(t0, std::min(16, T - t0), y + (size_t) t0 * c.out);
                    };
                    for (int i = 0; i < 16; ++i) call();
                    const int it = 300;
                    ck(cudaEventRecord(e0, s), "rec");
                    for (int i = 0; i < it; ++i) call();
                    ck(cudaEventRecord(e1, s), "rec"); ck(cudaEventSynchronize(e1), "sync");
                    float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                    std::printf("  T%d %s %6.1f", T, form ? "x16" : "one", 1000.f * ms / it);
                }
            }
            std::printf("  (us)\n");
        }
        for (int T : Ts) {
            if (T > TMAX) continue;
            const size_t n = (size_t) T * c.out;
            std::vector<float> wide(n), ref16(n), ref1(n);
            ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
            run(0, T, y);
            ck(cudaStreamSynchronize(s), "run");
            ck(cudaMemcpy(wide.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
            ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
            for (int t0 = 0; t0 < T; t0 += 16) run(t0, std::min(16, T - t0), y + (size_t) t0 * c.out);
            ck(cudaStreamSynchronize(s), "run");
            ck(cudaMemcpy(ref16.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
            ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
            for (int t0 = 0; t0 < T; ++t0) run(t0, 1, y + (size_t) t0 * c.out);
            ck(cudaStreamSynchronize(s), "run");
            ck(cudaMemcpy(ref1.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
            size_t d16 = 0, d1 = 0;
            for (size_t i = 0; i < n; ++i) { d16 += std::memcmp(&wide[i], &ref16[i], 4) != 0; d1 += std::memcmp(&wide[i], &ref1[i], 4) != 0; }
            runs += 2;
            if (d16 || d1) {
                std::fprintf(stderr, "FAIL type %d %d->%d T%d: %zu (vs pieces of 16) / %zu (vs one column) of %zu differ\n",
                             c.type, c.in, c.out, T, d16, d1, n);
                bad += (d16 != 0) + (d1 != 0);
            }
        }
        cudaFree(dw); cudaFree(xf); cudaFree(xq); cudaFree(y);
    }
    std::printf("mmvq_cg_wide_parity: %d comparisons (T 17..%d vs pieces of 16 and columns of 1), %d differ\n", runs, TMAX, bad);
    return bad ? 1 : 0;
}
