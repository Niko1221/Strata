// tests/cuda/dense_i8_tc_wide_parity.cu - cuda/wide64-exact: the decode INT8 TC GEMV at 17..kWindowMaxT columns.
//
// The reference for a window wider than 16 is the window cut into columns of 16 (the 9..16-column calls): every output
// (row, token) of dense_i8_tc_decode_ksplit_kernel is its own chain, so the wide call must give every column those bits,
// and the bits of that column alone.  Qwen4-35B-A3B UD-IQ4_XS dense shapes and others, with and without the prefetch.
// I8TC_TIME=1: us a call, one call vs columns of 16, at T 16 / 32 / 48 / 64.  dec2: every variant of the 17..64-column
// ring (dense_i8_tc_set_decode_ringw: 0 = the ksplit kernel, RT * 10 + STG) against the same references, and timed.  Exit 77 below sm_80 or in a <= 16-row build.
#include "strata/kernels/dense_i8_tc.hpp"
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
constexpr int kRingw[] = {0, 12, 13, 22, 23, 42};   // dec2: 0 = the ksplit kernel; RT * 10 + STG

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dense_i8_tc_wide_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t h(float v) { return __half_as_ushort(__float2half_rn(v)); }

// random blocks with sane fp16 scales: the scale offsets of each format's block
void fill(int type, int n_in, int n_out, std::vector<uint8_t>& w, std::mt19937& rng) {
    const size_t rb = K::iq_row_bytes(type, n_in);
    w.resize(rb * (size_t) n_out);
    for (auto& b : w) b = (uint8_t) (rng() & 0xffu);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    const int bel = type == 8 ? 32 : 256;
    const size_t bpb = rb / (size_t) (n_in / bel);
    for (size_t k = 0; k < w.size() / bpb; ++k) {
        uint8_t* p = w.data() + k * bpb;
        const uint16_t d = h(ud(rng)), m = h(ud(rng));
        if (type == 14) { std::memcpy(p + 208, &d, 2); continue; }   // Q6_K: d last
        std::memcpy(p, &d, 2);
        if (type == 12 || type == 13) std::memcpy(p + 2, &m, 2);   // Q4_K / Q5_K: dmin
    }
}

}  // namespace

int main() {
    int dev = 0, mj = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    if (mj < 8) { std::printf("dense_i8_tc_wide_parity: needs sm_80+, skipped\n"); return 77; }
    if (K::kWindowMaxT <= 16) { std::printf("dense_i8_tc_wide_parity: a %d-row build, skipped\n", K::kWindowMaxT); return 77; }
    struct S { int type, in, out; } shapes[] = {
        {13, 2048, 8192}, {13, 2048, 4096}, {8, 2048, 8192}, {8, 4096, 2048}, {8, 2048, 512}, {8, 512, 2048},
        {14, 2048, 4096}, {23, 2048, 1040}, {8, 2048, 1048}};   // Qwen4 UD-IQ4_XS dense shapes, other formats, a ragged tile
    const int Ts[] = {17, 20, 24, 31, 32, 33, 40, 47, 48, 57, 63, 64};
    const int TMAX = K::kWindowMaxT;
    const bool timing = std::getenv("I8TC_TIME") != nullptr;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(17);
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
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.in, TMAX)), "xq");
        K::quantize_q8_1_rows(xf, TMAX, c.in, xq, s);
        ck(cudaMalloc(&y, (size_t) TMAX * c.out * 4), "y");
        const size_t xblk = (size_t) (c.in / 32) * 36;   // one column's q8_1 blocks (the kernel reads column t at t * n_in / 32)
        auto run = [&](int t0, int tn, float* dst) {   // columns [t0, t0 + tn) into dst (column-major, n_out a column)
            if (!K::dense_i8_tc_mmvq(c.type, dw, (const uint8_t*) xq + (size_t) t0 * xblk, dst, c.in, c.out, tn, s)) {
                std::fprintf(stderr, "type %d %dx%d T%d: not launched\n", c.type, c.in, c.out, tn);
                std::exit(1);
            }
        };
        if (timing) {   // us a call: the window in one call vs cut into columns of 16 (8 weight copies, so L2 does not hold them)
            void* cp[8];
            for (int i = 0; i < 8; ++i) { ck(cudaMalloc(&cp[i], w.size()), "cp"); ck(cudaMemcpy(cp[i], w.data(), w.size(), cudaMemcpyHostToDevice), "cp"); }
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
          for (int rw : kRingw) {
            if (rw != 0 && c.type != 8 && c.type != 13) continue;
            K::dense_i8_tc_set_decode_ringw(rw);
            std::printf("type %2d %4d -> %5d rw %2d:", c.type, c.in, c.out, rw);
            for (int T : {16, 32, 48, 64}) {
                if (T > TMAX) continue;
                for (int form = 0; form < 2; ++form) {
                    if (form == 1 && rw != 0) continue;
                    auto call = [&](int i) {
                        if (form == 0) { K::dense_i8_tc_mmvq(c.type, cp[i & 7], xq, y, c.in, c.out, T, s); return; }
                        for (int t0 = 0; t0 < T; t0 += 16)
                            K::dense_i8_tc_mmvq(c.type, cp[i & 7], (const uint8_t*) xq + (size_t) t0 * xblk, y + (size_t) t0 * c.out, c.in, c.out, std::min(16, T - t0), s);
                    };
                    for (int i = 0; i < 16; ++i) call(i);
                    const int it = 200;
                    ck(cudaEventRecord(e0, s), "rec");
                    for (int i = 0; i < it; ++i) call(i);
                    ck(cudaEventRecord(e1, s), "rec"); ck(cudaEventSynchronize(e1), "sync");
                    float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                    std::printf("  T%d %s %6.1f", T, form ? "x16" : "one", 1000.f * ms / it);
                }
            }
            std::printf("  (us)\n");
          }
            K::dense_i8_tc_set_decode_ringw(-1);
            for (int i = 0; i < 8; ++i) cudaFree(cp[i]);
            cudaFree(dw); cudaFree(xf); cudaFree(xq); cudaFree(y);
            continue;
        }
        for (int rw : kRingw)
        for (int pf = 0; pf < 2; ++pf) {
            if (rw != 0 && (pf == 0 || (c.type != 8 && c.type != 13))) continue;   // the ring: Q8_0 / Q5_K, PF's configuration
            K::dense_i8_tc_set_decode_ringw(rw);
            K::dense_i8_tc_set_decode_variant(pf, -1);
            for (int T : Ts) {
                if (T > TMAX) continue;
                const size_t n = (size_t) T * c.out;
                std::vector<float> wide(n), ref16(n), ref1(n);
                ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
                run(0, T, y);
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(wide.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
                ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
                for (int t0 = 0; t0 < T; t0 += 16) run(t0, std::min(16, T - t0), y + (size_t) t0 * c.out);   // the reference
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(ref16.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
                ck(cudaMemsetAsync(y, 0xff, n * 4, s), "memset");
                for (int t0 = 0; t0 < T; ++t0) run(t0, 1, y + (size_t) t0 * c.out);   // every column alone
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(ref1.data(), y, n * 4, cudaMemcpyDeviceToHost), "y copy");
                size_t d16 = 0, d1 = 0;
                for (size_t i = 0; i < n; ++i) { d16 += std::memcmp(&wide[i], &ref16[i], 4) != 0; d1 += std::memcmp(&wide[i], &ref1[i], 4) != 0; }
                runs += 2;
                if (d16 || d1) {
                    std::fprintf(stderr, "FAIL type %d %d->%d T%d pf %d rw %d: %zu (vs columns of 16) / %zu (vs one column) of %zu differ\n",
                                 c.type, c.in, c.out, T, pf, rw, d16, d1, n);
                    bad += (d16 != 0) + (d1 != 0);
                }
            }
        }
        cudaFree(dw); cudaFree(xf); cudaFree(xq); cudaFree(y);
    }
    K::dense_i8_tc_set_decode_variant(-1, -1);
    K::dense_i8_tc_set_decode_ringw(-1);
    std::printf("dense_i8_tc_wide_parity: %d comparisons (T 17..%d vs columns of 16 and of 1), %d differ\n", runs, TMAX, bad);
    return bad ? 1 : 0;
}
