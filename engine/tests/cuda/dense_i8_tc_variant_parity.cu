// tests/cuda/dense_i8_tc_variant_parity.cu - the decode INT8 TC kernel's variants give the same bits.
//
// dense_i8_tc_mmvq has a register-prefetch form (STRATA_I8TC_PF) and a 4-warp form (STRATA_I8TC_W4, 9..16 columns); both
// keep every sub-block's fmaf chain and the final sum order, so their outputs must be bitwise the plain kernel's.  This
// test runs every variant on the Qwen4-35B-A3B UD-IQ4_XS dense shapes (and a ragged row count) for T = 1..16 and
// compares the outputs bit for bit.  Exit 77 (skip) below sm_80.
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
        std::fprintf(stderr, "dense_i8_tc_variant_parity: %s: %s\n", w, cudaGetErrorString(e));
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
    if (mj < 8) { std::printf("dense_i8_tc_variant_parity: needs sm_80+, skipped\n"); return 77; }
    struct S { int type, in, out; } shapes[] = {
        {13, 2048, 8192}, {13, 2048, 4096}, {8, 2048, 8192}, {8, 4096, 2048}, {8, 512, 2048}, {14, 2048, 4096},
        {12, 2048, 1040}, {23, 2048, 1040}, {8, 2048, 1048}};   // (the last three: other formats, a ragged row tile)
    // {pf, w4, ring stages}: the last three are dec2's cp.async ring (STRATA_I8TC_RING) with the default W4 choice
    const int variants[7][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, -1, 2}, {1, -1, 3}, {1, -1, 4}};
    constexpr int NV = 7;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(11);
    int bad = 0, runs = 0;
    for (const S& c : shapes) {
        std::vector<uint8_t> w;
        fill(c.type, c.in, c.out, w, rng);
        void* dw = nullptr;
        ck(cudaMalloc(&dw, w.size()), "w");
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w copy");
        std::vector<float> x((size_t) 16 * c.in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        float* xf = nullptr;
        void* xq = nullptr;
        float* y = nullptr;
        ck(cudaMalloc(&xf, x.size() * 4), "x");
        ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.in, 16)), "xq");
        K::quantize_q8_1_rows(xf, 16, c.in, xq, s);
        ck(cudaMalloc(&y, (size_t) 16 * c.out * 4), "y");
        if (std::getenv("I8TC_TIME") != nullptr) {   // dec2: time a call (8 weight copies in turn, so L2 does not hold them)
            void* cp[8];
            for (int i = 0; i < 8; ++i) { ck(cudaMalloc(&cp[i], w.size()), "cp"); ck(cudaMemcpy(cp[i], w.data(), w.size(), cudaMemcpyHostToDevice), "cp"); }
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            const int Ts[] = {1, 9, 16};
            std::printf("type %2d %4d -> %5d:", c.type, c.in, c.out);
            for (int T : Ts) {
                std::printf("  T%-2d", T);
                for (int v = 0; v < NV; ++v) {
                    K::dense_i8_tc_set_decode_variant(variants[v][0], variants[v][1]);
                    K::dense_i8_tc_set_decode_ring(variants[v][2]);
                    for (int i = 0; i < 16; ++i) K::dense_i8_tc_mmvq(c.type, cp[i & 7], xq, y, c.in, c.out, T, s);
                    const int it = 400;
                    ck(cudaEventRecord(e0, s), "rec");
                    for (int i = 0; i < it; ++i) K::dense_i8_tc_mmvq(c.type, cp[i & 7], xq, y, c.in, c.out, T, s);
                    ck(cudaEventRecord(e1, s), "rec"); ck(cudaEventSynchronize(e1), "sync");
                    float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                    std::printf(" %5.1f", 1000.f * ms / it);
                }
            }
            std::printf("   (us a call; pf/w4 00 10 01 11, ring 2 3 4)\n");
            for (int i = 0; i < 8; ++i) cudaFree(cp[i]);
            cudaFree(dw); cudaFree(xf); cudaFree(xq); cudaFree(y);
            continue;
        }
        for (int T = 1; T <= 16; ++T) {
            std::vector<float> ref((size_t) T * c.out), got((size_t) T * c.out);
            for (int v = 0; v < NV; ++v) {
                K::dense_i8_tc_set_decode_variant(variants[v][0], variants[v][1]);
                K::dense_i8_tc_set_decode_ring(variants[v][2]);
                ck(cudaMemsetAsync(y, 0xff, (size_t) T * c.out * 4, s), "memset");
                if (!K::dense_i8_tc_mmvq(c.type, dw, xq, y, c.in, c.out, T, s)) {
                    std::fprintf(stderr, "type %d %dx%d T%d: not launched\n", c.type, c.in, c.out, T);
                    return 1;
                }
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(v == 0 ? ref.data() : got.data(), y, ref.size() * 4, cudaMemcpyDeviceToHost), "y copy");
                if (v == 0) continue;
                ++runs;
                size_t diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += std::memcmp(&ref[i], &got[i], 4) != 0;
                if (diff) {
                    std::fprintf(stderr, "FAIL type %d %d->%d T%d pf %d w4 %d ring %d: %zu of %zu outputs differ\n", c.type, c.in,
                                 c.out, T, variants[v][0], variants[v][1], variants[v][2], diff, ref.size());
                    ++bad;
                }
            }
        }
        cudaFree(dw); cudaFree(xf); cudaFree(xq); cudaFree(y);
    }
    K::dense_i8_tc_set_decode_variant(-1, -1);
    K::dense_i8_tc_set_decode_ring(-1);
    std::printf("dense_i8_tc_variant_parity: %d variant runs, %d differ\n", runs, bad);
    return bad ? 1 : 0;
}
