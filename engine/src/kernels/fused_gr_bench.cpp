// src/kernels/fused_gr_bench.cpp - fused_gr_read_multi: the AMD fast kernels (STRATA_GR_FAST) against the old
// ones, bit for bit on every output (lo, rs, inject, mixed, the in-place R), and each one's time.
//
//     build/fused_gr_bench [iters] [T min] [T max] [cold sets]
// With "cold sets" > 1 it also times the read with the weights rotating over that many copies (a layer's weights are
// cold in the engine) and prints the per-stage split (norm / down / up) from the GPU stamps.
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Q8_0 (ggml reference rounding: d = amax / 127 as fp16, q = round(x / d)) of a row-major [rows][cols] bf16 matrix
static std::vector<uint8_t> q8_0_of_bf16(const std::vector<uint16_t>& w, size_t cols) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t b = 0; b < w.size() / 32; ++b) {
        float v[32], amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            uint32_t u = (uint32_t) w[b * 32 + i] << 16;
            std::memcpy(&v[i], &u, 4);
            amax = std::fmax(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        // fp16 of d
        uint32_t x; std::memcpy(&x, &d, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
        uint32_t m = x & 0x7fffffu;
        uint16_t h;
        if (e <= 0) h = (uint16_t) sign;   // flush denormals: weights here are far from them
        else if (e >= 31) h = (uint16_t) (sign | 0x7c00u);
        else h = (uint16_t) (sign | ((uint32_t) e << 10) | (m >> 13));
        uint8_t* o = &out[b * 34];
        std::memcpy(o, &h, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
    }
    (void) cols;
    return out;
}


// The Q8 read's outputs (lo, mixed, R, inject, rs, q8_1 image) hashed, T 1..8 x apply 0/1, as 0.1.74 wrote them at the q4_lite geometry (2048 / 4 / 256)
// with this file's seed, before the gate kernels' speed work (gr_down_q8_fast SOUT + L2 prefetch of the up weights, gr_up_q8_tc cp.async).  The
// Q8 read is the default on sm_80+ (STRATA_HC_Q8_TC unset / 1, STRATA_HC_Q8_BF16TC unset / 0); another geometry or mode has other hashes.
static const unsigned long long kGoldenQ8Hash[16] = {
    0x62f0aa3b37b80acaull,
    0x22e4e5236fb6bb8bull,
    0x68dbfe91cae12d0cull,
    0x1fb0fb90df1d9df0ull,
    0x83ddc843a405517eull,
    0xa52274360185cf8dull,
    0xaecedf7c7eed40d8ull,
    0xb68945ce9174012aull,
    0x387e42b313f20443ull,
    0xfd0ed6e2f079275bull,
    0xa159987cb8992867ull,
    0x7d1e412dc1491d3dull,
    0xc242d23abc76ae0bull,
    0x7d683bbd2741a9e0ull,
    0xd16ef5d3e2f11000ull,
    0x5c526d77f0140577ull};
// nullptr when the recorded hashes apply to this run, else why they do not
static const char* golden_skip_reason(int n, int hc, int lr) {
    const char* tc = std::getenv("STRATA_HC_Q8_TC");
    const char* bf = std::getenv("STRATA_HC_Q8_BF16TC");
    if (std::getenv("STRATA_BENCH_QINJ") != nullptr || std::getenv("STRATA_BENCH_MIXAPPLY") != nullptr) return "STRATA_BENCH_QINJ / MIXAPPLY: other inputs";
    {   // the hashes are of the sm_89 SASS: the compiler's fused multiply-add pairing, and so the last bit of a sum of squares, is its choice
        int dev = 0, ma = 0, mi = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || ma != 8 || mi != 9)
            return "the card is not compute capability 8.9";
    }
    // The hashes also depend on the CUDA toolkit (the compiler's fma pairing: CUDA 13.0 here) and on the host library: the inputs come from
    // std::normal_distribution, whose values differ between libstdc++, libc++ and MSVC.
#if !defined(CUDART_VERSION) || CUDART_VERSION != 13000
    return "the CUDA toolkit is not 13.0 (the recorded hashes are of its SASS)";
#elif !defined(__GLIBCXX__)
    return "the host C++ library is not libstdc++ (std::normal_distribution differs)";
#endif
    if (!(n == 2048 && hc == 4 && lr == 256)) return "the build's geometry is not q4_lite (2048 / 4 / 256)";
    if (!(tc == nullptr || std::strcmp(tc, "1") == 0 || tc[0] == '\0') || !(bf == nullptr || std::strcmp(bf, "0") == 0 || bf[0] == '\0'))
        return "STRATA_HC_Q8_TC / BF16TC select another read";
    return nullptr;
}
static bool golden_applies(int n, int hc, int lr) { return golden_skip_reason(n, hc, lr) == nullptr; }

int main(int argc, char** argv) {
    // the bench's contract is the default kernels' bitwise hashes; the split read (a default on a 12.0 card since 0.2.7) is another summation order
#if defined(_WIN32)
    if (std::getenv("STRATA_GR_V3") == nullptr) _putenv_s("STRATA_GR_V3", "0");
#else
    if (std::getenv("STRATA_GR_V3") == nullptr) setenv("STRATA_GR_V3", "0", 1);
#endif
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const int t_lo = argc > 2 ? std::atoi(argv[2]) : 1, t_hi = argc > 3 ? std::atoi(argv[3]) : 6;
    const int cold_sets = argc > 4 ? std::atoi(argv[4]) : 0;
    const int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC,
              LR = strata::core::kCompiledGeometry.hc_lr, TM = K::kFusedGrMaxT;   // the build's geometry (Flash-Next 2560/320, q4_lite 2048/256)
    {   // STRATA_BENCH_GOLDEN=1 (ctest fused_gr_q8_golden): the recorded hashes are the point of the run, so where they do not apply it is a skip (77), not a pass
        const char* why = golden_skip_reason(N, HC, LR);
        if (std::getenv("STRATA_BENCH_GOLDEN") != nullptr && (why != nullptr || t_lo > 1 || t_hi < 8)) {
            std::printf("fused_gr_bench: SKIPPED, %s\n", why != nullptr ? why : "T 1..8 is needed");
            return 77;
        }
        if (why != nullptr) std::printf("fused_gr_bench: the recorded Q8 hashes are not checked: %s\n", why);
    }
    {   // STRATA_BENCH_EXPECT_FAST=1 / 0: the run must (not) take the faster Q8 gate pair, else the test would pass on the old kernels
        const char* ex = std::getenv("STRATA_BENCH_EXPECT_FAST");
        if (ex != nullptr && ex[0] != '\0') {
            const bool want = std::atoi(ex) != 0, on = K::fused_gr_gate_fast_active();
            if (want && !K::fused_gr_gate_fast_built()) {
                std::printf("fused_gr_bench: SKIPPED, this build has no faster gate pair (it is in the q4_lite CUDA build)\n");
                return 77;
            }
            if (want != on) {
                std::printf("fused_gr_bench: FAILED, the faster gate pair was %s, the test expects it %s (STRATA_Q4_OPT / STRATA_HC_GATE_FAST / the card)\n",
                            on ? "taken" : "not taken", want ? "taken" : "not taken");
                return 1;
            }
            std::printf("fused_gr_bench: the faster gate pair is %s, as expected\n", on ? "taken" : "not taken");
        }
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    fill(R, 1.0f); fill(bo, 0.5f); fill(inj, 1.0f); fill(wn, 0.3f);
    for (auto& x : wn) x += 1.0f;
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    cudaMalloc((void**) &dR, R.size() * 4);
    cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4);
    cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dxn, (size_t) TM * D * 4);
    cudaMalloc((void**) &dlo, (size_t) TM * LR * 4);
    cudaMalloc((void**) &drs, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dio, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) TM * N * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2);
    cudaMalloc((void**) &dwu, wu.size() * 2);
    cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    int failures = 0;
    for (int T = t_lo; T <= t_hi; ++T)
        for (int apply = 0; apply < 2; ++apply)
            for (int inject = 0; inject < 2; ++inject) {
                K::FusedGrArgs a[TM];
                for (int t = 0; t < T; ++t) {
                    a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
                    a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                    a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = inject ? dwi : nullptr;
                    a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                    a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
                }
                std::vector<float> out[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(dlo, 0xff, (size_t) TM * LR * 4);
                    cudaMemset(drs, 0xff, (size_t) TM * HC * 4);
                    cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
                    cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
                    K::fused_gr_set_fast(f);
                    K::fused_gr_read_multi(a, T, dxn, s);
                    cudaStreamSynchronize(s);
                    auto& o = out[f];
                    o.resize((size_t) TM * (D + LR + HC + HC + N));
                    float* p = o.data();
                    cudaMemcpy(p, dR, (size_t) TM * D * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * D;
                    cudaMemcpy(p, dlo, (size_t) TM * LR * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * LR;
                    cudaMemcpy(p, drs, (size_t) TM * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * HC;
                    cudaMemcpy(p, dio, (size_t) TM * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * HC;
                    cudaMemcpy(p, dmix, (size_t) TM * N * 4, cudaMemcpyDeviceToHost);
                }
                const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
                double us[2] = {1e30, 1e30};
                for (int round = 0; round < 3; ++round)
                    for (int f = 0; f < 2; ++f) {
                        K::fused_gr_set_fast(f);
                        for (int i = 0; i < 20; ++i) K::fused_gr_read_multi(a, T, dxn, s);
                        cudaEventRecord(e0, s);
                        for (int i = 0; i < iters; ++i) K::fused_gr_read_multi(a, T, dxn, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        us[f] = std::fmin(us[f], 1e3 * ms / iters);
                    }
                unsigned long long h = 1469598103934665603ull;   // FNV-1a of the outputs: compare across runs (env switches)
                for (size_t b = 0; b < out[0].size() * 4; ++b) h = (h ^ ((const unsigned char*) out[0].data())[b]) * 1099511628211ull;
                std::printf("T %d apply %d inject %d | old %6.1f us  fast %6.1f us | %s | hash %016llx\n", T, apply, inject,
                            us[0], us[1], same ? "bitwise equal" : "DIFFERS", h);
                if (!same) ++failures;
            }
    {   // the Q8_0 read against the bf16 read: relative RMS error of lo / mixed / R / inject, and the q8_1 image against mixed
        const std::vector<uint8_t> qd = q8_0_of_bf16(wd, D), qu = q8_0_of_bf16(wu, LR);
        uint8_t *dqd, *dqu, *dqm, *dqi; unsigned* dcnt;
        const bool qinj = std::getenv("STRATA_BENCH_QINJ") != nullptr;   // the engine's inject rows are Q8_0 too (wi->hc_q8)
        const bool mixapply = std::getenv("STRATA_BENCH_MIXAPPLY") != nullptr;   // a different `apply` per token
        { const std::vector<uint8_t> qi = q8_0_of_bf16(wi, D); cudaMalloc((void**) &dqi, qi.size()); cudaMemcpy(dqi, qi.data(), qi.size(), cudaMemcpyHostToDevice); }
        cudaMalloc((void**) &dqd, qd.size()); cudaMemcpy(dqd, qd.data(), qd.size(), cudaMemcpyHostToDevice);
        cudaMalloc((void**) &dqu, qu.size()); cudaMemcpy(dqu, qu.data(), qu.size(), cudaMemcpyHostToDevice);
        cudaMalloc((void**) &dqm, (size_t) TM * (N / 32) * 36); cudaMalloc((void**) &dcnt, (N / 32) * 4);
        cudaMemset(dcnt, 0, (N / 32) * 4);
        for (int T = t_lo; T <= t_hi; ++T) for (int apply = 0; apply < 2; ++apply) {
            K::FusedGrArgs a[TM];
            for (int t = 0; t < T; ++t) {
                a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
                a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi;
                a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
            }
            std::vector<float> o[2];
            std::vector<uint8_t> img;
            for (int q = 0; q < 2; ++q) {
                for (int t = 0; t < T; ++t) {
                    a[t].q8_down = q ? dqd : nullptr; a[t].q8_up = q ? dqu : nullptr;
                    a[t].q8_inject = (q && qinj) ? dqi : nullptr; if (mixapply) a[t].apply = apply && (t & 1) == 0;
                    a[t].q8_mixed = (uint8_t*) dqm + (size_t) t * (N / 32) * 36; a[t].q8_cnt = dcnt;
                }
                cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(dqm, 0, (size_t) TM * (N / 32) * 36);
                K::fused_gr_read_multi(a, T, dxn, s);
                {   // a kernel that traps (0.1.66: __ldg on a __shared__ address in the Q8_0 Tensor Core reads, #6714) must fail the bench
                    cudaError_t e = cudaStreamSynchronize(s);
                    if (e == cudaSuccess) e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        std::printf("Q8 %s T %d apply %d: CUDA error %s\n", q ? "read" : "reference", T, apply, cudaGetErrorString(e));
                        ++failures;
                        std::printf("fused_gr_bench: %d differing\n", failures);
                        return 1;
                    }
                }
                o[q].resize((size_t) T * (LR + N + D + HC + HC));
                float* p = o[q].data();
                cudaMemcpy(p, dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost); p += (size_t) T * LR;
                cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost); p += (size_t) T * N;
                cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost); p += (size_t) T * D;
                cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) T * HC;
                cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);   // rs: one ulp of the sum of squares shows here
                if (q) { img.resize((size_t) T * (N / 32) * 36); cudaMemcpy(img.data(), dqm, img.size(), cudaMemcpyDeviceToHost); }
            }
            unsigned long long hq = 1469598103934665603ull;   // FNV-1a of the Q8 read's outputs and q8_1 image
            for (size_t b = 0; b < o[1].size() * 4; ++b) hq = (hq ^ ((const unsigned char*) o[1].data())[b]) * 1099511628211ull;
            for (size_t b = 0; b < img.size(); ++b) hq = (hq ^ img[b]) * 1099511628211ull;
            double num = 0, den = 0, nm = 0, dm = 0;
            for (size_t i = 0; i < (size_t) T * LR; ++i) { num += std::pow(o[1][i] - o[0][i], 2); den += std::pow(o[0][i], 2); }
            for (size_t i = (size_t) T * LR; i < (size_t) T * (LR + N); ++i) { nm += std::pow(o[1][i] - o[0][i], 2); dm += std::pow(o[0][i], 2); }
            double rn = 0;   // R (apply) and inject must be identical or close
            for (size_t i = (size_t) T * (LR + N); i < (size_t) T * (LR + N + D + HC); ++i) rn = std::fmax(rn, std::fabs(o[1][i] - o[0][i]));
            // q8_1 image: 36 bytes = half2 (d, sum) + 32 int8; dequantized against mixed
            double qn = 0, qd2 = 0;
            for (int t = 0; t < T; ++t) for (int g = 0; g < N / 32; ++g) {
                const uint8_t* b = &img[((size_t) t * (N / 32) + g) * 36];
                uint16_t h; std::memcpy(&h, b, 2);
                const uint32_t sg = (h >> 15) & 1, ex = (h >> 10) & 31, mn = h & 1023;
                const float d = (ex ? std::ldexp(1.0f + mn / 1024.0f, (int) ex - 15) : std::ldexp(mn / 1024.0f, -14)) * (sg ? -1.f : 1.f);
                for (int j = 0; j < 32; ++j) {
                    const float ref = o[1][(size_t) T * LR + (size_t) t * N + g * 32 + j];
                    qn += std::pow(d * (int8_t) b[4 + j] - ref, 2); qd2 += ref * ref;
                }
            }
            std::printf("Q8 vs bf16 T %d apply %d | rel rms lo %.4f mixed %.4f | max |dR,dinject| %.3g | q8_1 image vs mixed rel rms %.4f | hash %016llx\n", T, apply,
                        std::sqrt(num / den), std::sqrt(nm / dm), rn, std::sqrt(qn / qd2), hq);
            if (golden_applies(N, HC, LR) && T >= 1 && T <= 8 && hq != kGoldenQ8Hash[(T - 1) * 2 + apply]) {   // not bit for bit the old read
                std::printf("Q8 read T %d apply %d: hash %016llx, not the recorded %016llx\n", T, apply, hq, kGoldenQ8Hash[(T - 1) * 2 + apply]);
                ++failures;
            }
            if (!(std::sqrt(num / den) < 0.01) || !(std::sqrt(nm / dm) < 0.01)) {   // 8-bit rounding is ~0.002; a wrong read is order 1
                std::printf("Q8 vs bf16 T %d apply %d: error too large\n", T, apply);
                ++failures;
            }
        }
        {   // The sum of squares in the down kernel's staging is fused multiply-adds the compiler pairs (x*x + y*y -> fma(y, y, x*x) or
            // fma(x, x, y*y)); the two differ by an ulp for some (x, y), and rs follows.  R is zero but one (x, y) a stream, picked so that the two
            // pairings differ, T 1: only a read that pairs them as 0.1.74's did (T 1: x first) keeps this hash.  The random data above hides it
            // (a one-ulp change of one thread's partial is absorbed by a sum of 1024 squares); in the engine it flipped greedy token 35.
            static const int kProbeT[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            static const unsigned long long kProbeGolden[8] = {0x6e7dca1a975292caull, 0x3885d8d3f8ff1d87ull, 0x5c0f47d4f938b873ull, 0xdb90bf06e8167bfbull, 0x3d60c7b8a21b9927ull, 0xb400542719a0097full, 0xea944135cbfd741bull, 0x043f93c326857cb3ull};   // from the 0.1.74 kernels (T 1, 2, 6) and the plain pair at T 3-5, 7, 8 (SASS pairing equal to main's, checked)
            for (int pi = 0; pi < 8; ++pi) {
                const int PT = kProbeT[pi];
                if (PT < t_lo || PT > t_hi) continue;
                std::mt19937 prng(11);
                unsigned long long hs = 1469598103934665603ull;
                for (int round = 0; round < 16; ++round) {
                    std::vector<float> R1((size_t) PT * D, 0.0f);
                    for (int c = 0; c < HC; ++c) {
                        float x, y;
                        do {
                            x = 0.5f + (float) (prng() & 0xffff) / 65536.0f * 1.5f; y = 0.5f + (float) (prng() & 0xffff) / 65536.0f * 1.5f;
                        } while (std::fma(y, y, x * x) == std::fma(x, x, y * y));
                        for (int t = 0; t < PT; ++t) { R1[(size_t) t * D + (size_t) c * N] = x; R1[(size_t) t * D + (size_t) c * N + 1] = y; }
                    }
                    cudaMemcpy(dR, R1.data(), R1.size() * 4, cudaMemcpyHostToDevice);
                    K::FusedGrArgs a[TM];
                    for (int t = 0; t < PT; ++t) {
                        a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = 0;
                        a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                        a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi;
                        a[t].q8_down = dqd; a[t].q8_up = dqu;
                        a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC; a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
                    }
                    cudaMemset(drs, 0xff, (size_t) TM * HC * 4);
                    K::fused_gr_read_multi(a, PT, dxn, s);
                    cudaStreamSynchronize(s);
                    std::vector<float> rsv((size_t) PT * HC);
                    cudaMemcpy(rsv.data(), drs, rsv.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t b = 0; b < rsv.size() * 4; ++b) hs = (hs ^ ((const unsigned char*) rsv.data())[b]) * 1099511628211ull;
                }
                std::printf("Q8 sum-of-squares pairing probe T %d | hash %016llx\n", PT, hs);
                if (golden_applies(N, HC, LR) && hs != kProbeGolden[pi]) {
                    std::printf("Q8 sum-of-squares pairing probe T %d: hash %016llx, not the recorded %016llx\n", PT, hs, kProbeGolden[pi]);
                    ++failures;
                }
            }
        }
    }
    if (cold_sets > 1) {
        // the engine reads a different layer's weights every time: rotate over `cold_sets` copies (13 MB each)
        std::vector<uint16_t*> cwd(cold_sets), cwu(cold_sets), cwi(cold_sets);
        const std::vector<uint8_t> qd = q8_0_of_bf16(wd, D), qu = q8_0_of_bf16(wu, LR);
        std::vector<uint8_t*> cqd(cold_sets), cqu(cold_sets);
        std::vector<float*> cwn(cold_sets);
        for (int c = 0; c < cold_sets; ++c) {
            cudaMalloc((void**) &cwd[c], wd.size() * 2); cudaMemcpy(cwd[c], wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc((void**) &cwu[c], wu.size() * 2); cudaMemcpy(cwu[c], wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc((void**) &cwi[c], wi.size() * 2); cudaMemcpy(cwi[c], wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc((void**) &cqd[c], qd.size()); cudaMemcpy(cqd[c], qd.data(), qd.size(), cudaMemcpyHostToDevice);
            cudaMalloc((void**) &cqu[c], qu.size()); cudaMemcpy(cqu[c], qu.data(), qu.size(), cudaMemcpyHostToDevice);
            cudaMalloc((void**) &cwn[c], wn.size() * 4); cudaMemcpy(cwn[c], wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
        }
        uint8_t* dqm; unsigned* dcnt;   // the q8_1 image of mixed (STRATA_QFUSE_HC) as the engine asks for it
        cudaMalloc((void**) &dqm, (size_t) TM * (N / 32) * 36); cudaMalloc((void**) &dcnt, (N / 32) * 4);
        cudaMemset(dcnt, 0, (N / 32) * 4);
        const bool with_q = std::getenv("STRATA_BENCH_QMIXED") != nullptr;
        unsigned long long* dst;
        cudaMalloc((void**) &dst, (size_t) iters * 4 * 8);
        std::vector<unsigned long long> hst((size_t) iters * 4);
        std::vector<K::FusedGrArgs> as((size_t) cold_sets * 8);
        for (int T = t_lo; T <= t_hi; ++T) for (int f = 0; f < 3; ++f) {
            K::fused_gr_set_fast(f == 1);
            for (int c = 0; c < cold_sets; ++c)
                for (int t = 0; t < T; ++t) {
                    K::FusedGrArgs& a = as[(size_t) c * 8 + t];
                    a = K::FusedGrArgs();
                    a.R = dR + (size_t) t * D; a.R_out = dR + (size_t) t * D; a.apply = 1;
                    a.bo_prev = dbo + (size_t) t * N; a.inj_prev = dinj + (size_t) t * HC;
                    a.w_norm = cwn[c]; a.w_down = cwd[c]; a.w_up = cwu[c]; a.w_inject = cwi[c];
                    if (with_q) { a.q8_mixed = dqm + (size_t) t * (N / 32) * 36; a.q8_cnt = dcnt; }
                    if (f == 2) { a.q8_down = cqd[c]; a.q8_up = cqu[c]; }
                    a.lo = dlo + (size_t) t * LR; a.rs = drs + (size_t) t * HC;
                    a.inject_out = dio + (size_t) t * HC; a.mixed = dmix + (size_t) t * N;
                }
            for (int rep = 0; rep < 2; ++rep) {
                for (int i = 0; i < iters; ++i) {
                    K::gpu_stamp(dst, i * 4, s);
                    K::fused_gr_read_multi(&as[(size_t) (i % cold_sets) * 8], T, dxn, s, dst, i * 4 + 1);
                    K::gpu_stamp(dst, i * 4 + 3, s);
                }
                cudaStreamSynchronize(s);
            }
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) K::fused_gr_read_multi(&as[(size_t) (i % cold_sets) * 8], T, dxn, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaMemcpy(hst.data(), dst, hst.size() * 8, cudaMemcpyDeviceToHost);
            // stamps: 0 start, 1 after norm, 2 after down, 3 after up (a ~1-2 us stamp kernel between each)
            std::vector<double> n_, d_, u_;
            for (int i = 1; i < iters; ++i) {
                const unsigned long long* p = &hst[(size_t) i * 4];
                n_.push_back((double) (p[1] - p[0])); d_.push_back((double) (p[2] - p[1])); u_.push_back((double) (p[3] - p[2]));
            }
            auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2] / 1e3; };
            std::printf("COLD(%d sets) fast %d T %d | read %6.1f us (events) | stamps median: norm %5.1f down %5.1f up %5.1f us (incl. a stamp kernel each)\n",
                        cold_sets, f, T, 1e3 * ms / iters, med(n_), med(d_), med(u_));
        }
    }
    std::printf("fused_gr_bench: %d differing\n", failures);
    return failures ? 1 : 0;
}
