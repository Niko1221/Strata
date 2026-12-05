// src/kernels/hc_wide_parity.cpp - the Q8_0 hyper-connection read of 9..16 tokens (fused_gr_read_multi's wide path, a
// build with a window wider than 8: the up step in one pass) against the read it replaces, the slices of 8 + (T - 8)
// tokens, memcmp (the repo rule: bitwise against the kernel replaced at the same T).
//
// The compiled geometry, Q8_0 down / up / inject projections, the pending write applied and the inject rows on (as the
// verifier's layer reads call it), the q8_1 image of `mixed` written by the read.  Every output of the wide call (mixed,
// the written R, the inject outputs, rs, the q8_1 bytes) must equal the slices' bit for bit, for T = 9..max.  Shown too,
// not a gate: whether the multi-token reads equal the one-token reads (nvcc contracts the norm's sum of squares per
// instance, so the 2..8-token kernels differ from the one-token kernel by an ulp).
// Then the time of one wide read against two slice reads (8 + T - 8 tokens), the path a wider window took before.
// Where the wide path is not built or not on (STRATA_HC_WIDE=0, another card) the comparison still holds (slices).
// GPU, synthetic, no model.
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr int D = N * HC;
constexpr int TM = k::kFusedGrWideT;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dev(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 256), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return static_cast<T*>(p);
}
std::vector<uint8_t> q8_rows(size_t rows, size_t cols, std::mt19937& g) {
    std::vector<uint8_t> o(rows * cols / 32 * 34);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> du(0.002f, 0.02f);
    for (size_t b = 0; b < rows * cols / 32; ++b) {
        const __half h = __float2half(du(g));
        uint16_t u; std::memcpy(&u, &h, 2);
        o[b * 34] = (uint8_t) (u & 255u); o[b * 34 + 1] = (uint8_t) (u >> 8);
        for (int i = 0; i < 32; ++i) o[b * 34 + 2 + i] = (uint8_t) (int8_t) qi(g);
    }
    return o;
}
}  // namespace

int main() {
    std::mt19937 g(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (float& x : R) x = nd(g);
    for (float& x : bo) x = 0.5f * nd(g);
    for (float& x : inj) x = nd(g);
    for (float& x : wn) x = 1.0f + 0.1f * nd(g);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (uint16_t& x : wi) { const float f = 0.01f * nd(g); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    const std::vector<uint8_t> qd = q8_rows(LR, D, g), qu = q8_rows(D, LR, g), qi = q8_rows(HC, D, g);
    float *dR = dev(R), *dbo = dev(bo), *dinj = dev(inj), *dwn = dev(wn);
    uint16_t* dwi = dev(wi);
    uint8_t *dqd = dev(qd), *dqu = dev(qu), *dqi = dev(qi);
    float *dlo, *drs, *dio, *dmix, *dxn;
    uint8_t* dqm;
    unsigned* dcnt;
    ck(cudaMalloc((void**) &dlo, (size_t) TM * LR * 4), "lo"); ck(cudaMalloc((void**) &drs, (size_t) TM * HC * 4), "rs");
    ck(cudaMalloc((void**) &dio, (size_t) TM * HC * 4), "io"); ck(cudaMalloc((void**) &dmix, (size_t) TM * N * 4), "mix");
    ck(cudaMalloc((void**) &dxn, (size_t) TM * D * 4), "xn");
    ck(cudaMalloc((void**) &dqm, (size_t) TM * (N / 32) * 36), "qm"); ck(cudaMalloc((void**) &dcnt, (N / 32) * 4), "cnt");
    ck(cudaMemset(dcnt, 0, (N / 32) * 4), "cnt0");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    k::FusedGrArgs a[TM];
    for (int t = 0; t < TM; ++t) {
        a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
        a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
        a[t].w_norm = dwn; a[t].w_inject = dwi;
        a[t].q8_down = dqd; a[t].q8_up = dqu; a[t].q8_inject = dqi;
        a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
        a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        a[t].q8_mixed = dqm + (size_t) t * (N / 32) * 36; a[t].q8_cnt = dcnt;
    }
    auto collect = [&](int T, std::vector<uint8_t>& out) {
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaGetLastError(), "kernel");
        const size_t nb = (size_t) T * ((size_t) N * 4 + (size_t) D * 4 + (size_t) HC * 8 + (size_t) (N / 32) * 36);
        out.resize(nb);
        uint8_t* p = out.data();
        ck(cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * N * 4;
        ck(cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * D * 4;
        ck(cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * HC * 4;
        ck(cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * HC * 4;
        ck(cudaMemcpy(p, dqm, (size_t) T * (N / 32) * 36, cudaMemcpyDeviceToHost), "d2h");
    };
    auto reset = [&]() {
        ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
        ck(cudaMemset(dmix, 0, (size_t) TM * N * 4), "m"); ck(cudaMemset(dio, 0, (size_t) TM * HC * 4), "i");
        ck(cudaMemset(drs, 0, (size_t) TM * HC * 4), "r"); ck(cudaMemset(dqm, 0, (size_t) TM * (N / 32) * 36), "q");
    };
    int failures = 0;
    {   // the existing read: two one-token passes against each other, and T = 2..8 against the one-token reads
        std::vector<uint8_t> r1, r2;
        reset(); for (int t = 0; t < 8; ++t) k::fused_gr_read_multi(&a[t], 1, dxn, s); collect(8, r1);
        reset(); for (int t = 0; t < 8; ++t) k::fused_gr_read_multi(&a[t], 1, dxn, s); collect(8, r2);
        std::printf("one-token read run twice: %s\n", r1 == r2 ? "bitwise equal" : "DIFFERS");
        {   // the down kernel's outputs (part, ssg in the scratch) for T = 2 against one-token calls
            constexpr int NKC = 8, PRR = LR + HC;   // q4_lite: D / 1024 chunks
            const int T = 2;
            std::vector<float> p1((size_t) T * NKC * PRR), s1((size_t) T * NKC), pm((size_t) T * NKC * PRR), sm((size_t) T * NKC);
            for (int t = 0; t < T; ++t) {
                reset(); k::fused_gr_read_multi(&a[t], 1, dxn, s); ck(cudaStreamSynchronize(s), "s");
                cudaMemcpy(p1.data() + (size_t) t * NKC * PRR, dxn, (size_t) NKC * PRR * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(s1.data() + (size_t) t * NKC, dxn + (size_t) NKC * PRR, NKC * 4, cudaMemcpyDeviceToHost);
            }
            reset(); k::fused_gr_read_multi(a, T, dxn, s); ck(cudaStreamSynchronize(s), "s");
            cudaMemcpy(pm.data(), dxn, pm.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(sm.data(), dxn + (size_t) T * NKC * PRR, sm.size() * 4, cudaMemcpyDeviceToHost);
            int dp = 0, ds = 0;
            for (size_t i = 0; i < pm.size(); ++i) dp += std::memcmp(&pm[i], &p1[i], 4) != 0;
            for (size_t i = 0; i < sm.size(); ++i) { if (std::memcmp(&sm[i], &s1[i], 4) != 0) { ++ds; std::printf("  ssg[%zu] %.9g vs %.9g\n", i, s1[i], sm[i]); } }
            std::printf("T 2 down kernel: part %d of %zu differ, ssg %d of %zu differ\n", dp, pm.size(), ds, sm.size());
        }
        for (int T = 2; T <= 8; ++T) {
            std::vector<uint8_t> o1, om;
            reset(); for (int t = 0; t < T; ++t) k::fused_gr_read_multi(&a[t], 1, dxn, s); collect(T, o1);
            reset(); k::fused_gr_read_multi(a, T, dxn, s); collect(T, om);
            std::printf("existing multi read T %d: %s the one-token reads (shown, not a gate)\n", T, o1 == om ? "bitwise equal to" : "differs from");
        }
    }
    const char* t0e = std::getenv("HCW_T0");   // the first T of the wide section (profiling one width: HCW_T0=64)
    const int T0 = t0e != nullptr && std::atoi(t0e) >= 9 ? std::atoi(t0e) : 9;
    for (int T = T0; T <= TM; ++T) {
        std::vector<uint8_t> one, wide, sl;
        reset();
        for (int t = 0; t < T; ++t) k::fused_gr_read_multi(&a[t], 1, dxn, s);
        collect(T, one);
        // the reference: slices of 8 (each a read of <= 8 tokens: the narrow kernels, never a wide path); above 16 tokens
        // also the window contract's pieces of 16 (each the 9..16 wide read)
        auto pieces = [&](int P) {
            for (int c0 = 0; c0 < T; c0 += P) k::fused_gr_read_multi(a + c0, T - c0 < P ? T - c0 : P, dxn + (size_t) c0 * D, s);
        };
        reset();
        pieces(8);
        collect(T, sl);
        bool same16 = true;
        if (T > 16) {
            std::vector<uint8_t> p16;
            reset();
            pieces(16);
            collect(T, p16);
            same16 = p16 == sl;
            if (!same16) std::printf("   T %d: pieces of 16 differ from slices of 8\n", T);
        }
        reset();
        k::fused_gr_read_multi(a, T, dxn, s);
        collect(T, wide);
        const bool same = sl == wide && same16;
        const bool same1 = one == wide;
        if (!same) {   // where: the section, the token, the first value
            const size_t sec[5] = {(size_t) T * N * 4, (size_t) T * D * 4, (size_t) T * HC * 4, (size_t) T * HC * 4, (size_t) T * (N / 32) * 36};
            const size_t per[5] = {(size_t) N * 4, (size_t) D * 4, (size_t) HC * 4, (size_t) HC * 4, (size_t) (N / 32) * 36};
            const char* nm[5] = {"mixed", "R", "inject", "rs", "q8_1"};
            size_t off = 0;
            for (int q = 0; q < 5; ++q) {
                int ntok = 0, first = -1;
                for (int t = 0; t < T; ++t)
                    if (std::memcmp(sl.data() + off + t * per[q], wide.data() + off + t * per[q], per[q]) != 0) { ++ntok; if (first < 0) first = t; }
                if (ntok) {
                    size_t i = 0;
                    while (sl[off + first * per[q] + i] == wide[off + first * per[q] + i]) ++i;
                    float x = 0, y = 0;
                    if (q < 4) { std::memcpy(&x, sl.data() + off + first * per[q] + (i & ~3ul), 4); std::memcpy(&y, wide.data() + off + first * per[q] + (i & ~3ul), 4); }
                    std::printf("   %s: %d tokens differ, first token %d at byte %zu (%g vs %g)\n", nm[q], ntok, first, i, x, y);
                }
                off += sec[q];
            }
        }
        float us_w = 0, us_s = 0;
        {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int iters = 200;
            for (int i = 0; i < 20; ++i) k::fused_gr_read_multi(a, T, dxn, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) k::fused_gr_read_multi(a, T, dxn, s);
            cudaEventRecord(e1, s); cudaEventSynchronize(e1); cudaEventElapsedTime(&us_w, e0, e1); us_w *= 1000.0f / iters;
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) pieces(8);
            cudaEventRecord(e1, s); cudaEventSynchronize(e1); cudaEventElapsedTime(&us_s, e0, e1); us_s *= 1000.0f / iters;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        std::printf("T %2d: wide read %s the slices (%s the one-token reads) | wide %6.1f us, slices of 8 %6.1f us\n", T,
                    same ? "bitwise equal to" : "DIFFERS from", same1 ? "equal to" : "not", us_w, us_s);
        if (!same) ++failures;
    }
    std::printf("hc_wide_parity: %d differing\n", failures);
    return failures == 0 ? 0 : 1;
}
