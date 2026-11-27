// src/kernels/rdna_gr_parity.cpp - upstream's RDNA3 hyper-connection read (rdna_gr.cu: rdna_gr_read_multi, which
// fused_gr_read_multi takes with STRATA_GR_RDNA=1 or the gfx11 default STRATA_HIP_FAST_DEC=1) against the default multi read
// (fused_gr_read_multi with the RDNA read off).  Re-targeted from the pancake test (BF16 and its own int8 + fp16-scale copies)
// to the v0.2.23 arguments: BF16 rows, or int8 codes with one fp32 scale per 32 (FusedGrArgs::s_down / s_up, the
// STRATA_HC_REQ8 layout upstream's int8 RDNA read takes; it always quantizes the activations to int8 too).
//
// Real geometry (n_embd 2560, hc 4, hc_lr 320), every T = 1..8, the pending write applied and the inject rows on, as the
// verifier calls it.  The RDNA read sums in another order, so it is bounded, not bitwise: every output (mixed, the inject
// outputs, the written R) must be finite and within a tolerance of the default read relative to its largest magnitude,
// and two runs of the RDNA read must agree bit for bit.
//
//   (no argument)  BF16 rows; tolerance 1e-4
//   --q8           int8 rows + fp32 scales on both sides; the RDNA read also takes int8 activations, the default read keeps
//                  fp32 ones, so the bound is --tol (ctest passes 3e-2).  With STRATA_GR_FUSED=1 the read asks for the one-launch
//                  grid-barrier form (ctest rdna_gr_parity_q8_fused; whether the card's grid plan allowed it is not visible here)
//   --tol X        override the tolerance
//
// The reference must be the default read: ctest sets STRATA_GR_RDNA=0 and STRATA_HIP_FAST_DEC=0 (rdna_gr_enabled() reads them
// once); the program refuses to run when the RDNA read is on.  Exit 77 (skip): no device, a wave64 device, or a CUDA / gfx906
// build (the read is a stub there).  GPU, synthetic, no model.
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {   // rdna_gr.cu (declared there and in fused_gr.cu, not in a header)
bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* sb, int si);
}  // namespace strata::kernels

namespace k = strata::kernels;

namespace {
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TM = 8;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
// the STRATA_HC_REQ8 layout (fused_gr.hpp): n int8 codes [row][col], one fp32 scale per 32 contiguous codes [row][col / 32].
// |w| = |q| * s up to about `amax`, like the BF16 case's sigma.
void make_q8(std::mt19937& rng, size_t n, float amax, std::vector<int8_t>& q, std::vector<float>& s) {
    q.resize(n);
    s.resize(n / 32);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.25f, 1.0f);
    for (size_t b = 0; b < n / 32; ++b) {
        s[b] = amax / 127.0f * sd(rng);
        for (size_t i = b * 32; i < b * 32 + 32; ++i) q[i] = (int8_t) qd(rng);
    }
}
}  // namespace

int main(int argc, char** argv) {
    bool q8 = false;
    double tol = 1e-4;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--q8") == 0) q8 = true;
        else if (std::strcmp(argv[i], "--tol") == 0 && i + 1 < argc) tol = std::atof(argv[++i]);
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    if (prop.warpSize != 32) {
        std::printf("SKIP: wave%d device (the RDNA read is wave32 only)\n", prop.warpSize);
        return 77;
    }
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    std::printf("SKIP: the RDNA read is not built here (CUDA or gfx906)\n");
    return 77;
#endif
    if (k::rdna_gr_enabled()) {   // fused_gr_read_multi would route the reference to rdna_gr.cu itself
        std::printf("the RDNA read is on (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC): the reference would not be the default read; "
                    "run with STRATA_GR_RDNA=0  FAIL\n");
        return 1;
    }
    k::fused_gr_check();   // the default read's variant for this card, and (STRATA_GR_FUSED=1) the fused read's barrier word
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    std::vector<int8_t> qd, qu;
    std::vector<float> sdn, sup;
    if (q8) {
        make_q8(rng, wd.size(), 0.06f, qd, sdn);   // |w| up to ~0.06, like the BF16 case's 0.02 sigma
        make_q8(rng, wu.size(), 0.15f, qu, sup);
    } else {
        for (auto& x : wd) x = bf16(0.02f * nd(rng));
        for (auto& x : wu) x = bf16(0.05f * nd(rng));
    }
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float* dR = dev<float>(R.size());
    float* dbo = up(bo);
    float* dinj = up(inj);
    float* dwn = up(wn);
    // int8 codes travel in the bf16 pointer fields (fused_gr.hpp: "w_down / w_up hold int8 codes")
    const uint16_t* dwd = q8 ? (const uint16_t*) up(qd) : up(wd);
    const uint16_t* dwu = q8 ? (const uint16_t*) up(qu) : up(wu);
    const float* dsd = q8 ? up(sdn) : nullptr;
    const float* dsu = q8 ? up(sup) : nullptr;
    uint16_t* dwi = up(wi);
    float* dxn = dev<float>((size_t) TM * D);   // the default read's xn scratch; the RDNA read needs far less
    float* dlo = dev<float>((size_t) TM * LR);
    float* drs = dev<float>((size_t) TM * HC);
    float* dio = dev<float>((size_t) TM * HC);
    float* dmix = dev<float>((size_t) TM * N);

    int bad = 0;
    for (int T = 1; T <= TM; ++T) {
        k::FusedGrArgs a[TM];
        for (int t = 0; t < T; ++t) {
            a[t] = k::FusedGrArgs{};
            a[t].R = dR + (size_t) t * D;
            a[t].R_out = dR + (size_t) t * D;
            a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N;
            a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn;
            a[t].w_down = dwd;
            a[t].w_up = dwu;
            a[t].w_inject = dwi;
            a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR;
            a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC;
            a[t].mixed = dmix + (size_t) t * N;
            a[t].s_down = dsd;
            a[t].s_up = dsu;
        }
        // 0: the default read, 1 and 2: the RDNA read twice; each output is mixed | inject | R
        std::vector<float> out[3];
        for (int w = 0; w < 3; ++w) {
            ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
            ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");   // NaN: an output never written fails
            ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "io");
            ck(cudaDeviceSynchronize(), "sync");
            if (w == 0) k::fused_gr_read_multi(a, T, dxn, st);
            else k::rdna_gr_read_multi(a, T, dxn, st, nullptr, 0);
            ck(cudaGetLastError(), "launch");
            ck(cudaStreamSynchronize(st), "read");
            out[w].resize((size_t) T * (N + HC + D));
            ck(cudaMemcpy(out[w].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h mix");
            ck(cudaMemcpy(out[w].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h io");
            ck(cudaMemcpy(out[w].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h R");
        }
        // per output kind (mixed, inject, R): max |diff| relative to that kind's largest reference magnitude
        const size_t seg[4] = {0, (size_t) T * N, (size_t) T * (N + HC), (size_t) T * (N + HC + D)};
        const char* kind[3] = {"mixed", "inject", "R"};
        double rel[3] = {0.0, 0.0, 0.0};
        bool finite = true;
        for (int s = 0; s < 3; ++s) {
            double mref = 0.0, md = 0.0;
            for (size_t i = seg[s]; i < seg[s + 1]; ++i) {
                finite = finite && std::isfinite(out[1][i]) && std::isfinite(out[0][i]);
                mref = std::fmax(mref, std::fabs((double) out[0][i]));
                md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
            }
            rel[s] = md / (mref > 0 ? mref : 1.0);
        }
        const double worst = std::fmax(rel[0], std::fmax(rel[1], rel[2]));
        const bool same = std::memcmp(out[1].data(), out[2].data(), out[1].size() * 4) == 0;
        const bool ok = finite && worst < tol && same;
        std::printf("T=%d: max relative difference against the default read %s %.3g, %s %.3g, %s %.3g (bound %.3g), %s, two runs %s  %s\n",
                    T, kind[0], rel[0], kind[1], rel[1], kind[2], rel[2], tol, finite ? "finite" : "NON-FINITE",
                    same ? "bitwise equal" : "DIFFER", ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }
    ck(cudaStreamDestroy(st), "stream destroy");
    std::printf("%s: rdna_gr %s read, T = 1..%d\n", bad ? "FAIL" : "PASS", q8 ? "int8 (A8)" : "bf16", TM);
    return bad ? 1 : 0;
}
