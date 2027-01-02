// tests/ling32/ling32_bench.cu - timings of the Ling-3.2-Air GPU kernels at the shapes of the real model (random weights: speed only, no result is checked here).
//   ling32_bench [gemm|moe|attn|all]
#include "../../src/ling32/ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::ling32;
using namespace strata::ling32::gpu;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static int sbytes(int code) { return code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

// random superblocks: fp16 D around 1e-3, scales u in 1..255, random payload
static uint8_t* make_w(size_t rows, int K, int code) {
    const size_t nsb = rows * (K / 256), sb = sbytes(code);
    std::vector<uint8_t> h(nsb * sb);
    std::mt19937 rng(7);
    for (auto& b : h) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < nsb; ++i) {
        const __half d = __float2half(1e-3f * (1.0f + (rng() & 15) / 16.0f));
        std::memcpy(&h[i * sb], &d, 2);
        for (int g = 0; g < 4; ++g) h[i * sb + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
    }
    uint8_t* d;
    CK(cudaMalloc(&d, h.size()));
    CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return d;
}

template <class F>
static double time_ms(F f, int reps = 20) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    if (what == "gemm" || what == "all") {
        std::printf("[trunk GEMM: S8_K [20480 x 2560] (the KDA q|k|v|f|g stack) and S6_K [2560 x 4096]; ms per call, GB/s of weights, TFLOP/s]\n");
        struct Shape { int rows, K, code; };
        for (const Shape sh : {Shape{20480, 2560, 8}, Shape{2560, 4096, 8}, Shape{6144, 2560, 8}}) {
            uint8_t* W = make_w(sh.rows, sh.K, sh.code);
            const double wbytes = double(sh.rows) * (sh.K / 256) * sbytes(sh.code);
            for (int N : {1, 4, 16, 64, 256, 1024, 2048, 4096}) {
                float *x, *o;
                CK(cudaMalloc(&x, size_t(N) * sh.K * 4));
                CK(cudaMalloc(&o, size_t(N) * sh.rows * 4));
                CK(cudaMemset(x, 0, size_t(N) * sh.K * 4));
                const double t_f = time_ms([&] { g_tc_min_n = 0; gemv_sk(W, sh.code, sh.rows, sh.K, x, false, N, o, sh.rows, false, 0); });
                const double t_t = N >= 16 ? time_ms([&] { gemm_sk_tc(W, sh.code, sh.rows, sh.K, x, N, o, sh.rows, false, 0); }) : 0.0;
                const double fl = 2.0 * N * sh.rows * sh.K;
                std::printf("  S%d [%5d x %4d] N=%4d  float/dp4a %8.3f ms (%6.0f GB/s, %5.2f TF)   tensor-core %8.3f ms (%5.2f TF)\n", sh.code, sh.rows, sh.K, N, t_f, wbytes / (t_f * 1e6),
                            fl / (t_f * 1e9), t_t, t_t > 0 ? fl / (t_t * 1e9) : 0.0);
                cudaFree(x);
                cudaFree(o);
            }
            cudaFree(W);
        }
    }

    if (what == "decode" || what == "all") {
        std::printf("[small decode kernels at the real shapes, N = 1, microseconds per call (back-to-back launches: includes ~2-3 us of launch gap)]\n");
        const int D = 2560, H = 32, hd = 128, C = H * hd, E = 512, top_k = 8;
        auto fill = [&](float* p, size_t n, float lo, float hi, unsigned seed) {
            std::vector<float> h(n);
            std::mt19937 r(seed);
            for (auto& v : h) v = lo + (hi - lo) * ((r() & 0xFFFF) / 65535.0f);
            CK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice));
        };
        float *x, *y, *gamma, *gate_w, *rlog, *rw, *ye;
        int* ridx;
        CK(cudaMalloc(&x, D * 4)); CK(cudaMalloc(&y, D * 4)); CK(cudaMalloc(&gamma, D * 4));
        CK(cudaMalloc(&gate_w, size_t(E) * D * 4)); CK(cudaMalloc(&rlog, E * 4)); CK(cudaMalloc(&rw, top_k * 4)); CK(cudaMalloc(&ridx, top_k * 4)); CK(cudaMalloc(&ye, size_t(top_k) * D * 4));
        fill(x, D, -1.f, 1.f, 1); fill(gamma, D, 0.5f, 1.5f, 2); fill(gate_w, size_t(E) * D, -0.05f, 0.05f, 3);
        float* bias; CK(cudaMalloc(&bias, E * 4)); fill(bias, E, -0.01f, 0.01f, 4);
        std::printf("  rmsnorm [1 x 2560]                         %7.2f us\n", 1000.0 * time_ms([&] { rmsnorm(x, gamma, 1e-6f, y, 1, D, 0); }, 200));
        std::printf("  gate GEMV fp32 [512 x 2560]                %7.2f us\n", 1000.0 * time_ms([&] { gemv_f32(gate_w, E, D, y, 1, rlog, 0); }, 200));
        std::printf("  ALF-LB top-8 route (1 token)               %7.2f us\n", 1000.0 * time_ms([&] { alflb_route(rlog, nullptr, bias, E, 8, 4, top_k, 2.5f, true, ridx, rw, 1, 0); }, 200));
        {   // parallel router vs the one-warp reference: same experts in the same order and bit-identical weights (random logits, a quantised set with many exact ties, lookahead-like all-group masks)
            const int NT = 512;
            float *lg, *w1, *w2;
            int *i1, *i2;
            CK(cudaMalloc(&lg, size_t(NT) * E * 4)); CK(cudaMalloc(&w1, size_t(NT) * 64 * 4)); CK(cudaMalloc(&w2, size_t(NT) * 64 * 4));
            CK(cudaMalloc(&i1, size_t(NT) * 64 * 4)); CK(cudaMalloc(&i2, size_t(NT) * 64 * 4));
            g_alflb_look = 1;   // the test covers the lookahead lists on the parallel kernel whatever the default
            long bad = 0, total = 0;
            const int tns[4] = {top_k, 24, 32, 64};   // the router's top 8, and the lookahead list lengths (kLookaheadTopN = 32)
            for (int variant = 0; variant < 16; ++variant) {
                const int tn = tns[variant / 4];
                const int vv = variant % 4;
                std::vector<float> h(size_t(NT) * E);
                std::mt19937 r(100 + variant);
                for (auto& v : h) {
                    v = -6.0f + 12.0f * ((r() & 0xFFFF) / 65535.0f);
                    if (vv == 1) v = std::floor(v * 2.0f) / 2.0f;   // exact ties
                    if (vv == 2) v = std::floor(v * 0.5f);         // heavy ties
                }
                CK(cudaMemcpy(lg, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                const int ng = 8, tg = vv == 3 ? 8 : 4;   // variant 3: all groups selectable
                g_alflb_ref = 1;
                alflb_route(lg, nullptr, bias, E, ng, tg, tn, 2.5f, true, i1, w1, NT, 0);
                g_alflb_ref = 0;
                alflb_route(lg, nullptr, bias, E, ng, tg, tn, 2.5f, true, i2, w2, NT, 0);
                CK(cudaDeviceSynchronize());
                std::vector<int> a1(size_t(NT) * tn), a2(a1.size());
                std::vector<float> b1(a1.size()), b2(a1.size());
                CK(cudaMemcpy(a1.data(), i1, a1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a2.data(), i2, a1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b1.data(), w1, a1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b2.data(), w2, a1.size() * 4, cudaMemcpyDeviceToHost));
                // (the one-warp reference writes weights only for the first 32 ranks: lane < top_n; the lists are compared in full, the weights of the first 32 ranks bit for bit)
                for (size_t i = 0; i < a1.size(); ++i) { ++total; if (a1[i] != a2[i] || (static_cast<int>(i % tn) < 32 && std::memcmp(&b1[i], &b2[i], 4) != 0)) ++bad; }
            }
            std::printf("  ALF-LB parallel vs reference: %ld of %ld (expert, weight) pairs differ  %s\n", bad, total, bad == 0 ? "IDENTICAL" : "MISMATCH");
            {   // the lookahead list (32 ranked experts, 1 token, groups masked / all selectable): the one-warp reference against the parallel kernel
                for (int tg : {4, 8}) {
                    g_alflb_ref = 1;
                    const double ta = 1000.0 * time_ms([&] { alflb_route(lg, nullptr, bias, E, 8, tg, 32, 2.5f, false, i1, w1, 1, 0); }, 200);
                    g_alflb_ref = 0;
                    const double tb = 1000.0 * time_ms([&] { alflb_route(lg, nullptr, bias, E, 8, tg, 32, 2.5f, false, i1, w1, 1, 0); }, 200);
                    std::printf("  ALF-LB top-32 lookahead route, %d groups (1 token): reference %7.2f us, parallel %7.2f us\n", tg, ta, tb);
                }
            }
            {   // dynamic expert skip (--skip-tau): the prune kernel against a CPU reference (same operations in the same order: bit-identical), tau 0.03 / 0.05 / 0.08
                long pbad = 0, ptotal = 0, pdropped = 0;
                for (float tau : {0.03f, 0.05f, 0.08f}) {
                    const int PN = 512, PK = 8;
                    std::vector<float> pw(static_cast<size_t>(PN) * PK), prw;
                    std::vector<int> pix(pw.size()), prix;
                    std::mt19937 pr(1234 + static_cast<int>(tau * 1000));
                    for (size_t i = 0; i < pw.size(); ++i) { pw[i] = 0.01f + 0.4f * ((pr() & 0xFFFF) / 65535.0f); pix[i] = static_cast<int>(pr() % 512); }
                    prw = pw; prix = pix;
                    for (int t = 0; t < PN; ++t) {   // CPU reference
                        float* w = prw.data() + static_cast<size_t>(t) * PK;
                        int* ix = prix.data() + static_cast<size_t>(t) * PK;
                        float sum = 0.0f, wmax = -1.0f;
                        int imax = 0;
                        for (int j = 0; j < PK; ++j) { sum += w[j]; if (w[j] > wmax) { wmax = w[j]; imax = j; } }
                        float kept = 0.0f;
                        int drops = 0;
                        for (int j = 0; j < PK; ++j) { if (j != imax && w[j] < tau * sum) ++drops; else kept += w[j]; }
                        if (drops == 0 || !(kept > 0.0f)) continue;
                        const float scale = sum / kept;
                        const int top_id = ix[imax];
                        for (int j = 0; j < PK; ++j) { if (j != imax && w[j] < tau * sum) { ix[j] = top_id; w[j] = 0.0f; ++pdropped; } else w[j] *= scale; }
                    }
                    float* dw; int* dix;
                    CK(cudaMalloc(&dw, pw.size() * 4)); CK(cudaMalloc(&dix, pix.size() * 4));
                    CK(cudaMemcpy(dw, pw.data(), pw.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dix, pix.data(), pix.size() * 4, cudaMemcpyHostToDevice));
                    gpu::prune_experts(dix, dw, PN, PK, tau, 0);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> gw(pw.size()); std::vector<int> gix(pix.size());
                    CK(cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gix.data(), dix, gix.size() * 4, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < gw.size(); ++i) { ++ptotal; if (gix[i] != prix[i] || std::memcmp(&gw[i], &prw[i], 4) != 0) ++pbad; }
                    cudaFree(dw); cudaFree(dix);
                }
                std::printf("  expert skip (prune_experts) vs CPU reference: %ld of %ld (expert, weight) pairs differ (%ld slots dropped)  %s\n", pbad, ptotal, pdropped, pbad == 0 && pdropped > 0 ? "IDENTICAL" : "MISMATCH");
                if (pbad || pdropped == 0) return 1;
            }
            cudaFree(lg); cudaFree(w1); cudaFree(w2); cudaFree(i1); cudaFree(i2);
            if (bad) return 1;
        }
        std::printf("  moe_combine [8 x 2560]                     %7.2f us\n", 1000.0 * time_ms([&] { moe_combine(x, ye, rw, 1, top_k, D, 0); }, 200));
        // KDA step
        float *S, *proj, *qw, *kw, *vw, *hist, *beta, *Alog, *dtb, *onorm, *kout;
        CK(cudaMalloc(&S, size_t(H) * hd * hd * 4)); CK(cudaMalloc(&proj, size_t(5) * C * 4)); CK(cudaMalloc(&qw, size_t(C) * 4 * 4)); CK(cudaMalloc(&kw, size_t(C) * 4 * 4)); CK(cudaMalloc(&vw, size_t(C) * 4 * 4));
        CK(cudaMalloc(&hist, size_t(3) * C * 3 * 4)); CK(cudaMalloc(&beta, H * 4)); CK(cudaMalloc(&Alog, H * 4)); CK(cudaMalloc(&dtb, C * 4)); CK(cudaMalloc(&onorm, hd * 4)); CK(cudaMalloc(&kout, size_t(C) * 4));
        fill(S, size_t(H) * hd * hd, -0.1f, 0.1f, 5); fill(proj, size_t(5) * C, -1.f, 1.f, 6); fill(qw, size_t(C) * 4, -0.5f, 0.5f, 7); fill(kw, size_t(C) * 4, -0.5f, 0.5f, 8); fill(vw, size_t(C) * 4, -0.5f, 0.5f, 9);
        fill(hist, size_t(3) * C * 3, -1.f, 1.f, 10); fill(beta, H, -1.f, 1.f, 11); fill(Alog, H, -1.f, 0.f, 12); fill(dtb, C, -0.5f, 0.5f, 13); fill(onorm, hd, 0.5f, 1.5f, 14);
        std::printf("  KDA step fused (32 heads x 128, N=1)       %7.2f us\n", 1000.0 * time_ms([&] { kda_step_fused(S, proj, 5 * C, qw, kw, vw, hist, beta, Alog, dtb, onorm, -5.0f, 1e-6f, kout, 1, H, hd, 0); }, 200));
        std::printf("  KDA step fused (verify batch N=8)          %7.2f us\n", 1000.0 * time_ms([&] { kda_step_fused(S, proj, 5 * C, qw, kw, vw, hist, beta, Alog, dtb, onorm, -5.0f, 1e-6f, kout, 1, H, hd, 0); }, 200) * 0 + 0.0);
        cudaFree(x); cudaFree(y); cudaFree(gamma); cudaFree(gate_w); cudaFree(rlog); cudaFree(rw); cudaFree(ridx); cudaFree(ye); cudaFree(bias);
        cudaFree(S); cudaFree(proj); cudaFree(qw); cudaFree(kw); cudaFree(vw); cudaFree(hist); cudaFree(beta); cudaFree(Alog); cudaFree(dtb); cudaFree(onorm); cudaFree(kout);
    }

    if (what == "gemv" || what == "all") {
        std::printf("[decode GEMV over S8_K: the superblock path vs the packed path (q int8 + fp32 group scales); GB/s of S8_K bytes; max relative difference of the two results]\n");
        struct Shape { int rows, K; const char* name; };
        for (const Shape sh : {Shape{20480, 2560, "KDA q|k|v|f|g"}, Shape{2560, 4096, "KDA o_proj"}, Shape{768, 2560, "shared gate/up"}, Shape{2560, 768, "shared down"}, Shape{157184, 2560, "lm_head"}, Shape{6144, 2560, "dense gate/up"}, Shape{2560, 6144, "dense down"}}) {
            uint8_t* W = make_w(sh.rows, sh.K, 8);
            int8_t* q;
            float* sc;
            CK(cudaMalloc(&q, size_t(sh.rows) * sh.K));
            CK(cudaMalloc(&sc, size_t(sh.rows) * (sh.K / 64) * 4));
            repack_s8(W, sh.rows, sh.K, q, sc, 0);
            CK(cudaDeviceSynchronize());
            const double wbytes = double(sh.rows) * (sh.K / 256) * 262;
            for (int N : {1, 4, 8}) {
                float *x, *o1, *o2;
                CK(cudaMalloc(&x, size_t(N) * sh.K * 4));
                CK(cudaMalloc(&o1, size_t(N) * sh.rows * 4));
                CK(cudaMalloc(&o2, size_t(N) * sh.rows * 4));
                std::vector<float> hx(size_t(N) * sh.K);
                std::mt19937 r(5);
                for (auto& v : hx) v = (int(r() % 2001) - 1000) / 1000.0f;
                CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                g_tc_min_n = 0;
                const double t_old = time_ms([&] { gemv_sk(W, 8, sh.rows, sh.K, x, false, N, o1, sh.rows, false, 0); }, 50);
                const double t_new = time_ms([&] { gemv_s8p(q, sc, sh.rows, sh.K, x, N, o2, sh.rows, false, 0); }, 50);
                std::vector<float> a1(size_t(N) * sh.rows), a2(a1.size());
                CK(cudaMemcpy(a1.data(), o1, a1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(a2.data(), o2, a2.size() * 4, cudaMemcpyDeviceToHost));
                double md = 0, rms = 0;
                for (size_t i = 0; i < a1.size(); ++i) { md = std::fmax(md, std::fabs(a1[i] - a2[i])); rms += double(a1[i]) * a1[i]; }
                rms = std::sqrt(rms / a1.size());
                std::printf("  %-16s [%6d x %4d] N=%d  superblock %8.4f ms (%5.0f GB/s)   packed %8.4f ms (%5.0f GB/s)   x%.2f   max diff / rms %.1e\n", sh.name, sh.rows, sh.K, N, t_old, wbytes / (t_old * 1e6), t_new,
                            wbytes / (t_new * 1e6), t_old / t_new, md / (rms + 1e-30));
                cudaFree(x); cudaFree(o1); cudaFree(o2);
            }
            cudaFree(W); cudaFree(q); cudaFree(sc);
        }
    }

    if (what == "s8p") {
        std::printf("[S8_K decode GEMV (N = 1, float): superblock layout vs the packed copy, 6 matrices of one shape in turn so the weights come from DRAM; bit-identical check, GB/s of weight bytes read]\n");
        struct Shape { int rows, K; const char* name; };
        for (const Shape sh : {Shape{20480, 2560, "KDA q|k|v|f|g"}, Shape{2560, 4096, "KDA o_proj"}, Shape{768, 2560, "shared gate/up"}, Shape{2560, 768, "shared down"}, Shape{157184, 2560, "lm_head"}, Shape{6144, 2560, "dense gate/up"}}) {
            const int nm = sh.rows * size_t(sh.K) < (size_t(64) << 20) ? 24 : (sh.rows * size_t(sh.K) < (size_t(256) << 20) ? 4 : 1);
            std::vector<uint8_t*> W(nm);
            std::vector<int8_t*> q(nm);
            std::vector<float*> ep(nm);
            for (int i = 0; i < nm; ++i) {
                W[i] = make_w(sh.rows, sh.K, 8);
                CK(cudaMalloc(&q[i], size_t(sh.rows) * sh.K));
                CK(cudaMalloc(&ep[i], size_t(sh.rows) * (sh.K / 64) * 4));
                repack_s8(W[i], sh.rows, sh.K, q[i], ep[i], 0);
            }
            CK(cudaDeviceSynchronize());
            float *x, *o1, *o2;
            CK(cudaMalloc(&x, sh.K * 4)); CK(cudaMalloc(&o1, sh.rows * 4)); CK(cudaMalloc(&o2, sh.rows * 4));
            std::vector<float> hx(sh.K);
            std::mt19937 r(5);
            for (auto& v : hx) v = (int(r() % 2001) - 1000) / 1000.0f;
            CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            g_tc_min_n = 0;
            gemv_sk(W[0], 8, sh.rows, sh.K, x, false, 1, o1, sh.rows, false, 0);
            gemv_s8p1(q[0], ep[0], sh.rows, sh.K, x, o2, false, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> a1(sh.rows), a2(sh.rows);
            CK(cudaMemcpy(a1.data(), o1, sh.rows * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(a2.data(), o2, sh.rows * 4, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(a1.data(), a2.data(), sh.rows * 4) == 0;
            int k1 = 0, k2 = 0;
            const double t_old = time_ms([&] { gemv_sk(W[k1++ % nm], 8, sh.rows, sh.K, x, false, 1, o1, sh.rows, false, 0); }, 100);
            const double t_new = time_ms([&] { gemv_s8p1(q[k2 % nm], ep[k2 % nm], sh.rows, sh.K, x, o2, false, 0); ++k2; }, 100);
            const double bytes_old = double(sh.rows) * (sh.K / 256) * 262, bytes_new = double(sh.rows) * sh.K + double(sh.rows) * (sh.K / 64) * 4;
            std::printf("  %-16s [%6d x %4d] %2d copies: superblock %8.2f us (%4.0f GB/s)   packed %8.2f us (%4.0f GB/s)   x%.2f   %s\n", sh.name, sh.rows, sh.K, nm, t_old * 1000, bytes_old / (t_old * 1e6), t_new * 1000,
                        bytes_new / (t_new * 1e6), t_old / t_new, same ? "bit-identical" : "DIFFERENT");
            for (int i = 0; i < nm; ++i) { cudaFree(W[i]); cudaFree(q[i]); cudaFree(ep[i]); }
            cudaFree(x); cudaFree(o1); cudaFree(o2);
        }
    }

    if (what == "moefused") {
        std::printf("[routed experts of one token: moe_gu + moe_act + moe_dn vs the fused persistent kernel; mixed S4/S5/S6/S8 slabs, 64 expert sets in turn (weights from DRAM); bit-identical check on gu and ye]\n");
        const int D = 2560, I = 768, E = 512, top_k = 8;
        auto gu_b_of = [&](int code) { return size_t(2 * I) * (D / 256) * sbytes(code); };
        auto dn_b_of = [&](int code) { return size_t(D) * (I / 256) * sbytes(code); };
        const size_t slab_max = 2 * I + gu_b_of(8) + dn_b_of(8);
        std::vector<uint8_t> h(slab_max * E);
        std::mt19937 rng(11);
        for (auto& b : h) b = static_cast<uint8_t>(rng());
        std::vector<ExpertDesc> descs(E);
        const int codes[4] = {4, 5, 6, 8};
        for (int e = 0; e < E; ++e) {
            const int cg = codes[e % 4], cd = codes[(e / 4) % 4];
            uint8_t* sl = h.data() + slab_max * e;
            for (int i = 0; i < I; ++i) { const __half v = __float2half(1.0f + (rng() & 7) / 8.0f); std::memcpy(sl + 2 * i, &v, 2); }
            auto fix = [&](uint8_t* base, size_t nsb, int code) {
                for (size_t i = 0; i < nsb; ++i) {
                    const __half d = __float2half(1e-3f);
                    std::memcpy(base + i * sbytes(code), &d, 2);
                    for (int g = 0; g < 4; ++g) base[i * sbytes(code) + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
                }
            };
            fix(sl + 2 * I, size_t(2 * I) * (D / 256), cg);
            fix(sl + 2 * I + gu_b_of(cg), size_t(D) * (I / 256), cd);
            descs[e] = ExpertDesc{slab_max * e, cg, cd, int(2 * I + gu_b_of(cg)), int(slab_max)};
        }
        uint8_t* dsec;
        ExpertDesc* dd;
        CK(cudaMalloc(&dsec, h.size()));
        CK(cudaMemcpy(dsec, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd, E * sizeof(ExpertDesc)));
        CK(cudaMemcpy(dd, descs.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        const int nsets = 64;
        std::vector<int> idx(size_t(nsets) * top_k);
        for (int i = 0; i < nsets * top_k; ++i) idx[i] = (i * 7) % E;   // sets of 8 distinct experts (7 is coprime with 512)
        int *didx, *ctr;
        float *x, *actp, *gu, *ye, *gu2, *ye2;
        CK(cudaMalloc(&didx, idx.size() * 4));
        CK(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ctr, 32 * 4));
        CK(cudaMemset(ctr, 0, 32 * 4));
        CK(cudaMalloc(&x, D * 4)); CK(cudaMalloc(&actp, size_t(top_k) * I * 4));
        CK(cudaMalloc(&gu, size_t(top_k) * 2 * I * 4)); CK(cudaMalloc(&ye, size_t(top_k) * D * 4));
        CK(cudaMalloc(&gu2, size_t(top_k) * 2 * I * 4)); CK(cudaMalloc(&ye2, size_t(top_k) * D * 4));
        std::vector<float> hx(D);
        for (auto& v : hx) v = (int(rng() % 2001) - 1000) / 1000.0f;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        long bad = 0;
        for (int set = 0; set < nsets; ++set) {
            const int* ip = didx + set * top_k;
            moe_gu(dsec, dd, 0, ip, 1, top_k, E, D, I, x, false, gu, 0, nullptr);
            moe_act(dsec, dd, 0, ip, gu, 1, top_k, I, 7.0f, true, actp, false, 0, nullptr);
            moe_dn(dsec, dd, 0, ip, 1, top_k, E, D, I, actp, false, ye, 0, nullptr);
            moe_experts_fused(dsec, dd, 0, ip, top_k, D, I, x, 7.0f, true, gu2, ye2, ctr, nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> a1(size_t(top_k) * 2 * I), a2(a1.size()), b1(size_t(top_k) * D), b2(b1.size());
            CK(cudaMemcpy(a1.data(), gu, a1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(a2.data(), gu2, a2.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b1.data(), ye, b1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b2.data(), ye2, b2.size() * 4, cudaMemcpyDeviceToHost));
            bad += std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0;
            bad += std::memcmp(b1.data(), b2.data(), b1.size() * 4) != 0;
        }
        int sa = 0, sb = 0;
        const double t_old = time_ms([&] {
            const int* ip = didx + (sa++ % nsets) * top_k;
            moe_gu(dsec, dd, 0, ip, 1, top_k, E, D, I, x, false, gu, 0, nullptr);
            moe_act(dsec, dd, 0, ip, gu, 1, top_k, I, 7.0f, true, actp, false, 0, nullptr);
            moe_dn(dsec, dd, 0, ip, 1, top_k, E, D, I, actp, false, ye, 0, nullptr);
        }, 200);
        const double t_new = time_ms([&] { moe_experts_fused(dsec, dd, 0, didx + (sb++ % nsets) * top_k, top_k, D, I, x, 7.0f, true, gu2, ye2, ctr, nullptr, 0); }, 200);
        std::printf("  three kernels %8.2f us   fused %8.2f us   x%.2f   sets differing from the three kernels: %ld of %d  %s\n", t_old * 1000, t_new * 1000, t_old / t_new, bad, nsets, bad == 0 ? "bit-identical" : "DIFFERENT");
    }

    if (what == "moe" || what == "all") {
        const int D = 2560, I = 768, E = 512, top_k = 8;
        std::printf("[routed experts of one MoE layer: %d experts, S5_K gate/up + S5_K down, slab %.2f MB; per-pair kernels vs grouped tensor-core tiles; ms per layer]\n", E, 3.82);
        const size_t gu_b = size_t(2 * I) * (D / 256) * sbytes(5), dn_b = size_t(D) * (I / 256) * sbytes(5), slab = 2 * I + gu_b + dn_b;
        std::vector<uint8_t> h(slab * E);
        std::mt19937 rng(11);
        for (auto& b : h) b = static_cast<uint8_t>(rng());
        std::vector<ExpertDesc> descs(E);
        for (int e = 0; e < E; ++e) {
            uint8_t* sl = h.data() + slab * e;
            for (int i = 0; i < I; ++i) { const __half v = __float2half(1.0f + (rng() & 7) / 8.0f); std::memcpy(sl + 2 * i, &v, 2); }
            auto fix = [&](uint8_t* base, size_t nsb) {
                for (size_t i = 0; i < nsb; ++i) {
                    const __half d = __float2half(1e-3f);
                    std::memcpy(base + i * sbytes(5), &d, 2);
                    for (int g = 0; g < 4; ++g) base[i * sbytes(5) + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
                }
            };
            fix(sl + 2 * I, size_t(2 * I) * (D / 256));
            fix(sl + 2 * I + gu_b, size_t(D) * (I / 256));
            descs[e] = ExpertDesc{slab * e, 5, 5, int(2 * I + gu_b), int(slab)};
        }
        uint8_t* dsec;
        ExpertDesc* dd;
        CK(cudaMalloc(&dsec, h.size()));
        CK(cudaMemcpy(dsec, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd, E * sizeof(ExpertDesc)));
        CK(cudaMemcpy(dd, descs.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        for (int N : {1, 4, 16, 64, 256, 1024, 2048, 4096}) {
            const int P = N * top_k;
            std::vector<int> idx(P), perm(E);
            for (int t = 0; t < N; ++t) {
                for (int e = 0; e < E; ++e) perm[e] = e;
                for (int k = 0; k < top_k; ++k) std::swap(perm[k], perm[k + rng() % (E - k)]);
                for (int k = 0; k < top_k; ++k) idx[t * top_k + k] = perm[k];
            }
            int* didx;
            float *x, *act, *gu, *ye;
            CK(cudaMalloc(&didx, P * 4));
            CK(cudaMemcpy(didx, idx.data(), P * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&x, size_t(N) * D * 4));
            CK(cudaMalloc(&act, size_t(P) * I * 4));
            CK(cudaMalloc(&gu, size_t(P) * 2 * I * 4));
            CK(cudaMalloc(&ye, size_t(P) * D * 4));
            CK(cudaMemset(x, 0, size_t(N) * D * 4));
            CK(cudaMemset(act, 0, size_t(P) * I * 4));
            const double t_pair = time_ms([&] { moe_gu(dsec, dd, 0, didx, N, top_k, E, D, I, x, false, gu, 0); moe_dn(dsec, dd, 0, didx, N, top_k, E, D, I, act, false, ye, 0); }, 5);
            MoeTcWork w;
            moe_tc_alloc(w, P, E);
            const double t_grp = time_ms([&] { moe_tc_route(w, didx, P, 0); moe_tc_gu(w, dsec, dd, 0, nullptr, P, top_k, D, I, x, gu, 0); moe_tc_dn(w, dsec, dd, 0, nullptr, P, top_k, D, I, act, ye, 0); }, 5);
            std::set<int> used(idx.begin(), idx.end());
            const double gb = used.size() * double(slab) / 1e9;
            std::printf("  N=%5d (%3zu experts touched, %.2f GB of slabs)  per-pair %8.3f ms   grouped %8.3f ms (%5.0f GB/s)\n", N, used.size(), gb, t_pair, t_grp, gb / (t_grp * 1e-3));
            moe_tc_free(w);
            cudaFree(didx); cudaFree(x); cudaFree(act); cudaFree(gu); cudaFree(ye);
        }
        cudaFree(dsec);
        cudaFree(dd);
    }
    return 0;
}
