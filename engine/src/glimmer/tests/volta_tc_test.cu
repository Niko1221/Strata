// volta_tc_test <dir>: for every <qtype>_<K>_<N>.bin (raw GGUF tensor rows) compare volta_tc::project and the INT8 path with FP32 SGEMM of
// the dequantized weights, and time both.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>
#include <cublas_v2.h>
#include "glimmer_volta_tc.hpp"
#include "nc_kernels.cuh"
using namespace strata;
static double err(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += std::pow(double(a[i]) - b[i], 2); d += double(b[i]) * b[i]; }
    return std::sqrt(n / d);
}
template <class F> static double ms(F f) {
    f(); cudaDeviceSynchronize();
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 10;
}
// attention() against a double-precision reference for sampled queries; stage_q4_1() against the format's definition
static bool attn_test(cublasHandle_t h) {
    const int n_head = 32, n_kv = 2, D = 128, T = 200;
    std::mt19937 r(7);
    std::normal_distribution<float> nd;
    bool ok = true;
    for (int cas = 0; cas < 4; ++cas) {
        const int sw = cas == 0 || cas == 3 ? 0 : 2048, cap = cas == 1 ? 3072 : cas == 2 ? 4096 : 0;
        const int pos0 = cas == 0 ? 3000 : cas == 1 ? 5000 : cas == 2 ? 700 : 20000;
        const int slots = cap > 0 ? cap : pos0 + T;
        std::vector<__half> hk(size_t(slots) * n_kv * D), hv(hk.size());
        for (auto& x : hk) x = __float2half(nd(r) * 2.5f);
        for (auto& x : hv) x = __float2half(nd(r));
        std::vector<float> q(size_t(T) * n_head * D), out(q.size());
        for (auto& x : q) x = nd(r);
        float *dq, *dout; __half *dk, *dv;
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4); cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hk.size() * 2);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        const float scale = 0.0883883f;
        const bool ran = glimmer::volta_tc::attention(h, dq, dk, dv, dout, pos0, T, n_head, n_kv, sw, cap, scale, 0);
        const double t = ms([&] { glimmer::volta_tc::attention(h, dq, dk, dv, dout, pos0, T, n_head, n_kv, sw, cap, scale, 0); });
        cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int tk : {0, 1, 63, 64, 199})
            for (int hd : {0, 15, 16, 31}) {
                const int end = pos0 + tk + 1, beg = (sw > 0 && end > sw) ? end - sw : 0, kh = hd / 16;
                const float* qv = &q[(size_t(tk) * n_head + hd) * D];
                std::vector<double> sc(end - beg);
                double mx = -1e300;
                for (int p = beg; p < end; ++p) {
                    const __half* kv = &hk[(size_t(cap > 0 ? p % cap : p) * n_kv + kh) * D];
                    double d = 0;
                    for (int i = 0; i < D; ++i) d += double(qv[i]) * __half2float(kv[i]);
                    sc[p - beg] = d * scale;
                    mx = std::max(mx, sc[p - beg]);
                }
                double sum = 0;
                for (auto& x : sc) { x = std::exp(x - mx); sum += x; }
                std::vector<double> o(D, 0.0);
                for (int p = beg; p < end; ++p) {
                    const __half* vv = &hv[(size_t(cap > 0 ? p % cap : p) * n_kv + kh) * D];
                    for (int i = 0; i < D; ++i) o[i] += sc[p - beg] / sum * __half2float(vv[i]);
                }
                double n = 0, dn = 0;
                for (int i = 0; i < D; ++i) { n += std::pow(o[i] - out[(size_t(tk) * n_head + hd) * D + i], 2); dn += o[i] * o[i]; }
                worst = std::max(worst, std::sqrt(n / dn));
            }
        std::printf("attention window %d ring %d pos %d T %d: %s, worst error %.1e, %.2f ms\n", sw, cap, pos0, T, ran ? "ran" : "REFUSED", worst, t);
        ok = ok && ran && worst < 2e-3;
        cudaFree(dq); cudaFree(dout); cudaFree(dk); cudaFree(dv);
    }
    {   // Q4_1 staging
        const int tokens = 777, n_kv = 2, blocks = tokens * n_kv * 4;
        std::vector<uint8_t> ck(size_t(blocks) * 20), cv(ck.size());
        for (auto* c : {&ck, &cv})
            for (int b = 0; b < blocks; ++b) {
                const __half d = __float2half(0.01f + 0.001f * (r() % 100)), m = __float2half(-0.5f + 0.01f * (r() % 100));
                std::memcpy(&(*c)[size_t(b) * 20], &d, 2); std::memcpy(&(*c)[size_t(b) * 20 + 2], &m, 2);
                for (int i = 0; i < 16; ++i) (*c)[size_t(b) * 20 + 4 + i] = uint8_t(r());
            }
        uint8_t *dk, *dv;
        cudaMalloc(&dk, ck.size()); cudaMalloc(&dv, cv.size());
        cudaMemcpy(dk, ck.data(), ck.size(), cudaMemcpyHostToDevice); cudaMemcpy(dv, cv.data(), cv.size(), cudaMemcpyHostToDevice);
        const __half *sk, *sv;
        const bool ran = glimmer::volta_tc::stage_q4_1(dk, dv, tokens, n_kv, &sk, &sv, 0);
        std::vector<__half> gk(size_t(blocks) * 32), gv(gk.size());
        int bad = 0;
        if (ran) {
            cudaMemcpy(gk.data(), sk, gk.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(gv.data(), sv, gv.size() * 2, cudaMemcpyDeviceToHost);
            for (int w = 0; w < 2; ++w)
                for (int b = 0; b < blocks; ++b) {
                    const uint8_t* s = &(w ? cv : ck)[size_t(b) * 20];
                    __half d, m; std::memcpy(&d, s, 2); std::memcpy(&m, s + 2, 2);
                    for (int e = 0; e < 32; ++e) {
                        const int nib = (s[4 + (e & 15)] >> (e >= 16 ? 4 : 0)) & 15;
                        const float want = __half2float(__float2half(std::fma(float(nib), __half2float(d), __half2float(m))));
                        if (__half2float((w ? gv : gk)[size_t(b) * 32 + e]) != want) ++bad;
                    }
                }
        }
        std::printf("Q4_1 staging: %s, %d wrong values of %zu\n", ran ? "ran" : "REFUSED", bad, gk.size() * 2);
        ok = ok && ran && bad == 0;
    }
    return ok;
}

int main(int argc, char** argv) {
    cublasHandle_t h; cublasCreate(&h);
    if (!glimmer::volta_tc::init()) { std::puts("init failed"); return 1; }
    if (!attn_test(h)) std::puts("ATTENTION TEST FAILED");
    double tot[2] = {0, 0}, t_auto = 0;
    for (auto& e : std::filesystem::directory_iterator(argv[1])) {
        int qt, K, N;
        if (std::sscanf(e.path().filename().string().c_str(), "%d_%d_%d.bin", &qt, &K, &N) != 3) continue;
        std::ifstream f(e.path(), std::ios::binary);
        std::vector<char> w((std::istreambuf_iterator<char>(f)), {});
        void *W, *q8; float *D, *X, *Y; __half* XH;
        const int TM = 1024, ND = std::min(N, 4096);
        cudaMalloc(&W, w.size() + 256); cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&X, size_t(TM) * K * 4); cudaMalloc(&XH, size_t(TM) * K * 2); cudaMalloc(&q8, size_t(TM) * (K / 32) * 36);
        cudaMalloc(&Y, size_t(TM) * N * 4); cudaMalloc(&D, size_t(ND) * K * 4);
        std::mt19937 r(1); std::normal_distribution<float> nd;
        std::vector<float> x(size_t(TM) * K); std::vector<__half> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) { xh[i] = __float2half(nd(r)); x[i] = __half2float(xh[i]); }
        cudaMemcpy(X, x.data(), x.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(XH, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        __half* XP; cudaMalloc(&XP, xh.size() * 2); cudaMemcpy(XP, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        nemochonk::NcQuantType nq; nemochonk::nc_qtype_from_gguf(qt, nq);
        nemochonk::nc_dequant_to_f32(nq, (const uint8_t*)W, D, int64_t(ND) * K, 0);
        if (!glimmer::volta_tc::supported(qt, K, N)) continue;
        void* P; cudaMalloc(&P, w.size() + 256); cudaMemcpy(P, W, w.size(), cudaMemcpyDeviceToDevice);
        if (!glimmer::volta_tc::repack(qt, P, K, N, 0)) { std::puts("repack failed"); return 1; }
        std::printf("qt %2d K %5d N %6d |", qt, K, N);
        for (int T : {1, 16, 32, 64, 1024}) {
            std::vector<float> ref(size_t(T) * ND), got(ref.size()), full(size_t(T) * N);
            const float a = 1, b = 0;
            cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, ND, T, K, &a, D, K, X, K, &b, Y, ND);
            cudaMemcpy(ref.data(), Y, ref.size() * 4, cudaMemcpyDeviceToHost);
            auto cut = [&] { cudaMemcpy(full.data(), Y, full.size() * 4, cudaMemcpyDeviceToHost);
                             for (int t = 0; t < T; ++t) for (int n = 0; n < ND; ++n) got[size_t(t) * ND + n] = full[size_t(t) * N + n]; };
            double t1 = 1e9;
            int best = 0;
            if (T > 64) {
                t1 = ms([&] { glimmer::volta_tc::project_gemm(h, qt, P, XP, Y, K, N, T, 0); });
            } else {
                glimmer::volta_tc::tile_x(X, XH, K, T, 0);
                for (int nw : {0, 1, 2, 3, 4, 5, 6, 7, 8}) {
                    if (T != 16 && nw) break;
                    glimmer::volta_tc::debug_force_warps(nw);
                    const double t = ms([&] { glimmer::volta_tc::project(qt, P, XH, Y, K, N, T, 0); });
                    if (nw == 0) t_auto = t;
                    if (T == 16 && nw && std::getenv("VTC_SWEEP")) std::printf("\n   nw %2d: %.3f ms, %2d CTAs/SM, %4d CTAs, %4d slots", nw, t, glimmer::volta_tc::debug_blocks_per_sm(qt, nw), N / 32, 80 * glimmer::volta_tc::debug_blocks_per_sm(qt, nw));
                    if (t < t1) { t1 = t; best = nw; }
                }
                glimmer::volta_tc::debug_force_warps(0);
                glimmer::volta_tc::project(qt, P, XH, Y, K, N, T, 0);
                cudaDeviceSynchronize();
            } cut();
            const double e1 = err(got, ref);
            double e0 = 0, t0 = 0;
            if (T == 16) {
                glimmer::glimmer_quantize_q8_1(X, q8, K, T, 0);
                t0 = ms([&] { glimmer::glimmer_gemv_q8_1(qt, W, q8, Y, K, N, T, 0); }); cut(); e0 = err(got, ref);
                tot[0] += t0; tot[1] += t1;
                std::printf(" T16 tc %.3f ms err %.1e (%.0f GB/s) nw %d auto %.3f (nw %d), int8 %.3f ms err %.1e |", t1, e1, w.size() / t1 / 1e6, best, t_auto, glimmer::volta_tc::debug_tuned_warps(qt, K, N, 16), t0, e0);
            } else std::printf(" T%d %.3f ms err %.1e |", T, t1, e1);
        }
        std::puts(""); std::fflush(stdout);
        cudaFree(W); cudaFree(P); cudaFree(X); cudaFree(XH); cudaFree(XP); cudaFree(q8); cudaFree(Y); cudaFree(D);
    }
    std::printf("sum T16: int8 %.2f ms, tc %.2f ms; last error %s\n", tot[0], tot[1], cudaGetErrorString(cudaGetLastError()));
}
