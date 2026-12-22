// The Xing4 mHC CUDA path against its host reference: gates without eps, Sinkhorn comb, collapsed streams,
// and the comb-mixed residual update. Shapes are the real model's (hc=4) plus a smaller one for the guards.
#include "strata/xing4_gguf/hc.hpp"
#include "strata/xing4_gguf/ihc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double worst(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0.0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs((double) a[i] - (double) b[i]));
    return w;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

void run_case(int hc, int hidden, int n_tok, float eps, int iters) {
    const int n_out = 2 * hc + hc * hc;
    const int flat_n = hc * hidden;
    const int hc_width = flat_n;

    std::mt19937 rng(20261217u + (unsigned) hc * 100u + (unsigned) n_tok);
    std::normal_distribution<float> nd(0.0f, 0.45f);
    std::vector<float> x((size_t) n_tok * hc * hidden), fn((size_t) n_out * flat_n);
    std::vector<float> scale = {0.73f, 1.17f, 0.61f}, base((size_t) n_out);
    for (float& v : x) v = nd(rng);
    for (float& v : fn) v = nd(rng) / std::sqrt((float) flat_n);
    for (float& v : base) v = nd(rng);

    std::vector<float> hpre((size_t) n_tok * hc), hpost((size_t) n_tok * hc),
        hcomb((size_t) n_tok * hc * hc), hcol((size_t) n_tok * hidden), hscratch((size_t) flat_n + n_out);
    strata::xing4_0::hc_pre_streams(x.data(), fn.data(), base.data(), scale.data(), hc, hidden, n_tok, eps, iters,
                                    eps, -30.0f, 30.0f, hpre.data(), hpost.data(), hcomb.data(), hcol.data(),
                                    hscratch.data());

    float *dx = upload(x), *dfn = upload(fn), *dscale = upload(scale), *dbase = upload(base);
    float *dmixes = nullptr, *dpre = nullptr, *dpost = nullptr, *dcomb = nullptr, *dcol = nullptr;
    void* dscratch = nullptr;
    cudaMalloc(&dmixes, (size_t) n_tok * n_out * sizeof(float));
    cudaMalloc(&dpre, (size_t) n_tok * hc * sizeof(float));
    cudaMalloc(&dpost, (size_t) n_tok * hc * sizeof(float));
    cudaMalloc(&dcomb, (size_t) n_tok * hc * hc * sizeof(float));
    cudaMalloc(&dcol, (size_t) n_tok * hidden * sizeof(float));
    cudaMalloc(&dscratch, strata::xing4_0::hc_scratch_bytes(hc_width, n_tok));
    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    strata::xing4_0::hc_pre_streams(dx, dfn, 0, dscale, dbase, hidden, hc, n_tok, n_out, eps, iters, eps, -30.0f,
                                    30.0f, dscratch, dmixes, dpre, dpost, dcomb, dcol, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> gpre((size_t) n_tok * hc), gpost((size_t) n_tok * hc),
        gcomb((size_t) n_tok * hc * hc), gcol((size_t) n_tok * hidden);
    cudaMemcpy(gpre.data(), dpre, gpre.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpost.data(), dpost, gpost.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gcomb.data(), dcomb, gcomb.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gcol.data(), dcol, gcol.size() * 4, cudaMemcpyDeviceToHost);
    const std::string tag = "hc=" + std::to_string(hc) + " hidden=" + std::to_string(hidden) +
                            " tok=" + std::to_string(n_tok);
    check(worst(hpre, gpre) < 3e-6, tag + ": pre gates (no epsilon)");
    check(worst(hpost, gpost) < 3e-6, tag + ": post is 2*sigmoid (no epsilon)");
    check(worst(hcomb, gcomb) < 2e-6, tag + ": Sinkhorn comb matches the reference order");
    check(worst(hcol, gcol) < 2e-5, tag + ": collapsed = sum_k pre_k * original stream_k");

    std::vector<float> y((size_t) n_tok * hidden), hout((size_t) n_tok * hc * hidden);
    for (float& v : y) v = nd(rng);
    strata::xing4_0::hc_post_streams(hpost.data(), hcomb.data(), y.data(), x.data(), hc, hidden, n_tok, hout.data());
    float* dy = upload(y);
    float* dout = nullptr;
    cudaMalloc(&dout, hout.size() * 4);
    strata::xing4_0::hc_post_streams(dpost, dcomb, dy, dx, hc, hidden, n_tok, dout, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> gout(hout.size());
    cudaMemcpy(gout.data(), dout, gout.size() * 4, cudaMemcpyDeviceToHost);
    check(worst(hout, gout) < 5e-6, tag + ": new_k = post_k*y + sum_j comb[k][j]*residual_j");

    cudaFree(dx);
    cudaFree(dfn);
    cudaFree(dscale);
    cudaFree(dbase);
    cudaFree(dmixes);
    cudaFree(dpre);
    cudaFree(dpost);
    cudaFree(dcomb);
    cudaFree(dcol);
    cudaFree(dscratch);
    cudaFree(dy);
    cudaFree(dout);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: nothing to check\n");
        return 0;
    }
    run_case(4, 16, 3, 1e-6f, 20);
    run_case(4, 32, 5, 1e-6f, 7);
    run_case(2, 16, 1, 1e-6f, 20);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
