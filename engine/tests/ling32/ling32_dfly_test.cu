// tests/ling32/ling32_dfly_test.cu - the DFly drafter on the GPU, step by step against the NumPy float64 reference (ling32_dflyref.py, checked by dfly_check.py).
//   ling32_dfly_test FILE.strata OUTDIR [ctx_rows] [cut]
// Writes deterministic random tap rows / a final hidden into OUTDIR, runs DflyDrafter::update + draft once and dumps what the reference needs to recompute the same block:
// taps.f32, hfin.f32, z.f32 (after the five layers), hout.f32 [B][D], conf.f32 [B], screen.f32 [B][Vs], ids.i32 [B+1] (ids[0] = the anchor), cache0.f32 / cache4.f32 (latent rows of draft layers 0 / 4).
// Also self-tests the top-K kernel against a host sort, the Philox / trunc_probs path (spec_unit_probs) and the rejection-sampling kernel's distribution.
#include "ling32_dfly.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::ling32;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-112s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
template <class T> void dump(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}
template <class T> T* to_dev(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

// the top-K kernel against std::partial_sort (ties: lower index first), on rows with many equal values
void test_topk() {
    std::mt19937 rng(5);
    const int V = 157184, rows = 3;
    std::vector<float> x(static_cast<size_t>(rows) * V);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < V; ++i) x[static_cast<size_t>(r) * V + i] = (r == 2) ? static_cast<float>(static_cast<int>(rng() % 7)) : std::normal_distribution<float>(0, 3)(rng);
    float* dx = to_dev(x);
    float *dv; int* di;
    for (int K : {1, 20, 64}) {
        cudaMalloc(reinterpret_cast<void**>(&dv), rows * K * sizeof(float));
        cudaMalloc(reinterpret_cast<void**>(&di), rows * K * sizeof(int));
        strata::ling32::gpu::topk_rows(dx, rows, V, V, K, dv, di, nullptr);
        std::vector<float> hv(rows * K);
        std::vector<int> hi(rows * K);
        cudaMemcpy(hv.data(), dv, hv.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hi.data(), di, hi.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            std::vector<int> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            const float* row = x.data() + static_cast<size_t>(r) * V;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            for (int i = 0; i < K; ++i) ok = ok && hi[r * K + i] == idx[i] && hv[r * K + i] == row[idx[i]];
        }
        check(ok, "top-K kernel == host sort (K = " + std::to_string(K) + ", 3 rows of 157184, one with only 7 distinct values)");
        cudaFree(dv);
        cudaFree(di);
    }
    cudaFree(dx);
}

// trunc_probs against the baseline sampler's arithmetic (double on the host)
void test_probs() {
    std::vector<float> v = {5.0f, 4.2f, 4.1f, 3.0f, 2.5f, 1.0f, 0.5f, -1.0f};
    float *dv, *dp;
    int* dc;
    cudaMalloc(reinterpret_cast<void**>(&dv), 8 * 4);
    cudaMalloc(reinterpret_cast<void**>(&dp), 8 * 4);
    cudaMalloc(reinterpret_cast<void**>(&dc), 4);
    cudaMemcpy(dv, v.data(), 32, cudaMemcpyHostToDevice);
    bool ok = true;
    for (float top_p : {1.0f, 0.95f, 0.6f}) {
        strata::ling32::gpu::spec_unit_probs(dv, 8, 0.6f, top_p, dp, dc, nullptr);
        std::vector<float> pn(8);
        int cut;
        cudaMemcpy(pn.data(), dp, 32, cudaMemcpyDeviceToHost);
        cudaMemcpy(&cut, dc, 4, cudaMemcpyDeviceToHost);
        std::vector<double> p(8);
        double z = 0;
        for (int i = 0; i < 8; ++i) { p[i] = std::exp((v[i] - v[0]) / 0.6); z += p[i]; }
        double acc = 0;
        int hc = 8;
        if (top_p < 1.0f) for (int i = 0; i < 8; ++i) { acc += p[i] / z; if (acc >= top_p) { hc = i + 1; break; } }
        double zc = 0;
        for (int i = 0; i < hc; ++i) zc += p[i];
        ok = ok && cut == hc;
        for (int i = 0; i < 8; ++i) ok = ok && std::fabs(pn[i] - (i < hc ? p[i] / zc : 0.0)) < 1e-6;
    }
    check(ok, "temperature + top-p truncation == the baseline sampler's arithmetic (top_p 1, 0.95, 0.6)");
    cudaFree(dv); cudaFree(dp); cudaFree(dc);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "gemv") { std::string rep; const int f = dfly_gemv_selftest(rep); std::printf("%s%s (%d failures)\n", rep.c_str(), f ? "FAIL" : "PASS", f); return f ? 1 : 0; }
    if (argc < 3) { std::printf("usage: ling32_dfly_test FILE.strata OUTDIR [ctx_rows] [cut] | gemv\n"); return 2; }
    test_topk();
    test_probs();
    Ling32File f;
    std::string err;
    if (!f.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 2; }
    GpuModel m;
    LoadOptions lo;
    lo.load_dfly = true;
    lo.load_experts = false;
    lo.verify_upload = true;
    if (!m.load(f, lo, err)) { std::printf("load: %s\n", err.c_str()); return 1; }
    const Cfg& c = f.cfg();
    const int D = c.D, nt = 5, ctx = argc > 3 ? std::atoi(argv[3]) : 20;
    const float cut = argc > 4 ? static_cast<float>(std::atof(argv[4])) : 0.0f;
    check(m.dfl.loaded && m.dfl.taps.size() == 5 && m.dfl.B == 8, "drafter loaded: 5 taps, block " + std::to_string(m.dfl.B) + ", inter " + std::to_string(m.dfl.inter) + ", screen rows " + std::to_string(m.dfl.Vs));
    cudaStream_t st;
    cudaStreamCreate(&st);
    SpecParams sp;
    sp.ctx_window = 0;
    sp.cut = cut;
    DflyDrafter dr;
    dr.debug_keep = true;
    if (!dr.init(m, sp, ctx, 64, st, err)) { std::printf("drafter init: %s\n", err.c_str()); return 1; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> taps(static_cast<size_t>(ctx) * nt * D), hfin(D);
    for (auto& v : taps) v = nd(rng);
    for (auto& v : hfin) v = nd(rng);
    const std::string out = argv[2];
    dump(out + "/taps.f32", taps);
    dump(out + "/hfin.f32", hfin);
    float* dtaps = to_dev(taps);
    float* dh = to_dev(hfin);
    std::vector<int> ids(17, 0);
    ids[0] = 7;
    int* dids = to_dev(ids);
    dr.reset();
    dr.update(dtaps, ctx);
    dr.set_nacc(ctx, 0, ctx - 1);
    dr.commit();
    dr.draft(dh, dids);
    cudaStreamSynchronize(st);
    check(cudaGetLastError() == cudaSuccess, "update + draft ran without a CUDA error");
    std::vector<float> z, hout, conf, screen;
    dr.debug_block(z, hout, conf, screen);
    cudaMemcpy(ids.data(), dids, 17 * 4, cudaMemcpyDeviceToHost);
    SpecDevState hs;
    cudaMemcpy(&hs, dr.state(), sizeof hs, cudaMemcpyDeviceToHost);
    check(hs.len == ctx, "cache length " + std::to_string(hs.len) + " == " + std::to_string(ctx));
    std::printf("  anchor %d, drafted ids:", ids[0]);
    for (int i = 1; i <= dr.block(); ++i) std::printf(" %d", ids[i]);
    std::printf("\n  conf:");
    for (int i = 0; i < dr.block(); ++i) std::printf(" %.3f", conf[i]);
    std::printf("   D (cut %.2f) = %d\n", cut, hs.dnext);
    dump(out + "/z.f32", z);
    dump(out + "/hout.f32", hout);
    dump(out + "/conf.f32", std::vector<float>(conf.begin(), conf.begin() + dr.block()));
    dump(out + "/screen.f32", screen);
    dump(out + "/ids.i32", ids);
    std::vector<float> c0, c4;
    dr.debug_cache(0, ctx, c0);
    dr.debug_cache(4, ctx, c4);
    dump(out + "/cache0.f32", c0);
    dump(out + "/cache4.f32", c4);
    if (argc > 5 && std::string(argv[5]) == "bench") {   // real-shape timing of draft(K) and update(N) as captured graphs, and the per-stage profile
        dr.debug_keep = false;
        auto time_graph = [&](const char* what, const std::function<void()>& body) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
            body();
            cudaStreamEndCapture(st, &g);
            cudaGraphInstantiate(&ex, g, 0ULL);
            for (int r = 0; r < 5; ++r) cudaGraphLaunch(ex, st);
            cudaStreamSynchronize(st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            for (int r = 0; r < 50; ++r) cudaGraphLaunch(ex, st);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("BENCH %s as a graph: %.3f ms\n", what, ms / 50);
        };
        for (int K : {1, 3}) {
            std::printf("%s", dr.profile_report(dh, dids, K, 10).c_str());
            char nm[64];
            std::snprintf(nm, sizeof nm, "draft(K=%d)", K);
            time_graph(nm, [&] { dr.draft(dh, dids, K); });
        }
        for (int N : {1, 2, 3, 4, 9}) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "update(N=%d)", N);
            time_graph(nm, [&] { dr.update(dtaps, N); });
        }
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS (kernel parts; the drafter forward is compared by dfly_check.py)", g_fail);
    return g_fail ? 1 : 0;
}
