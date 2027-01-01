// tests/cuda/dense_check.cu - gdn_wide.cu (STRATA_DENSE_WIDE, STRATA_GDN_WIDE, STRATA_GDN_FUSE) against the engine's own kernels run token by token:
// every byte of every output and of the committed states, then the times of a chain of layers, old and new, with the weights in the L2 cache and not.
//
//   dense_check [-t]     -t: compare only, no times.   Last line: the verdict.  Exit code 0 = every byte the same, 1 = not.
//
// Link with the engine's libraries (scripts/kernel_check.sh).
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nDENSE CHECK: FAILED (a CUDA call failed)\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

static std::mt19937 rng(11);
static constexpr int N = 2048, C = 8192, VD = 4096, HK = 16, HV = 32, S = 128, MT = 32;
static constexpr size_t NST = (size_t) S * HV * S, NHI = (size_t) C * 3;
static const int kTs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32};
static uint16_t half_of(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
template <class T> static T* dev(size_t n) { T* p = nullptr; OK(cudaMalloc((void**) &p, n * sizeof(T))); OK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T* dev(const std::vector<T>& v, int copies = 1) { T* p = nullptr; OK(cudaMalloc((void**) &p, v.size() * sizeof(T) * copies)); for (int i = 0; i < copies; ++i) OK(cudaMemcpy(p + v.size() * i, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> host(const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static std::vector<float> normals(size_t n, float scale) { std::normal_distribution<float> d(0.0f, scale); std::vector<float> v(n); for (float& f : v) f = d(rng); return v; }
static std::vector<uint8_t> q80(int in, int out) {
    std::vector<uint8_t> w((size_t) in / 32 * out * 34);
    for (size_t b = 0; b * 34 < w.size(); ++b) {
        const uint16_t d = half_of(0.0005f + 0.004f * (float) (rng() % 1000) / 1000.0f);
        std::memcpy(&w[b * 34], &d, 2);
        for (int i = 0; i < 32; i += 4) { const uint32_t r = rng(); std::memcpy(&w[b * 34 + 2 + i], &r, 4); }
        if (b % 97 == 0) std::memset(&w[b * 34 + 2], 0, 32);
    }
    return w;
}
static std::vector<uint8_t> q81(int in, int rows) {
    std::vector<uint8_t> x((size_t) in / 32 * rows * 36);
    for (size_t b = 0; b * 36 < x.size(); ++b) {
        const uint16_t d = half_of(0.001f + 0.02f * (float) (rng() % 1000) / 1000.0f), z = half_of(0.5f);
        std::memcpy(&x[b * 36], &d, 2); std::memcpy(&x[b * 36 + 2], &z, 2);
        for (int i = 0; i < 32; ++i) x[b * 36 + 4 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    return x;
}
static size_t off(const float* a, const float* b, size_t n) { size_t k = 0; for (size_t i = 0; i < n; ++i) k += std::memcmp(a + i, b + i, 4) != 0; return k; }

static size_t g_bad = 0, g_cases = 0, g_declined = 0;
static void result(const std::string& what, size_t bad) {
    ++g_cases; g_bad += bad != 0;
    if (bad) { std::printf("  DIFFERS  %-60s %zu values\n", what.c_str(), bad); std::fflush(stdout); }
}

// a chain in a captured graph as the verify window makes it; median us per link
template <class F> static double timed(cudaStream_t s, int links, F&& link) {
    cudaGraph_t g; cudaGraphExec_t ge; cudaEvent_t e0, e1;
    OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = pdl_supported();
    for (int i = 0; i < links; ++i) link(i);
    pdl_scope() = false;
    OK(cudaStreamEndCapture(s, &g)); OK(cudaGraphInstantiate(&ge, g, 0)); OK(cudaEventCreate(&e0)); OK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < 15; ++r) {
        OK(cudaEventRecord(e0, s)); OK(cudaGraphLaunch(ge, s)); OK(cudaEventRecord(e1, s)); OK(cudaEventSynchronize(e1));
        float m = 0; OK(cudaEventElapsedTime(&m, e0, e1)); ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    OK(cudaGraphExecDestroy(ge)); OK(cudaGraphDestroy(g)); OK(cudaEventDestroy(e0)); OK(cudaEventDestroy(e1));
    return ms[ms.size() / 2] * 1000.0 / links;
}
static void engine_products(const void* x, int in, int T, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, cudaStream_t s) {
#if STRATA_VERIFY_MAX_T > 16
    if (n1 > 0 && T > 16 && native_q8_0_tc_exact_w32_multi(x, in, T, w0, y0, n0, w1, y1, n1, nullptr, nullptr, 0, s)) return;
#endif
    native_mmvq(8, w0, x, y0, in, n0, T, s);
    if (n1 > 0) native_mmvq(8, w1, x, y1, in, n1, T, s);
}

int main(int argc, char** argv) {
    const bool times = !(argc > 1 && std::strcmp(argv[1], "-t") == 0);
#if !defined(_WIN32)   // the engine's defaults in the exact mode, for the comparison of times
    for (const char* k : {"STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA", "STRATA_MMVQ_WIDE_EXACT", "STRATA_DF_PDL", "STRATA_Q8X"}) setenv(k, "1", 0);
#endif
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    gdn_wide_force(1, 1, 1, -1, 0);
    gdn_wide_prepare(s);   // prints what it found
    OK(cudaStreamSynchronize(s));
    { int d = 0, u = 0; OK(cudaGetDevice(&d)); OK(cudaDeviceGetAttribute(&u, cudaDevAttrMultiProcessorCount, d)); std::printf("%d units: form 1 of the products (dp4a) %s\n", u, u >= 100 ? "runs" : "needs 100, so form 0 runs in its place"); }

    // ================================================== the products
    struct Shape { int in, n0, n1, n2; const char* name; } shapes[] = {{2048, 8192, 4096, 0, "qkv + gate"}, {4096, 2048, 0, 0, "output"}, {2048, 8192, 512, 512, "attention q + k + v"}, {512, 2048, 0, 0, "shared expert down"}};
    for (const Shape& sh : shapes) {
        const int ns[3] = {sh.n0, sh.n1, sh.n2}, tot = sh.n0 + sh.n1 + sh.n2, xb = sh.in / 32 * 36;
        uint8_t* w[3] = {}; float* y[3] = {}; float* one[3] = {};
        for (int i = 0; i < 3; ++i) if (ns[i]) { w[i] = dev(q80(sh.in, ns[i])); y[i] = dev<float>((size_t) ns[i] * (MT + 1)); one[i] = dev<float>((size_t) ns[i] * MT); }
        uint8_t* x = dev(q81(sh.in, MT)); OK(cudaDeviceSynchronize());
        gdn_wide_force(0, 99, 0, 0, 0);
        for (int i = 0; i < 3; ++i) for (int t = 0; t < MT && ns[i]; ++t) native_mmvq(8, w[i], x + (size_t) t * xb, one[i] + (size_t) t * ns[i], sh.in, ns[i], 1, s);
        OK(cudaStreamSynchronize(s));
        std::vector<float> want[3]; for (int i = 0; i < 3; ++i) if (ns[i]) want[i] = host(one[i], (size_t) ns[i] * MT);
        for (int T : kTs)
            for (int c = 0; c < 4; ++c) {
                const int early = c & 1, form = c >> 1;
                gdn_wide_force(1, 1, 0, 0, early ? 15 : 0);
                gdn_wide_force_form(form);
                const std::string name = std::string(sh.name) + ", " + std::to_string(T) + " rows, form " + std::to_string(form) + (early ? ", early trigger" : "");
                for (int rep = 0; rep < 3; ++rep) {
                    for (int i = 0; i < 3; ++i) if (ns[i]) OK(cudaMemsetAsync(y[i], 0xff, (size_t) ns[i] * (MT + 1) * 4, s));
                    if (!native_q8w_multi(x, sh.in, T, w[0], y[0], ns[0], w[1], y[1], ns[1], w[2], y[2], ns[2], s)) { ++g_declined; std::printf("  DECLINED %s\n", name.c_str()); break; }
                    OK(cudaStreamSynchronize(s));
                    size_t bad = 0;
                    for (int i = 0; i < 3; ++i) if (ns[i]) {
                        const std::vector<float> got = host(y[i], (size_t) ns[i] * (MT + 1));
                        bad += off(got.data(), want[i].data(), (size_t) ns[i] * T);
                        for (size_t k = (size_t) ns[i] * T; k < got.size(); ++k) { uint32_t u; std::memcpy(&u, &got[k], 4); bad += u != 0xffffffffu; }   // nothing behind the result
                    }
                    result(name, bad);
                }
            }
        std::printf("products %-22s %5d x %4d: compared\n", sh.name, tot, sh.in); std::fflush(stdout);
        for (int i = 0; i < 3; ++i) if (ns[i]) { cudaFree(w[i]); cudaFree(y[i]); cudaFree(one[i]); }
        cudaFree(x);
    }

    // ================================================== the layer behind its products
    std::vector<uint16_t> bf(2 * HV * N); { std::normal_distribution<float> d(0.0f, 0.03f); for (uint16_t& u : bf) { const float f = d(rng); uint32_t b; std::memcpy(&b, &f, 4); u = (uint16_t) (b >> 16); } }
    std::vector<float> ssm(HV); for (float& f : ssm) f = -(0.05f + 1.5f * (float) (rng() % 1000) / 1000.0f);
    const std::vector<float> h_st = normals(NST, 0.02f), h_hi = normals(NHI, 0.7f);
    float *x = dev(normals((size_t) MT * N, 0.5f)), *cw = dev(normals((size_t) C * 4, 0.4f)), *dt = dev(normals(HV, 0.8f)), *sa = dev(ssm), *gam = dev(normals(S, 0.5f));
    uint16_t* wab = dev(bf);
    const int copies = times ? 7 : 1;   // of the layer's matrices: 250 MB, more than twice the L2 cache
    const std::vector<uint8_t> hq = q80(N, C), hz = q80(N, VD), ho = q80(VD, N);
    uint8_t *wq = dev(hq, copies), *wz = dev(hz, copies), *wo = dev(ho, copies), *xq = dev<uint8_t>((size_t) MT * VD / 32 * 36);
    int32_t* keep = dev<int32_t>(1);
    struct Out { float *st, *hi, *qkv, *z, *g, *b, *h, *y, *bo; uint8_t* yq; };
    auto outs = [&] { return Out{dev<float>(NST + NHI), nullptr, dev<float>((size_t) MT * C), dev<float>((size_t) MT * VD), dev<float>(MT * HV), dev<float>(MT * HV), dev<float>((size_t) MT * C), dev<float>((size_t) MT * VD), dev<float>((size_t) MT * N), dev<uint8_t>((size_t) MT * VD / 32 * 36)}; };
    Out a = outs(), n = outs();
    a.hi = a.st + NST; n.hi = n.st + NST;
    auto reset = [&](Out& o) { OK(cudaMemcpy(o.st, h_st.data(), NST * 4, cudaMemcpyHostToDevice)); OK(cudaMemcpy(o.hi, h_hi.data(), NHI * 4, cudaMemcpyHostToDevice)); };
    const float eps = 1e-6f;
    OK(cudaDeviceSynchronize());
    native_quantize_q8_1(x, xq, N, MT, s);
    // the engine, token by token, each token kept: the states after 1 .. 32 tokens
    gdn_wide_force(0, 99, 0, 0, 0);
    reset(a);
    const int32_t k1 = 1; OK(cudaMemcpy(keep, &k1, 4, cudaMemcpyHostToDevice));
    OK(cudaDeviceSynchronize());
    std::vector<std::vector<float>> st_after(MT + 1);
    for (int t = 0; t < MT; ++t) {
        const uint8_t* xt = xq + (size_t) t * (N / 32 * 36);
        uint8_t* yt = a.yq + (size_t) t * (VD / 32 * 36);
        native_mmvq(8, wq, xt, a.qkv + (size_t) t * C, N, C, 1, s);
        native_mmvq(8, wz, xt, a.z + (size_t) t * VD, N, VD, 1, s);
        gdn_ab_multi(x + (size_t) t * N, wab, wab + HV * N, dt, sa, a.g + t * HV, a.b + t * HV, N, HV, 1, s);
        gdn_conv_l2_multi(a.hi, a.qkv + (size_t) t * C, cw, a.h + (size_t) t * C, C, 2 * HK, eps, 1, s, 0, true);
        gdn_step_norm_multi(a.st, a.h + (size_t) t * C, C, a.g + t * HV, a.b + t * HV, a.z + (size_t) t * VD, gam, eps, a.y + (size_t) t * VD, HK, HV, 1, keep, s, 0, yt);
        native_mmvq(8, wo, yt, a.bo + (size_t) t * N, VD, N, 1, s);
        OK(cudaStreamSynchronize(s));
        st_after[t + 1] = host(a.st, NST + NHI);
    }
    std::vector<float> h0 = h_st; h0.insert(h0.end(), h_hi.begin(), h_hi.end()); st_after[0] = h0;
    const auto rq = host(a.qkv, (size_t) MT * C), rz = host(a.z, (size_t) MT * VD), rg = host(a.g, MT * HV), rb = host(a.b, MT * HV), rh = host(a.h, (size_t) MT * C), ry = host(a.y, (size_t) MT * VD), ro = host(a.bo, (size_t) MT * N);
    const auto ryq = host(a.yq, (size_t) MT * VD / 32 * 36);
    size_t sums = 0;
    auto layer = [&](int T, bool commit, const Out& o, int copy) {
        GdnWideLayer l;
        l.xq = xq; l.x = x; l.w_qkv = wq + hq.size() * copy; l.w_z = wz + hz.size() * copy; l.qkv = o.qkv; l.z = o.z; l.wa = wab; l.wb = wab + HV * N; l.dt = dt; l.ssm_a = sa;
        l.gate = o.g; l.beta = o.b; l.state = o.st; l.hist = o.hi; l.conv_w = cw; l.h = o.h; l.gamma = gam; l.y = o.y; l.xq_out = o.yq;
        l.n_embd = N; l.channels = C; l.value_dim = VD; l.h_k = HK; l.h_v = HV; l.T = T; l.eps = eps; l.commit = commit;
        return l;
    };
    // the new chain as verify.cpp launches it (one stream: the side streams change no value)
    auto run_new = [&](const GdnWideLayer& l, const GdnWidePlan& p, const Out& o, int copy) {
        if (p.product) gdn_wide_products(l, p.product == 1, p.gates, s);
        else engine_products(xq, N, l.T, l.w_qkv, o.qkv, C, l.w_z, o.z, VD, s);
        if (p.product == 2) native_mmvq(8, l.w_z, xq, o.z, N, VD, l.T, s);
        if (!(p.product && p.gates)) { if (p.gates) gdn_wide_gates(l, s); else gdn_ab_multi(x, l.wa, l.wb, dt, sa, o.g, o.b, N, HV, l.T, s); }
        if (p.state) gdn_wide_state(l, p.state, nullptr, s);
        else { gdn_conv_l2_multi(o.hi, o.qkv, cw, o.h, C, 2 * HK, eps, l.T, s, 0, l.commit); gdn_step_norm_multi(o.st, o.h, C, o.g, o.b, o.z, gam, eps, o.y, HK, HV, l.T, l.commit ? keep : nullptr, s, 0, o.yq); }
        native_mmvq(8, wo + ho.size() * copy, o.yq, o.bo, VD, N, l.T, s);
    };
    for (int T : kTs)
        for (int dense = 0; dense < 3; ++dense)
            for (int state = 0; state < 3; ++state)
                for (int early = 0; early < (dense ? 4 : 2); ++early)   // bit 0: the trigger, bit 1: the form of the products
                    for (int commit = 0; commit < (T == 1 ? 2 : 1); ++commit) {
                        if (dense == 0 && state == 0) continue;
                        gdn_wide_force(dense, 1, state, 1, (early & 1) ? 15 : 0);
                        gdn_wide_force_form(early >> 1);
                        reset(n);
                        const std::string name = "layer, " + std::to_string(T) + " tokens, dense " + std::to_string(dense) + ", state " + std::to_string(state) + ((early & 1) ? ", early" : "") + ((early & 2) ? ", form 1" : "") + (commit ? ", keeps its token" : "");
                        OK(cudaMemset(n.y, 0xff, (size_t) MT * VD * 4)); OK(cudaMemset(n.h, 0xff, (size_t) MT * C * 4)); OK(cudaMemset(n.bo, 0xff, (size_t) MT * N * 4)); OK(cudaDeviceSynchronize());
                        const GdnWideLayer l = layer(T, commit != 0, n, 0);
                        const GdnWidePlan p = gdn_wide_plan(l);
                        if (p.product != dense || p.state != state || !p.gates) { ++g_declined; std::printf("  DECLINED %s (product %d, state %d, gates %d)\n", name.c_str(), p.product, p.state, (int) p.gates); continue; }
                        run_new(l, p, n, 0);
                        OK(cudaStreamSynchronize(s));
                        result(name + ": qkv", off(host(n.qkv, (size_t) T * C).data(), rq.data(), (size_t) T * C));
                        result(name + ": z", off(host(n.z, (size_t) T * VD).data(), rz.data(), (size_t) T * VD));
                        result(name + ": alpha", off(host(n.g, T * HV).data(), rg.data(), T * HV));
                        result(name + ": beta", off(host(n.b, T * HV).data(), rb.data(), T * HV));
                        result(name + ": convolution", off(host(n.h, (size_t) T * C).data(), rh.data(), (size_t) T * C));
                        result(name + ": y", off(host(n.y, (size_t) T * VD).data(), ry.data(), (size_t) T * VD));
                        result(name + ": output", off(host(n.bo, (size_t) T * N).data(), ro.data(), (size_t) T * N));
                        const auto q = host(n.yq, (size_t) T * VD / 32 * 36);
                        size_t bad = 0;
                        for (size_t i = 0; i < q.size(); ++i) { const bool sum = i % 36 == 2 || i % 36 == 3; (sum ? sums : bad) += q[i] != ryq[i]; }
                        result(name + ": q8_1 of y", bad);
                        result(name + ": state behind the window", off(host(n.st, NST + NHI).data(), st_after[commit ? 1 : 0].data(), NST + NHI));
                        if (!commit)   // what the window's commit makes of the new outputs, for every number of kept tokens it can have
                            for (int kept : {1, (T + 1) / 2, T}) {
                                const int32_t v = kept; OK(cudaMemcpy(keep, &v, 4, cudaMemcpyHostToDevice));
                                reset(n); OK(cudaDeviceSynchronize());
                                gdn_conv_commit(n.hi, n.qkv, C, keep, s);
                                gdn_step_norm_multi(n.st, n.h, C, n.g, n.b, n.z, gam, eps, n.y, HK, HV, T, keep, s, T);
                                OK(cudaStreamSynchronize(s));
                                result(name + ": committed state, " + std::to_string(kept) + " kept", off(host(n.st, NST + NHI).data(), st_after[kept].data(), NST + NHI));
                            }
                        OK(cudaMemcpy(keep, &k1, 4, cudaMemcpyHostToDevice));
                    }
    std::printf("layers: compared; bytes of the q8_1 block sums (read by no Q8_0 product) that differ: %zu\n", sums);

    if (times) {
        std::printf("\nus per layer in a linked graph (input products, gates, convolution, state step, norm, output product; one stream)\n%6s | %8s %8s %8s %8s %8s | %8s %8s %8s %8s %8s\n%6s | %8s %8s %8s %8s %8s | %8s %8s %8s %8s %8s\n", "", "memory:", "", "", "", "",
                    "in L2:", "", "", "", "", "tokens", "engine", "dense", "state 1", "both", "dense, f1", "engine", "dense", "state 1", "both", "dense, f1");
        for (int T : {1, 2, 4, 8, 12, 16, 24, 32}) {
            std::printf("%6d |", T);
            for (int warm = 0; warm < 2; ++warm) {
                const int kinds[5][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 1}};
                for (const auto& k : kinds) {
                    gdn_wide_force(k[0], 1, k[1], (k[0] || k[1]) ? 1 : 0, 0);
                    gdn_wide_force_form(k[2]);
                    const double us = timed(s, 14, [&](int i) {
                        const int c = warm ? 0 : i % copies;
                        const GdnWideLayer l = layer(T, false, n, c);
                        run_new(l, gdn_wide_plan(l), n, c);
                    });
                    std::printf(" %8.1f", us);
                }
                std::printf(warm ? "\n" : " |");
            }
            std::fflush(stdout);
        }
        std::printf("\nus per product in a linked graph; form 0: tensor cores, form 1: dp4a\n%6s | %8s %8s %8s %8s | %8s %8s %8s %8s\n%6s | %8s %8s %8s %8s | %8s %8s %8s %8s\n", "", "memory:", "", "", "", "in L2:", "", "", "",
                    "tokens", "input 0", "input 1", "output 0", "output 1", "input 0", "input 1", "output 0", "output 1");
        for (int T : {4, 8, 9, 12, 16, 17, 24, 32}) {
            std::printf("%6d |", T);
            for (int warm = 0; warm < 2; ++warm) {
                for (int c = 0; c < 4; ++c) {   // input: with the gates in its first blocks
                    gdn_wide_force(1, 1, 0, 1, 0);
                    gdn_wide_force_form(c & 1);
                    std::printf(" %8.1f", timed(s, 28, [&](int i) {
                        const int k = warm ? 0 : i % copies;
                        if (c < 2) gdn_wide_products(layer(T, false, n, k), true, true, s);
                        else native_mmvq(8, wo + ho.size() * k, n.yq, n.bo, VD, N, T, s);
                    }));
                }
                std::printf(warm ? "\n" : " |");
            }
            std::fflush(stdout);
        }
    }
    const bool ok = g_bad == 0 && g_declined == 0 && g_cases > 0;
    std::printf("\nDENSE CHECK: %s (%zu comparisons, %zu differ, %zu cases declined)\n", ok ? "ALL BYTES THE SAME" : "FAILED", g_cases, g_bad, g_declined);
    return ok ? 0 : 1;
}