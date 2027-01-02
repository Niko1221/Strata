// tests/ling32/ling32_mla_exp_test.cu - the expanded-form MLA prefill (ling32_mla_exp.cu) against the engine's absorbed pipeline (mla_qabs + mla_attn, the fp32 scalar kernel + mla_out) and against the
// exact tensor-core absorbed kernel, on random data of the real geometry (H heads, nope 128, rope 64, vhead 128, kv_lora 512, fp32 latent cache), for several (tokens, position) shapes and slab sizes.
//   ling32_mla_exp_test [bench]      with "bench": also times a 2048-token chunk at 16384 context against the current tensor-core path
#include "ling32_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::ling32::gpu;
using strata::ling32::LatentFmt;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

#if defined(STRATA_USE_HIP)
// The HIP build has the expanded-form MLA under the names mla_exph_* (ling32_mla_exp_hip.cu: WMMA kernel, the cache format is an argument); this test's cache is the fp32 latent cache (cfmt 0).
inline void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) { mla_exph_convert_weights(bf16_in, n, fp16_out, s); }
inline size_t mla_exp_workspace_bytes(int nmax, int H, int slab) { return mla_exph_workspace_bytes(nmax, H, slab); }
inline void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                            size_t ws_bytes, int slab, cudaStream_t s) {
    mla_exph_prefill(q, cache, lat_stride, 0, wk16, wv16, gate, out, N, H, pos0, scale, ws, ws_bytes, slab, s);
}
#endif

namespace {
int g_fail = 0;
void check(bool ok, const char* what, double v) {
    std::printf("  %-96s %s  (%.3g)\n", what, ok ? "ok" : "FAIL", v);
    if (!ok) ++g_fail;
}
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }

template <class F> double time_ms(F f, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}

struct Data {
    int H, kv_cap;
    std::vector<float> q, cache, gate;
    std::vector<uint16_t> wk, wv;
    float *dq, *dcache, *dgate;
    uint16_t *dwk, *dwv, *dwk16, *dwv16;
};

Data make_data(int H, int N_cap, int kv_cap, unsigned seed) {
    Data d;
    d.H = H; d.kv_cap = kv_cap;
    const int NOPE = 128, ROPE = 64, QW = NOPE + ROPE, R = 512, W = R + ROPE, V = 128;
    const float scale = 1.0f / std::sqrt(192.0f);
    const float sq = std::sqrt(10.0f / (scale * std::sqrt(static_cast<float>(W))));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    d.q.resize(static_cast<size_t>(N_cap) * H * QW);
    d.cache.resize(static_cast<size_t>(kv_cap) * W);
    d.gate.resize(static_cast<size_t>(N_cap) * H);
    d.wk.resize(static_cast<size_t>(H) * NOPE * R);
    d.wv.resize(static_cast<size_t>(H) * V * R);
    for (auto& v : d.q) v = nd(rng) * 0.5f;
    for (auto& v : d.cache) v = nd(rng);
    for (auto& v : d.gate) v = nd(rng);
    for (auto& v : d.wk) v = f2bf(nd(rng) * 0.06f);
    for (auto& v : d.wv) v = f2bf(nd(rng) * 0.06f);
    (void)sq;
    CK(cudaMalloc(&d.dq, d.q.size() * 4)); CK(cudaMalloc(&d.dcache, d.cache.size() * 4)); CK(cudaMalloc(&d.dgate, d.gate.size() * 4));
    CK(cudaMalloc(&d.dwk, d.wk.size() * 2)); CK(cudaMalloc(&d.dwv, d.wv.size() * 2)); CK(cudaMalloc(&d.dwk16, d.wk.size() * 2)); CK(cudaMalloc(&d.dwv16, d.wv.size() * 2));
    CK(cudaMemcpy(d.dq, d.q.data(), d.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dcache, d.cache.data(), d.cache.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dgate, d.gate.data(), d.gate.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dwk, d.wk.data(), d.wk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dwv, d.wv.data(), d.wv.size() * 2, cudaMemcpyHostToDevice));
    mla_exp_convert_weights(d.dwk, d.wk.size(), d.dwk16, 0);
    mla_exp_convert_weights(d.dwv, d.wv.size(), d.dwv16, 0);
    CK(cudaDeviceSynchronize());
    return d;
}

void run_case(const Data& d, int N, int pos0, int slab, bool also_exact_tc) {
    const int H = d.H, NOPE = 128, ROPE = 64, R = 512, W = R + ROPE, V = 128;
    const float scale = 1.0f / std::sqrt(192.0f);
    float *qabs, *ctx, *ref, *ref2, *out, *ctx2;
    CK(cudaMalloc(&qabs, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx2, static_cast<size_t>(N) * H * R * 4));
    CK(cudaMalloc(&ref, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&ref2, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&out, static_cast<size_t>(N) * H * V * 4));
    int* dpos;
    CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
    mla_qabs(d.dq, d.dwk, qabs, N, H, NOPE, ROPE, R, 0);
    mla_attn(qabs, d.dq, d.dcache, dpos, ctx, N, H, NOPE, ROPE, R, scale, true, 0);
    mla_out(ctx, d.dwv, d.dgate, ref, N, H, V, R, 0);
    const size_t wsb = mla_attn_fast_workspace(N, H, NOPE, ROPE, R, pos0 + N, LatentFmt::F32, 2);
    void* ws;
    CK(cudaMalloc(&ws, wsb + 16));
    if (also_exact_tc) {
        mla_attn_fast(qabs, d.dq, d.dcache, dpos, ctx2, N, H, NOPE, ROPE, R, scale, LatentFmt::F32, pos0 + N, 2, ws, wsb, 0);
        mla_out(ctx2, d.dwv, d.dgate, ref2, N, H, V, R, 0);
    }
    const size_t eb = mla_exp_workspace_bytes(N, H, slab);
    void* ews;
    CK(cudaMalloc(&ews, eb));
    mla_exp_prefill(d.dq, d.dcache, W, d.dwk16, d.dwv16, d.dgate, out, N, H, pos0, scale, ews, eb, slab, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> r(static_cast<size_t>(N) * H * V), r2(r.size()), o(r.size());
    CK(cudaMemcpy(r.data(), ref, r.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r2.data(), ref2, r.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.data(), out, r.size() * 4, cudaMemcpyDeviceToHost));
    double md = 0, mr = 0, md2 = 0;
    bool finite = true;
    for (size_t i = 0; i < r.size(); ++i) {
        if (!std::isfinite(o[i])) finite = false;
        md = std::max(md, static_cast<double>(std::fabs(o[i] - r[i])));
        mr = std::max(mr, static_cast<double>(std::fabs(r[i])));
        if (also_exact_tc) md2 = std::max(md2, static_cast<double>(std::fabs(o[i] - r2[i])));
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d: expanded vs absorbed fp32 scalar (max |ref| %.3f)", N, pos0, slab, mr);
    check(finite && md < 2e-5 * std::max(1.0, mr), buf, md);
    if (also_exact_tc) {
        std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d: expanded vs absorbed exact tensor-core kernel", N, pos0, slab);
        check(md2 < 3e-5 * std::max(1.0, mr), buf, md2);
    }
    cudaFree(qabs); cudaFree(ctx); cudaFree(ctx2); cudaFree(ref); cudaFree(ref2); cudaFree(out); cudaFree(dpos); cudaFree(ws); cudaFree(ews);
}
}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) { std::printf("needs sm_80+: skipped\n"); return 0; }
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    {
        Data d = make_data(4, 96, 1500, 11);
        run_case(d, 40, 0, 64, true);        // first chunk, slab = 1 tile pair
        run_case(d, 70, 0, 256, true);
        run_case(d, 96, 1000, 128, true);    // later chunk: keys of earlier chunks in several slabs
        run_case(d, 33, 1400, 512, true);
        run_case(d, 17, 63, 64, true);       // ragged edges
    }
    {
        Data d = make_data(32, 300, 3600, 5);   // the real head count
        run_case(d, 300, 3000, 1024, true);
        run_case(d, 129, 0, 2048, true);
    }
    if (bench) {
        const int H = 32, N = 2048, pos0 = 14336, W = 576, R = 512, NOPE = 128, ROPE = 64, V = 128;
        Data d = make_data(H, N, pos0 + N, 3);
        const float scale = 1.0f / std::sqrt(192.0f);
        float *qabs, *ctx, *ref, *out;
        CK(cudaMalloc(&qabs, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx, static_cast<size_t>(N) * H * R * 4));
        CK(cudaMalloc(&ref, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&out, static_cast<size_t>(N) * H * V * 4));
        int* dpos;
        CK(cudaMalloc(&dpos, 4));
        CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
        const size_t wsb = mla_attn_fast_workspace(N, H, NOPE, ROPE, R, pos0 + N, LatentFmt::F32, 2);
        void* ws;
        CK(cudaMalloc(&ws, wsb + 16));
        const double t_abs = time_ms([&] {
            mla_qabs(d.dq, d.dwk, qabs, N, H, NOPE, ROPE, R, 0);
            mla_attn_fast(qabs, d.dq, d.dcache, dpos, ctx, N, H, NOPE, ROPE, R, scale, LatentFmt::F32, pos0 + N, 2, ws, wsb, 0);
            mla_out(ctx, d.dwv, d.dgate, ref, N, H, V, R, 0);
        }, 2);
        std::printf("N=%d context=%d: absorbed exact tensor-core path (qabs + attention + out): %.2f ms\n", N, pos0 + N, t_abs);
        for (int slab : {1024, 2048, 4096}) {
            const size_t eb = mla_exp_workspace_bytes(N, H, slab);
            void* ews;
            CK(cudaMalloc(&ews, eb));
            const double t = time_ms([&] { mla_exp_prefill(d.dq, d.dcache, W, d.dwk16, d.dwv16, d.dgate, out, N, H, pos0, scale, ews, eb, slab, 0); }, 2);
            std::printf("  expanded, slab %d keys (workspace %.0f MB): %.2f ms  (x%.2f)\n", slab, eb / 1048576.0, t, t_abs / t);
            cudaFree(ews);
        }
    }
    std::printf(g_fail ? "FAIL (%d failures)\n" : "PASS (0 failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
