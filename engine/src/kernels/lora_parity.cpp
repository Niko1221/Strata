// src/kernels/lora_parity.cpp - the LoRA kernels (strata/kernels/lora.hpp) against a double-precision host reference.
// Synthetic adapter, no model.  The SYCL build compiles this same file.
//   1. y += B (A x) on every path: windows of 1..32 tokens (two kernels per 8 tokens), the prompt path above 32
//      (tiled), FP32 and FP16 inputs, ranks on both sides of 64, a stacked adapter, strided rows (the padding between
//      the rows stays as it was).
//   2. lora_apply_group (2 and 3 projections on one input) gives what one lora_apply per projection gives.
//   3. lora_add_rows: the draft head adds what the head adds on the same rows.
//   4. a captured graph replays the eager call (CUDA / HIP).
//   5. switched off, and on a slot without an adapter: y bitwise unchanged.
// The error of an output is measured against the sum of the absolute terms behind it, so cancellation cannot hide or
// fake a difference: |got - want| / (|y| + sum |B| |A| |x|).

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#else
#include <cuda_runtime.h>
#endif

#include "strata/kernels/lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

// ---- the device calls the test needs
#if defined(SYCL_LANGUAGE_VERSION)
void* g_stream = nullptr;
bool gpu_init() {
    g_stream = &dpct::get_in_order_queue();
    return dpct::get_in_order_queue().get_device().is_gpu();
}
void gpu_wait() { dpct::get_in_order_queue().wait_and_throw(); }
template <typename T> T* dalloc(size_t n) {
    T* p = sycl::malloc_device<T>(n, dpct::get_in_order_queue());
    if (p == nullptr) { std::fprintf(stderr, "device allocation failed\n"); std::exit(2); }
    return p;
}
void dfree(void* p) { sycl::free(p, dpct::get_in_order_queue()); }
template <typename T> void up(T* d, const std::vector<T>& h) { dpct::get_in_order_queue().memcpy(d, h.data(), h.size() * sizeof(T)).wait(); }
template <typename T> void down(std::vector<T>& h, const T* d) { dpct::get_in_order_queue().memcpy(h.data(), d, h.size() * sizeof(T)).wait(); }
#else
cudaStream_t g_stream = nullptr;
void ck(cudaError_t e, const char* w) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
    std::exit(2);
}
bool gpu_init() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return false;
    ck(cudaStreamCreate(&g_stream), "stream");
    return true;
}
void gpu_wait() { ck(cudaDeviceSynchronize(), "synchronize"); }
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}
void dfree(void* p) { ck(cudaFree(p), "free"); }
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> void down(std::vector<T>& h, const T* d) { ck(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "down"); }
#endif

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr double kTol = 1e-6;   // about 16 FP32 roundings of the sum of the absolute terms
constexpr int64_t L = 2;        // layer 0 has the adapter, layer 1 has none
constexpr int64_t N_IN = 2048;
std::mt19937 g_rng(20261230);
std::vector<k::LoraLayerHost> g_slots((size_t) (L * (int64_t) k::LoraTarget::kCount));

int64_t slot(k::LoraTarget t, int64_t layer = 0) { return (int64_t) t * L + layer; }
std::vector<float> normals(size_t n, float s) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = nd(g_rng);
    return v;
}
void add_adapter(k::LoraTarget t, int64_t n_out, int64_t rank, float scale) {
    k::LoraLayerHost& h = g_slots[(size_t) slot(t)];
    if (!h.stack(N_IN, n_out, rank, scale, normals((size_t) (rank * N_IN), 0.02f), normals((size_t) (n_out * rank), 0.02f))) {
        std::fprintf(stderr, "rank too large\n");
        std::exit(2);
    }
}

/// n rows of `width` values, `ld` apart, the padding filled with a marker.
constexpr float kPad = -12345.0f;
std::vector<float> rows_of(int64_t n, int64_t width, int64_t ld, float s) {
    std::vector<float> v((size_t) (n * ld), kPad);
    std::normal_distribution<float> nd(0.0f, s);
    for (int64_t t = 0; t < n; ++t)
        for (int64_t i = 0; i < width; ++i) v[(size_t) (t * ld + i)] = nd(g_rng);
    return v;
}
/// Random FP16 bits of magnitude 2^-5 .. 4 (normal numbers) and the value they stand for.
void f16_rows(int64_t n, int64_t width, int64_t ld, std::vector<uint16_t>& bits, std::vector<float>& value) {
    bits.assign((size_t) (n * ld), 0x7bff);
    value.assign((size_t) (n * ld), kPad);
    std::uniform_int_distribution<int> e(10, 16), m(0, 1023), s(0, 1);
    for (int64_t t = 0; t < n; ++t)
        for (int64_t i = 0; i < width; ++i) {
            const int ee = e(g_rng), mm = m(g_rng), ss = s(g_rng);
            bits[(size_t) (t * ld + i)] = (uint16_t) (ss << 15 | ee << 10 | mm);
            value[(size_t) (t * ld + i)] = (ss ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) mm / 1024.0f, ee - 15);
        }
}

struct Diff { double err = 0.0, moved = 0.0; bool pad = true; };
/// `got` against y0 + B (A x) for one slot: the largest error, and the largest share the adapter adds.
Diff compare(const k::LoraLayerHost& h, const std::vector<float>& x, int64_t ldx, int64_t n, const std::vector<float>& y0,
             const std::vector<float>& got, int64_t ldy) {
    Diff d;
    std::vector<double> z((size_t) h.rank), za((size_t) h.rank);
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t r = 0; r < h.rank; ++r) {
            double v = 0.0, a = 0.0;
            for (int64_t i = 0; i < h.n_in; ++i) {
                const double p = (double) h.a[(size_t) (r * h.n_in + i)] * x[(size_t) (t * ldx + i)];
                v += p;
                a += std::fabs(p);
            }
            z[(size_t) r] = v;
            za[(size_t) r] = a;
        }
        for (int64_t o = 0; o < h.n_out; ++o) {
            const double y = y0[(size_t) (t * ldy + o)];
            double v = 0.0, a = std::fabs(y);
            for (int64_t r = 0; r < h.rank; ++r) {
                const double b = h.b[(size_t) (o * h.rank + r)];
                v += b * z[(size_t) r];
                a += std::fabs(b) * za[(size_t) r];
            }
            d.err = std::max(d.err, std::fabs(got[(size_t) (t * ldy + o)] - (y + v)) / a);
            d.moved = std::max(d.moved, std::fabs(v) / a);
        }
        for (int64_t o = h.n_out; o < ldy; ++o) d.pad = d.pad && got[(size_t) (t * ldy + o)] == kPad;
    }
    return d;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_single(k::LoraTarget target, const char* name, int64_t n, bool f16, int64_t pad_x, int64_t pad_y) {
    const k::LoraLayerHost& h = g_slots[(size_t) slot(target)];
    const int64_t ldx = N_IN + pad_x, ldy = h.n_out + pad_y;
    std::vector<uint16_t> bits;
    std::vector<float> x;
    if (f16) f16_rows(n, N_IN, ldx, bits, x);
    else x = rows_of(n, N_IN, ldx, 1.0f);
    const std::vector<float> y0 = rows_of(n, h.n_out, ldy, 0.05f);
    std::vector<float> got(y0.size());
    float* dy = dalloc<float>(y0.size());
    up(dy, y0);
    // a dense call passes 0 for the strides, as the engine does
    const int64_t ax = pad_x ? ldx : 0, ay = pad_y ? ldy : 0;
    if (f16) {
        uint16_t* dx = dalloc<uint16_t>(bits.size());
        up(dx, bits);
        k::lora_apply_f16(slot(target), dx, ax, n, dy, ay, g_stream);
        gpu_wait();
        dfree(dx);
    } else {
        float* dx = dalloc<float>(x.size());
        up(dx, x);
        k::lora_apply(slot(target), dx, ax, n, dy, ay, g_stream);
        gpu_wait();
        dfree(dx);
    }
    down(got, dy);
    dfree(dy);
    const Diff d = compare(h, x, ldx, n, y0, got, ldy);
    char line[160];
    std::snprintf(line, sizeof line, "%s rank %lld, %lld tokens, %s%s: err %.1e", name, (long long) h.rank, (long long) n,
                  f16 ? "FP16" : "FP32", pad_x || pad_y ? ", strided" : "", d.err);
    check(d.err < kTol && d.moved > 1e-3 && d.pad, line);
}

void run_group(const std::vector<k::LoraTarget>& targets, int64_t n) {
    const std::vector<float> x = rows_of(n, N_IN, N_IN, 1.0f);
    float* dx = dalloc<float>(x.size());
    up(dx, x);
    const int64_t pad = 5;
    std::vector<k::LoraGroupItem> items;
    std::vector<std::vector<float>> y0;
    for (k::LoraTarget t : targets) {
        const int64_t ldy = g_slots[(size_t) slot(t)].n_out + pad;
        y0.push_back(rows_of(n, ldy - pad, ldy, 0.05f));
        k::LoraGroupItem it;
        it.slot = slot(t);
        it.y = dalloc<float>(y0.back().size());
        it.ldy = ldy;
        up(it.y, y0.back());
        items.push_back(it);
    }
    k::lora_apply_group(items.data(), (int) items.size(), dx, 0, n, g_stream);
    gpu_wait();
    double err = 0.0;
    bool ok = true;
    for (size_t i = 0; i < items.size(); ++i) {
        std::vector<float> got(y0[i].size());
        down(got, items[i].y);
        const Diff d = compare(g_slots[(size_t) items[i].slot], x, N_IN, n, y0[i], got, items[i].ldy);
        err = std::max(err, d.err);
        ok = ok && d.err < kTol && d.moved > 1e-3 && d.pad;
        dfree(items[i].y);
    }
    dfree(dx);
    char line[160];
    std::snprintf(line, sizeof line, "%zu projections on one input, %lld tokens: err %.1e", targets.size(), (long long) n, err);
    check(ok, line);
}

void run_unchanged(int64_t s, int64_t n_out, int64_t n, const char* what) {
    const std::vector<float> x = rows_of(n, N_IN, N_IN, 1.0f), y0 = rows_of(n, n_out, n_out, 0.05f);
    std::vector<float> got(y0.size());
    float* dx = dalloc<float>(x.size());
    float* dy = dalloc<float>(y0.size());
    up(dx, x);
    up(dy, y0);
    k::lora_apply(s, dx, 0, n, dy, 0, g_stream);
    gpu_wait();
    down(got, dy);
    dfree(dx);
    dfree(dy);
    check(same_bits(got, y0), std::string(what) + ", " + std::to_string(n) + " tokens: y unchanged");
}

}  // namespace

int main() try {
    using T = k::LoraTarget;
    if (!gpu_init()) { std::printf("lora_parity: no GPU, skipped\n"); return 77; }

    add_adapter(T::kMixerOut, 2048, 8, 1.0f);
    add_adapter(T::kMixerOut, 2048, 8, -0.5f);   // a second file on the same projection
    add_adapter(T::kAttnQ, 4099, 64, 1.0f);
    add_adapter(T::kAttnK, 512, 32, 1.0f);
    add_adapter(T::kAttnV, 512, 96, 1.0f);
    add_adapter(T::kGdnBeta, 32, 1, 1.0f);
    add_adapter(T::kHead, 5000, 80, 0.75f);
    std::string err;
    if (!k::lora_upload(g_slots, L, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::lora().covers(T::kMixerOut, 0) && !k::lora().covers(T::kMixerOut, 1) && !k::lora().covers(T::kGdnZ, 0),
          "covers(): the slots with an adapter only");

    std::printf("one projection\n");
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 19, 32, 33, 64, 300}) run_single(T::kMixerOut, "stacked", n, false, 0, 0);
    for (int64_t n : {1, 7, 40}) run_single(T::kMixerOut, "stacked", n, true, 0, 0);
    for (int64_t n : {1, 8, 130}) {
        run_single(T::kAttnQ, "4099 rows", n, false, 64, 3);
        run_single(T::kAttnV, "512 rows", n, false, 0, 7);
        run_single(T::kGdnBeta, "32 rows", n, false, 0, 0);
        run_single(T::kHead, "head", n, false, 0, 0);
    }

    std::printf("grouped\n");
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 21, 70}) run_group({T::kAttnK, T::kAttnV}, n);
    for (int64_t n : {1, 8, 70}) run_group({T::kAttnQ, T::kAttnK, T::kAttnV}, n);
    run_group({T::kAttnK, T::kGdnBeta}, 6);

    std::printf("draft head rows\n");
    {
        std::vector<int32_t> rows;
        for (int32_t r = 4999; r >= 0; r -= 7) rows.push_back(r);
        const bool added = k::lora_add_rows(T::kDraftHead, T::kHead, rows, err);
        check(added && k::lora().covers(T::kDraftHead), "lora_add_rows: the draft head is covered");
        // the reference is the head's own adapter on those rows
        const k::LoraLayerHost& head = g_slots[(size_t) slot(T::kHead)];
        k::LoraLayerHost& sub = g_slots[(size_t) slot(T::kDraftHead)];
        sub.rank = head.rank;
        sub.n_in = head.n_in;
        sub.n_out = (int64_t) rows.size();
        sub.a = head.a;
        for (int32_t r : rows) sub.b.insert(sub.b.end(), head.b.begin() + r * head.rank, head.b.begin() + (r + 1) * head.rank);
        if (added) for (int64_t n : {1, 8, 50}) run_single(T::kDraftHead, "draft head", n, false, 0, 0);
    }

#if !defined(SYCL_LANGUAGE_VERSION)
    std::printf("captured\n");
    for (int64_t n : {5, 32, 64}) {
        const k::LoraLayerHost& h = g_slots[(size_t) slot(T::kAttnK)];
        const std::vector<float> x = rows_of(n, N_IN, N_IN, 1.0f), y0 = rows_of(n, h.n_out, h.n_out, 0.05f);
        std::vector<float> got(y0.size());
        float* dx = dalloc<float>(x.size());
        float* dy = dalloc<float>(y0.size());
        up(dx, x);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal), "begin capture");
        k::lora_apply(slot(T::kAttnK), dx, 0, n, dy, 0, g_stream);
        ck(cudaStreamEndCapture(g_stream, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        bool ok = true;
        double worst = 0.0;
        for (int pass = 0; pass < 2; ++pass) {   // replayed: each launch adds the adapter once
            up(dy, y0);
            ck(cudaGraphLaunch(exec, g_stream), "launch");
            gpu_wait();
            down(got, dy);
            const Diff d = compare(h, x, N_IN, n, y0, got, h.n_out);
            worst = std::max(worst, d.err);
            ok = ok && d.err < kTol && d.moved > 1e-3;
        }
        k::lora_set_enabled(false);   // the captured graph follows the switch
        up(dy, y0);
        ck(cudaGraphLaunch(exec, g_stream), "launch off");
        gpu_wait();
        down(got, dy);
        ok = ok && same_bits(got, y0);
        k::lora_set_enabled(true);
        char line[160];
        std::snprintf(line, sizeof line, "graph, %lld tokens, replayed twice, then switched off: err %.1e", (long long) n, worst);
        check(ok, line);
        ck(cudaGraphExecDestroy(exec), "destroy");
        ck(cudaGraphDestroy(graph), "destroy");
        dfree(dx);
        dfree(dy);
    }
#endif

    std::printf("nothing to apply\n");
    run_unchanged(slot(T::kMixerOut, 1), 2048, 4, "a layer without an adapter");
    k::lora_set_enabled(false);
    check(!k::lora_enabled(), "lora_enabled() follows the switch");
    for (int64_t n : {1, 8, 100}) run_unchanged(slot(T::kMixerOut), 2048, n, "switched off");
    k::lora_set_enabled(true);
    run_single(T::kMixerOut, "back on, stacked", 3, false, 0, 0);

    std::printf(g_fail ? "lora_parity: %d FAILED\n" : "lora_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "lora_parity: %s\n", e.what());
    return 2;
}
