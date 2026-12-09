// src/kernels/lora_head_parity.cpp - the LoRA kernels on the output head's slot (strata/kernels/lora.hpp,
// LoraTarget::kHead) at the Qwen4-35B-A3B head's shape: n_embd 2048 -> n_vocab 248320, rank 37 (the shape of the
// community lm_head-only adapter of #8232), against a host reference in double precision.
//   1. logits += B (A x) for 1, 2, 3, 4, 8 and 16 tokens (the decode / MTP-verify windows' head chunks), fp32 x, and
//      300 tokens (the eager tiled path), against double precision; two adapters stacked on the head (rank 37 + 8).
//   2. the slot table: the head's slot is covered, the layers' slots are not, a call on them leaves y untouched.
//   3. switched off: the logits BITWISE unchanged, eager and replayed from a graph captured while on; on again, the
//      same graph adds the adapter again.
//   4. the kernel time per call at 1, 4 and 8 tokens (printed, not checked).

#include "strata/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "lora_head_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc");
    return p;
}
template <class T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs < 1) {
        std::printf("lora_head_parity: no GPU, skipped\n");
        return 77;
    }
    constexpr int64_t L = 40, N = 2048, V = 248320, R = 37, R2 = 8;
    std::mt19937 rng(20261207);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // two files on the head, as the loader stacks them: B already times s = scale * alpha / r
    const float s1 = 1.0f, s2 = -0.5f * 16.0f / (float) R2;
    std::vector<float> a1((size_t) (R * N)), b1((size_t) (V * R)), a2((size_t) (R2 * N)), b2((size_t) (V * R2));
    for (float& v : a1) v = nd(rng) * 0.02f;
    for (float& v : b1) v = nd(rng) * 0.5f;
    for (float& v : a2) v = nd(rng) * 0.02f;
    for (float& v : b2) v = nd(rng) * 0.5f;
    std::vector<k::LoraLayerHost> slots((size_t) (L * (int64_t) k::LoraTarget::kCount));
    k::LoraLayerHost& head = slots[(size_t) ((int64_t) k::LoraTarget::kHead * L)];
    const bool stacked = head.stack(N, V, R, s1, a1, b1) && head.stack(N, V, R2, s2, a2, b2);
    std::string err;
    if (!stacked || !k::lora_upload(slots, L, err)) { std::fprintf(stderr, "lora_upload: %s\n", err.c_str()); return 2; }
    const int64_t hs = k::lora().slot(k::LoraTarget::kHead);

    std::printf("2. the slot table\n");
    bool layers_free = true;
    for (int64_t l = 0; l < L; ++l) layers_free &= !k::lora().covers(k::LoraTarget::kMixerOut, l);
    check(hs == L && k::lora().covers(k::LoraTarget::kHead) && layers_free, "the head's slot (n_layers) is covered, no layer's is");
    check(k::lora().n_out[(size_t) hs] == V && k::lora().rank_max == R + R2, "n_out = n_vocab, rank 37 + 8 stacked");

    constexpr int64_t TMAX = 300;
    std::vector<float> x((size_t) (TMAX * N)), y0((size_t) (TMAX * V));
    for (float& v : x) v = nd(rng);
    for (float& v : y0) v = nd(rng) * 4.0f;
    float* dx = dalloc<float>(x.size());
    float* dy = dalloc<float>(y0.size());
    up(dx, x);

    // the reference: y0 + s1 B1 (A1 x) + s2 B2 (A2 x), in double precision
    auto reference_rows = [&](int64_t n) {
        std::vector<double> want((size_t) (n * V));
        std::vector<double> h1((size_t) R), h2((size_t) R2);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t j = 0; j < R; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < N; ++i) acc += (double) a1[(size_t) (j * N + i)] * x[(size_t) (t * N + i)];
                h1[(size_t) j] = acc;
            }
            for (int64_t j = 0; j < R2; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < N; ++i) acc += (double) a2[(size_t) (j * N + i)] * x[(size_t) (t * N + i)];
                h2[(size_t) j] = acc;
            }
            for (int64_t o = 0; o < V; ++o) {
                double acc = y0[(size_t) (t * V + o)];
                for (int64_t j = 0; j < R; ++j) acc += (double) s1 * b1[(size_t) (o * R + j)] * h1[(size_t) j];
                for (int64_t j = 0; j < R2; ++j) acc += (double) s2 * b2[(size_t) (o * R2 + j)] * h2[(size_t) j];
                want[(size_t) (t * V + o)] = acc;
            }
        }
        return want;
    };
    auto rel_err = [&](const std::vector<float>& got, const std::vector<double>& want, int64_t n) {
        double worst = 0.0;
        for (size_t i = 0; i < (size_t) (n * V); ++i)
            worst = std::max(worst, std::fabs(got[i] - want[i]) / std::max(1.0, std::fabs(want[i])));
        return worst;
    };

    std::printf("1. logits += B (A x) on the head slot against double precision\n");
    const std::vector<double> want300 = reference_rows(TMAX);
    for (const int64_t n : {1, 2, 3, 4, 8, 16, 300}) {
        up(dy, y0);
        k::lora_apply(hs, dx, N, n, dy, V, nullptr);
        ck(cudaDeviceSynchronize(), "apply");
        const std::vector<float> got = down(dy, (size_t) (n * V));
        double e = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            e = std::max(e, std::fabs(got[i] - want300[i]) / std::max(1.0, std::fabs(want300[i])));
        char what[112];
        std::snprintf(what, sizeof what, "%3lld tokens: rel err %.2e (< 1e-5)", (long long) n, e);
        check(e < 1e-5, what);
    }
    {
        up(dy, y0);
        for (int64_t l = 0; l < L; ++l) k::lora_apply(k::lora().slot(k::LoraTarget::kMixerOut, l), dx, N, 4, dy, V, nullptr);
        ck(cudaDeviceSynchronize(), "apply layers");
        const std::vector<float> got = down(dy, (size_t) (4 * V));
        bool same = true;
        for (size_t i = 0; i < got.size(); ++i) same &= got[i] == y0[i];
        check(same, "a call on an uncovered (layer) slot leaves the logits untouched");
    }

    std::printf("2b. a wide window in one slice: the same logits as two chunks\n");
    {
        // verify.cpp's single-pass head reads output.weight once for every row of the window and adds the
        // adapter's delta afterwards; the narrow path adds after each chunk instead.  Both orders must land on
        // the same logits, which is what lets the single-pass read stay on with a head adapter loaded.
        constexpr int64_t TW = 12;               // a window of 12 rows, i.e. chunks of 8 and 4
        const std::vector<double> wantW = reference_rows(TW);
        up(dy, y0);
        for (int64_t h0 = 0; h0 < TW; h0 += 8)
            k::lora_apply(hs, dx + h0 * N, N, std::min<int64_t>(TW - h0, 8), dy + h0 * V, V, nullptr);
        ck(cudaDeviceSynchronize(), "apply per chunk");
        const std::vector<float> chunked = down(dy, (size_t) (TW * V));
        up(dy, y0);
        k::lora_apply(hs, dx, N, TW, dy, V, nullptr);
        ck(cudaDeviceSynchronize(), "apply one slice");
        const std::vector<float> whole = down(dy, (size_t) (TW * V));
        bool bitwise = true;
        for (size_t i = 0; i < whole.size(); ++i) bitwise &= whole[i] == chunked[i];
        check(bitwise, "12 rows in one call == chunks of 8 and 4, bitwise");
        const double e_chunked = rel_err(chunked, wantW, TW), e_whole = rel_err(whole, wantW, TW);
        char what[128];
        std::snprintf(what, sizeof what, "both orders against double: %.2e / %.2e (< 1e-5)", e_chunked, e_whole);
        check(e_chunked < 1e-5 && e_whole < 1e-5, what);
    }

    std::printf("3. the request switch\n");
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    k::lora_apply(hs, dx, N, 4, dy, V, s);
    ck(cudaStreamEndCapture(s, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    k::lora_set_enabled(false);
    {
        bool same = true;
        for (const int64_t n : {1, 4, 16, 300}) {
            up(dy, y0);
            k::lora_apply(hs, dx, N, n, dy, V, nullptr);
            ck(cudaDeviceSynchronize(), "apply off");
            const std::vector<float> got = down(dy, (size_t) (n * V));
            for (size_t i = 0; i < got.size(); ++i) same &= got[i] == y0[i];
        }
        check(same, "off, eager 1 / 4 / 16 / 300 tokens: logits bitwise unchanged");
        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "replay off");
        ck(cudaStreamSynchronize(s), "sync");
        const std::vector<float> got = down(dy, (size_t) (4 * V));
        bool same_g = true;
        for (size_t i = 0; i < got.size(); ++i) same_g &= got[i] == y0[i];
        check(same_g, "off, graph captured while on: logits bitwise unchanged");
    }
    k::lora_set_enabled(true);
    {
        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "replay on");
        ck(cudaStreamSynchronize(s), "sync");
        const double e = rel_err(down(dy, (size_t) (4 * V)), want300, 4);
        char what[112];
        std::snprintf(what, sizeof what, "on again, the same graph: rel err %.2e (< 1e-5)", e);
        check(e < 1e-5, what);
    }

    std::printf("4. kernel time (the head slot, rank %lld, %lld -> %lld)\n", (long long) (R + R2), (long long) N, (long long) V);
    for (const int64_t n : {1, 4, 8}) {
        for (int i = 0; i < 5; ++i) k::lora_apply(hs, dx, N, n, dy, V, s);
        ck(cudaStreamSynchronize(s), "warm");
        constexpr int kReps = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) k::lora_apply(hs, dx, N, n, dy, V, s);
        ck(cudaStreamSynchronize(s), "timed");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
        std::printf("  %lld token%s: %.1f us per call\n", (long long) n, n == 1 ? "" : "s", us);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(s);
    cudaFree(dx);
    cudaFree(dy);
    std::printf(g_fail ? "lora_head_parity: %d FAILED\n" : "lora_head_parity: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
