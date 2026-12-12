// src/kernels/lora_parity.cpp - the LoRA kernels (strata/kernels/lora.hpp) against a host reference.
//   1. y += B (A x) for 1, 3 and 8 tokens (the decode / verify launches), strided rows, against double precision.
//   2. the same for 300 tokens (the prompt path's tiled products), fp32 and FP16 activations.
//   3. switched off: y BITWISE unchanged, eager and replayed from a graph captured while on (the flag is read on
//      the device); switched on again, the same graph adds the adapter again.
//   4. a layer without an adapter is untouched; a captured call of more than kLoraCaptureTokens tokens throws.
//   5. in-place lora_update through an already-captured graph (same rank, smaller zero-padded rank, grow back, and
//      error rejections leaving GPU weights intact).

#include "strata/kernels/lora.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// max |got - want| / max(1, |want|) over the n x n_out outputs
double rel_err(const std::vector<float>& got, const std::vector<double>& want, int64_t n, int64_t n_out, int64_t ldy) {
    double worst = 0.0;
    for (int64_t t = 0; t < n; ++t)
        for (int64_t o = 0; o < n_out; ++o) {
            const double w = want[(size_t) (t * n_out + o)], g = got[(size_t) (t * ldy + o)];
            worst = std::max(worst, std::fabs(g - w) / std::max(1.0, std::fabs(w)));
        }
    return worst;
}

}  // namespace

int main() {
    constexpr int64_t L = 8, NIN = 6144, NOUT = 2560, R = 50, RW = 80, R1 = 32, R2 = 48, LDX = NIN + 64, LDY = NOUT + 32;
    constexpr int64_t kAdaptedLayer = 3, kUnadaptedLayer = 2, kWideRankLayer = 6, kStackedLayer = 7;
    constexpr float kScale = 0.75f;
    constexpr double kScale1 = 0.75, kAlpha1 = 32.0, kScale2 = -0.5, kAlpha2 = 32.0;
    std::mt19937 rng(4321), rng2(8765);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<k::LoraLayerHost> layers((size_t) L);
    k::LoraLayerHost& h = layers[(size_t) kAdaptedLayer];
    h.rank = R; h.n_in = NIN; h.n_out = NOUT;
    h.a.resize((size_t) (R * NIN));
    h.b.resize((size_t) (NOUT * R));
    for (float& v : h.a) v = nd(rng) * 0.02f;
    for (float& v : h.b) v = nd(rng) * 0.05f * kScale;   // the loader folds the scale into B
    layers[5] = h;                                       // a second adapted layer (5), kOff stays empty
    k::LoraLayerHost& hw = layers[(size_t) kWideRankLayer];
    hw.rank = RW; hw.n_in = NIN; hw.n_out = NOUT;
    hw.a.resize((size_t) (RW * NIN));
    hw.b.resize((size_t) (NOUT * RW));
    for (float& v : hw.a) v = nd(rng2) * 0.02f;
    for (float& v : hw.b) v = nd(rng2) * 0.05f * kScale;
    std::vector<float> a1((size_t) (R1 * NIN)), b1((size_t) (NOUT * R1)), a2((size_t) (R2 * NIN)), b2((size_t) (NOUT * R2));
    for (float& v : a1) v = nd(rng2) * 0.02f;
    for (float& v : b1) v = nd(rng2) * 0.05f;
    for (float& v : a2) v = nd(rng2) * 0.02f;
    for (float& v : b2) v = nd(rng2) * 0.05f;
    const float s1 = (float) (kScale1 * kAlpha1 / (double) R1);
    const float s2 = (float) (kScale2 * kAlpha2 / (double) R2);
    const bool stacked_ok = layers[(size_t) kStackedLayer].stack(NIN, NOUT, R1, s1, a1, b1) &&
                            layers[(size_t) kStackedLayer].stack(NIN, NOUT, R2, s2, a2, b2);
    std::string err;
    if (!k::lora_upload(layers, err)) { std::fprintf(stderr, "lora_upload: %s\n", err.c_str()); return 2; }
    check(k::lora().covers(kAdaptedLayer) && k::lora().covers(5) && k::lora().covers(kWideRankLayer) &&
              k::lora().covers(kStackedLayer) && !k::lora().covers(kUnadaptedLayer) && !k::lora().covers(L),
          "covers(): adapted layers only");
    check(k::lora_enabled(), "starts on");

    constexpr int64_t TMAX = 300;
    std::vector<float> x((size_t) (TMAX * LDX)), y0((size_t) (TMAX * LDY));
    for (float& v : x) v = nd(rng);
    for (float& v : y0) v = nd(rng);
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) x16[i] = strata::kernels::f16_from_f32(x[i]);
    float* dx = dalloc<float>(x.size());
    uint16_t* dx16 = dalloc<uint16_t>(x16.size());
    float* dy = dalloc<float>(y0.size());
    up(dx, x);
    up(dx16, x16);

    auto add_ab = [&](std::vector<double>& out, const std::vector<float>& a, const std::vector<float>& b,
                      int64_t r, double scale, int64_t n, bool f16) {
        std::vector<double> hv((size_t) r);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t j = 0; j < r; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < NIN; ++i) {
                    const float xv = f16 ? strata::kernels::f32_from_f16(x16[(size_t) (t * LDX + i)]) : x[(size_t) (t * LDX + i)];
                    acc += (double) a[(size_t) (j * NIN + i)] * xv;
                }
                hv[(size_t) j] = acc;
            }
            for (int64_t o = 0; o < NOUT; ++o) {
                double acc = 0.0;
                for (int64_t j = 0; j < r; ++j) acc += scale * (double) b[(size_t) (o * r + j)] * hv[(size_t) j];
                out[(size_t) (t * NOUT + o)] += acc;
            }
        }
    };
    auto y0_rows = [&](int64_t n) {
        std::vector<double> want((size_t) (n * NOUT));
        for (int64_t t = 0; t < n; ++t)
            for (int64_t o = 0; o < NOUT; ++o) want[(size_t) (t * NOUT + o)] = y0[(size_t) (t * LDY + o)];
        return want;
    };
    auto reference_for = [&](const k::LoraLayerHost& lh, int64_t n, bool f16) {
        std::vector<double> want = y0_rows(n);
        add_ab(want, lh.a, lh.b, lh.rank, 1.0, n, f16);
        return want;
    };
    auto reference = [&](int64_t n, bool f16) { return reference_for(h, n, f16); };
    auto reference_wide = [&](int64_t n, bool f16) {
        std::vector<double> want = y0_rows(n);
        add_ab(want, hw.a, hw.b, RW, 1.0, n, f16);
        return want;
    };
    auto reference_stack = [&](int64_t n, bool f16) {
        std::vector<double> want = y0_rows(n);
        add_ab(want, a1, b1, R1, kScale1 * kAlpha1 / (double) R1, n, f16);
        add_ab(want, a2, b2, R2, kScale2 * kAlpha2 / (double) R2, n, f16);
        return want;
    };

    std::printf("1-2. y += B (A x) against double precision\n");
    for (const int64_t n : {1, 3, 8, 300}) {
        for (const bool f16 : {false, true}) {
            up(dy, y0);
            if (f16) k::lora_apply_f16(kAdaptedLayer, dx16, LDX, n, dy, LDY, nullptr);
            else k::lora_apply(kAdaptedLayer, dx, LDX, n, dy, LDY, nullptr);
            ck(cudaDeviceSynchronize(), "apply");
            const double e = rel_err(down(dy, y0.size()), reference(n, f16), n, NOUT, LDY);
            char what[96];
            std::snprintf(what, sizeof what, "%3lld tokens, %s x: rel err %.2e (< 1e-4)", (long long) n, f16 ? "fp16" : "fp32", e);
            check(e < 1e-4, what);
        }
    }
    {   // the padding columns past n_out are never written
        up(dy, y0);
        k::lora_apply(kAdaptedLayer, dx, LDX, 300, dy, LDY, nullptr);
        const std::vector<float> got = down(dy, y0.size());
        bool pad_ok = true;
        for (int64_t t = 0; t < 300; ++t)
            for (int64_t o = NOUT; o < LDY; ++o) pad_ok &= got[(size_t) (t * LDY + o)] == y0[(size_t) (t * LDY + o)];
        check(pad_ok, "row padding untouched");
    }

    std::printf("3. the request switch\n");
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    k::lora_apply(kAdaptedLayer, dx, LDX, 8, dy, LDY, s);
    ck(cudaStreamEndCapture(s, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    k::lora_set_enabled(false);
    check(!k::lora_enabled(), "lora_set_enabled(false)");
    for (const int64_t n : {1, 8, 300}) {
        up(dy, y0);
        k::lora_apply(kAdaptedLayer, dx, LDX, n, dy, LDY, nullptr);
        k::lora_apply_f16(kAdaptedLayer, dx16, LDX, n, dy, LDY, nullptr);
        ck(cudaDeviceSynchronize(), "apply off");
        char what[96];
        std::snprintf(what, sizeof what, "off, %3lld tokens: y bitwise unchanged", (long long) n);
        check(std::memcmp(down(dy, y0.size()).data(), y0.data(), y0.size() * sizeof(float)) == 0, what);
    }
    up(dy, y0);
    ck(cudaGraphLaunch(exec, s), "launch off");
    ck(cudaStreamSynchronize(s), "sync off");
    check(std::memcmp(down(dy, y0.size()).data(), y0.data(), y0.size() * sizeof(float)) == 0,
          "off, the graph captured on: y bitwise unchanged");
    k::lora_set_enabled(true);
    up(dy, y0);
    ck(cudaGraphLaunch(exec, s), "launch on");
    ck(cudaStreamSynchronize(s), "sync on");
    check(rel_err(down(dy, y0.size()), reference(8, false), 8, NOUT, LDY) < 1e-4, "on again, the same graph: the adapter");

    {   // not a check: the cost per adapted layer, decode / verify windows and a prompt chunk
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        for (const int64_t n : {1, 4, 8, 300}) {
            for (int i = 0; i < 20; ++i) k::lora_apply(kAdaptedLayer, dx, LDX, n, dy, LDY, s);
            ck(cudaEventRecord(e0, s), "record");
            for (int i = 0; i < 500; ++i) k::lora_apply(kAdaptedLayer, dx, LDX, n, dy, LDY, s);
            ck(cudaEventRecord(e1, s), "record");
            ck(cudaEventSynchronize(e1), "timing");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  timing: %lld tokens, %.1f us per call (rank %lld, %lld -> %lld)\n", (long long) n,
                        1000.0f * ms / 500.0f, (long long) R, (long long) NIN, (long long) NOUT);
        }
        // as decode runs it: one graph of 48 adapted layers (layers 3 and 5 alternating), replayed
        for (const int64_t n : {1, 8}) {
            cudaGraph_t gg = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture 48");
            for (int l = 0; l < 48; ++l) k::lora_apply(l % 2 ? 5 : kAdaptedLayer, dx, LDX, n, dy, LDY, s);
            ck(cudaStreamEndCapture(s, &gg), "end 48");
            ck(cudaGraphInstantiate(&ge, gg, 0), "instantiate 48");
            for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(ge, s), "launch 48");
            ck(cudaEventRecord(e0, s), "record");
            for (int i = 0; i < 200; ++i) ck(cudaGraphLaunch(ge, s), "launch 48");
            ck(cudaEventRecord(e1, s), "record");
            ck(cudaEventSynchronize(e1), "timing 48");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  timing: %lld tokens, a graph of 48 layers: %.1f us per replay (%.2f us per layer)\n", (long long) n,
                        1000.0f * ms / 200.0f, 1000.0f * ms / 200.0f / 48.0f);
            (void) cudaGraphExecDestroy(ge);
            (void) cudaGraphDestroy(gg);
        }
        for (const int64_t n : {1, 8, 300}) {
            for (int i = 0; i < 20; ++i) k::lora_apply(kWideRankLayer, dx, LDX, n, dy, LDY, s);
            ck(cudaEventRecord(e0, s), "record");
            for (int i = 0; i < 500; ++i) k::lora_apply(kWideRankLayer, dx, LDX, n, dy, LDY, s);
            ck(cudaEventRecord(e1, s), "record");
            ck(cudaEventSynchronize(e1), "timing wide");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  timing: %lld tokens, %.1f us per call (rank %lld, %lld -> %lld)\n", (long long) n,
                        1000.0f * ms / 500.0f, (long long) RW, (long long) NIN, (long long) NOUT);
        }
        (void) cudaEventDestroy(e0);
        (void) cudaEventDestroy(e1);
    }

    std::printf("4. edges\n");
    up(dy, y0);
    k::lora_apply(kUnadaptedLayer, dx, LDX, 8, dy, LDY, nullptr);
    k::lora_apply(kUnadaptedLayer, dx, LDX, 300, dy, LDY, nullptr);
    ck(cudaDeviceSynchronize(), "apply unadapted");
    check(std::memcmp(down(dy, y0.size()).data(), y0.data(), y0.size() * sizeof(float)) == 0, "a layer without an adapter: untouched");
    bool threw = false;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture 2");
    try { k::lora_apply(kAdaptedLayer, dx, LDX, k::kLoraCaptureTokens + 1, dy, LDY, s); } catch (const std::runtime_error&) { threw = true; }
    cudaGraph_t g2 = nullptr;
    (void) cudaStreamEndCapture(s, &g2);
    if (g2) (void) cudaGraphDestroy(g2);
    (void) cudaGetLastError();
    check(threw, "captured call above kLoraCaptureTokens throws");
    check(!layers[(size_t) kStackedLayer].stack(NIN, NOUT, k::kLoraMaxRank, 1.0f, {}, {}), "stack above kLoraMaxRank rejected");

    std::printf("5. rank > 64 and stacked adapters\n");
    for (const int64_t n : {1, 8, 300}) {
        for (const bool f16 : {false, true}) {
            up(dy, y0);
            if (f16) k::lora_apply_f16(kWideRankLayer, dx16, LDX, n, dy, LDY, nullptr);
            else k::lora_apply(kWideRankLayer, dx, LDX, n, dy, LDY, nullptr);
            ck(cudaDeviceSynchronize(), "apply wide");
            const double e = rel_err(down(dy, y0.size()), reference_wide(n, f16), n, NOUT, LDY);
            char what[96];
            std::snprintf(what, sizeof what, "rank %lld, %3lld tokens, %s x: rel err %.2e (< 1e-4)",
                          (long long) RW, (long long) n, f16 ? "fp16" : "fp32", e);
            check(e < 1e-4, what);
        }
    }
    check(stacked_ok && layers[(size_t) kStackedLayer].rank == R1 + R2, "stacked rank is r1 + r2");
    for (const int64_t n : {1, 8, 300}) {
        for (const bool f16 : {false, true}) {
            up(dy, y0);
            if (f16) k::lora_apply_f16(kStackedLayer, dx16, LDX, n, dy, LDY, nullptr);
            else k::lora_apply(kStackedLayer, dx, LDX, n, dy, LDY, nullptr);
            ck(cudaDeviceSynchronize(), "apply stack");
            const double e = rel_err(down(dy, y0.size()), reference_stack(n, f16), n, NOUT, LDY);
            char what[96];
            std::snprintf(what, sizeof what, "stacked (%lld + %lld), %3lld tokens, %s x: rel err %.2e (< 1e-4)",
                          (long long) R1, (long long) R2, (long long) n, f16 ? "fp16" : "fp32", e);
            check(e < 1e-4, what);
        }
    }

    std::printf("6. in-place lora_update through a captured graph\n");
    {
        auto make_layers = [&](int64_t rank) {
            std::vector<k::LoraLayerHost> ls((size_t) L);
            k::LoraLayerHost lh;
            lh.rank = rank; lh.n_in = NIN; lh.n_out = NOUT;
            lh.a.resize((size_t) (rank * NIN));
            lh.b.resize((size_t) (NOUT * rank));
            for (float& v : lh.a) v = nd(rng) * 0.03f;
            for (float& v : lh.b) v = nd(rng) * 0.06f * kScale;
            ls[(size_t) kAdaptedLayer] = lh;
            ls[5] = lh;
            return ls;
        };

        std::vector<k::LoraLayerHost> layers2 = make_layers(R);
        std::string uerr;
        check(k::lora_update(layers2, uerr), "lora_update: full rank succeeds");
        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "launch after full-rank update");
        ck(cudaStreamSynchronize(s), "sync after full-rank update");
        const double e_full = rel_err(down(dy, y0.size()), reference_for(layers2[(size_t) kAdaptedLayer], 8, false), 8, NOUT, LDY);
        char what[128];
        std::snprintf(what, sizeof what, "captured graph after full-rank update: rel err %.2e (< 1e-4)", e_full);
        check(e_full < 1e-4, what);

        up(dy, y0);
        k::lora_apply(kAdaptedLayer, dx, LDX, 300, dy, LDY, nullptr);
        ck(cudaDeviceSynchronize(), "apply 300 after full-rank update");
        const double e_tiled = rel_err(down(dy, y0.size()), reference_for(layers2[(size_t) kAdaptedLayer], 300, false), 300, NOUT, LDY);
        std::snprintf(what, sizeof what, "eager tiled 300 after full-rank update: rel err %.2e (< 1e-4)", e_tiled);
        check(e_tiled < 1e-4, what);

        std::vector<k::LoraLayerHost> layers_half = make_layers(R / 2);
        uerr.clear();
        check(k::lora_update(layers_half, uerr), "lora_update: half rank (R/2) succeeds");
        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "launch after half-rank update");
        ck(cudaStreamSynchronize(s), "sync after half-rank update");
        const double e_half = rel_err(down(dy, y0.size()), reference_for(layers_half[(size_t) kAdaptedLayer], 8, false), 8, NOUT, LDY);
        std::snprintf(what, sizeof what, "captured graph after half-rank update: rel err %.2e (< 1e-4)", e_half);
        check(e_half < 1e-4, what);

        std::vector<k::LoraLayerHost> bad_rank = make_layers(R + 1);
        uerr.clear();
        check(!k::lora_update(bad_rank, uerr) && !uerr.empty(), "lora_update: rejects rank > allocated rank");

        std::vector<k::LoraLayerHost> bad_layer = make_layers(R / 2);
        bad_layer[(size_t) kUnadaptedLayer] = bad_layer[(size_t) kAdaptedLayer];
        uerr.clear();
        check(!k::lora_update(bad_layer, uerr) && !uerr.empty(), "lora_update: rejects activating unadapted layer");

        std::vector<k::LoraLayerHost> bad_count = make_layers(R / 2);
        bad_count.pop_back();
        uerr.clear();
        check(!k::lora_update(bad_count, uerr) && !uerr.empty(), "lora_update: rejects layer count mismatch");

        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "launch after rejected updates");
        ck(cudaStreamSynchronize(s), "sync after rejected updates");
        const double e_intact = rel_err(down(dy, y0.size()), reference_for(layers_half[(size_t) kAdaptedLayer], 8, false), 8, NOUT, LDY);
        std::snprintf(what, sizeof what, "rejected updates leave GPU weights intact: rel err %.2e (< 1e-4)", e_intact);
        check(e_intact < 1e-4, what);

        uerr.clear();
        check(k::lora_update(layers2, uerr), "lora_update: grows back from R/2 to full rank R");
        up(dy, y0);
        ck(cudaGraphLaunch(exec, s), "launch after grow-back update");
        ck(cudaStreamSynchronize(s), "sync after grow-back update");
        const double e_back = rel_err(down(dy, y0.size()), reference_for(layers2[(size_t) kAdaptedLayer], 8, false), 8, NOUT, LDY);
        std::snprintf(what, sizeof what, "captured graph after grow-back to R: rel err %.2e (< 1e-4)", e_back);
        check(e_back < 1e-4, what);
    }

    (void) cudaGraphExecDestroy(exec);
    (void) cudaGraphDestroy(graph);
    (void) cudaStreamDestroy(s);
    std::printf(g_fail ? "lora_parity: %d FAILED\n" : "lora_parity: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
