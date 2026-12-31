// tests/cuda/qsa_index_check.cu - the fused indexer launch of a sparse attention layer (qsa_index.cu) against the engine's present kernels, byte for byte,
// and the time of both chains.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// For every width two copies of the indexer's state live through the same chat: seven steps in a row from cells 0, 97, 5001 and 30002 (so blocks are completed
// at every place inside a step), after each step the engine's commit with fewer tokens kept than sent (tail back from the copy, the kept raw keys appended
// again).  One copy takes the present launches, the other the fused one.  After every step and every commit all of it is compared: raw keys, queries, tail,
// its copy, spare key, pooled keys, block position, the block scores and the chosen cells.  Then the end of the capacity, and image positions.
//
// usage: qsa_index_check [width]      Link with the engine's kernel library as the engine builds it (qsa_index.cu needs --use_fast_math).
// Last line: "VERDICT: SAME ..." with exit code 0, or "VERDICT: DIFFERENT ..." with exit code 1.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_index.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nVERDICT: DIFFERENT (the check could not run)\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

static constexpr int N = 2048, D = 128, IQ = 4, MT = 32, CELLS = 32768, BLOCKS = CELLS / 4 + 1, CAP = 2112;
static constexpr float EPS = 1e-6f;
template <class T> static T* dev(size_t n) { T* p = nullptr; OK(cudaMalloc(&p, n * sizeof(T))); OK(cudaMemset(p, 0, n * sizeof(T))); OK(cudaDeviceSynchronize()); return p; }
template <class T> static std::vector<T> host(const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
// The kernels run on a non-blocking stream, which does not wait for the default stream: a clear (and a small upload) may still be under way when its call
// returns and would then wipe finished results.  So everything on the card is finished before and after each of them.
template <class T> static void up(T* p, const std::vector<T>& v) {
    OK(cudaDeviceSynchronize());
    OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    OK(cudaDeviceSynchronize());
}
static void fill(void* p, int byte, size_t bytes) { OK(cudaDeviceSynchronize()); OK(cudaMemset(p, byte, bytes)); OK(cudaDeviceSynchronize()); }

struct State {   // everything a sparse layer's indexer keeps or hands on
    float *raw, *query, *tail, *snap, *dead, *pooled, *scores;
    int32_t *block_pos, *ids;
    State() : raw(dev<float>((MT + 1) * D)), query(dev<float>((MT + 1) * IQ * D)), tail(dev<float>(3 * D)), snap(dev<float>(3 * D)), dead(dev<float>(D)),
              pooled(dev<float>((size_t) (BLOCKS + 1) * D)), scores(dev<float>((size_t) (MT + 1) * BLOCKS)), block_pos(dev<int32_t>(1)), ids(dev<int32_t>((size_t) (MT + 1) * CAP)) {}
    QsaIndexerBuffers buffers() const { return QsaIndexerBuffers{tail, dead, pooled, block_pos}; }
};
template <class T> static bool same(const T* a, const T* b, size_t n) { return std::memcmp(host(a, n).data(), host(b, n).data(), n * sizeof(T)) == 0; }

static double graph_us(cudaStream_t s, int links, const std::function<void()>& chain) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = pdl_supported();
    for (int i = 0; i < links; ++i) chain();
    pdl_scope() = false;
    OK(cudaStreamEndCapture(s, &g));
    OK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t e0, e1;
    OK(cudaEventCreate(&e0));
    OK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < 12; ++r) {
        OK(cudaEventRecord(e0, s));
        OK(cudaGraphLaunch(ge, s));
        OK(cudaEventRecord(e1, s));
        OK(cudaEventSynchronize(e1));
        float m = 0;
        OK(cudaEventElapsedTime(&m, e0, e1));
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    OK(cudaEventDestroy(e0));
    OK(cudaEventDestroy(e1));
    OK(cudaGraphExecDestroy(ge));
    OK(cudaGraphDestroy(g));
    return ms[ms.size() / 2] * 1000.0 / links;
}

int main(int argc, char** argv) {
    // as in the server's exact mode on an RTX 50 card; above 8 tokens the present products are the exact ones only with this switch
    setenv("STRATA_KQP_CUDA", "1", 0);
    setenv("STRATA_DF_PDL", "1", 0);
    const int only = argc > 1 ? std::atoi(argv[1]) : 0;
    const QsaShapes s = qsa_real_shapes();
    if (s.idx_dim != D || s.idx_n_head != IQ || s.idx_block != 4 || s.n_rot != 64) { std::printf("VERDICT: DIFFERENT (this build has another geometry)\n"); return 1; }
    const RopeScaling scaling;
    cudaStream_t st;
    OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto floats = [&](size_t n, float k, float base = 0.0f) { std::vector<float> v(n); for (auto& f : v) f = base + k * nd(rng); return v; };
    auto bf16 = [&](size_t n, float k) { std::vector<uint16_t> v(n); for (auto& u : v) { const float f = k * nd(rng); uint32_t b; std::memcpy(&b, &f, 4); u = (uint16_t) (b >> 16); } return v; };
    uint16_t *wk = dev<uint16_t>((size_t) D * N), *wq = dev<uint16_t>((size_t) IQ * D * N);
    up(wk, bf16((size_t) D * N, 0.02f)); up(wq, bf16((size_t) IQ * D * N, 0.02f));
    float *gk = dev<float>(D), *gq = dev<float>(D), *x = dev<float>((size_t) MT * N);
    up(gk, floats(D, 0.2f, 1.0f)); up(gq, floats(D, 0.2f, 1.0f));
    int32_t *steps = dev<int32_t>(MT * kStepCount), *pos = dev<int32_t>(MT * IQ), *keep = dev<int32_t>(MT);
    uint32_t* ctr = dev<uint32_t>(kQsaIndexCounters);
    State a, b;
    int bad = 0, cases = 0;

    auto present = [&](const State& q, int T) {   // verify.cpp's launches, in its order
        bf16_gemv_fp32_mmvf_multi(x, N, wk, q.raw, D, N, D, T, st);
        copy_from_mapped(q.snap, q.tail, 3 * D, st);
        native_qsa_indexer_append_steps(q.raw, steps + kStepPos, kStepCount, T, 0, gk, EPS, q.buffers(), s, CELLS, scaling, st);
        bf16_gemv_fp32_mmvf_multi(x, N, wq, q.query, IQ * D, N, IQ * D, T, st);
        native_qsa_rms_norm_rope(q.query, D, gq, q.query, T * IQ, D, 64, EPS, scaling, pos, st);
    };
    auto fused = [&](const State& q, int T) {
        QsaIndexFuse f;
        f.x = x; f.w_key = wk; f.w_query = wq; f.gamma_key = gk; f.gamma_query = gq; f.epsilon = EPS;
        f.raw = q.raw; f.query = q.query; f.tail_snap = q.snap; f.tail = q.tail; f.dead = q.dead; f.pooled = q.pooled; f.block_pos = q.block_pos;
        f.max_cells = CELLS; f.steps = steps; f.positions = pos; f.counters = ctr;
        if (!qsa_index_fuse(f, s, scaling, T, st)) { std::printf("qsa_index_fuse declined %d tokens\n", T); ++bad; }
    };
    auto scores = [&](const State& q, int T) {
        qsa_block_scores(q.pooled, q.dead, q.query, steps, T, BLOCKS, s, q.scores, st);
        qsa_block_topk(q.scores, steps, T, BLOCKS, CAP, s, q.ids, st);
    };
    auto set_steps = [&](int p0, int T) {
        std::vector<int32_t> hs(MT * kStepCount), hp(MT * IQ);
        for (int t = 0; t < MT; ++t) {
            const int64_t n_kv = std::min<int64_t>(p0 + t + 1, CELLS);
            hs[t * kStepCount + kStepPos] = p0 + t;
            hs[t * kStepCount + kStepNKv] = (int32_t) n_kv;
            hs[t * kStepCount + kStepNBid] = (int32_t) (n_kv / 4);
            hs[t * kStepCount + kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
            for (int h = 0; h < IQ; ++h) hp[t * IQ + h] = p0 + t;
        }
        (void) T;
        up(steps, hs); up(pos, hp);
    };
    auto state_same = [&](std::string& why) {
        if (!same(a.tail, b.tail, 3 * D)) why += " tail";
        if (!same(a.snap, b.snap, 3 * D)) why += " tail-copy";
        if (!same(a.dead, b.dead, D)) why += " spare-key";
        if (!same(a.pooled, b.pooled, (size_t) (BLOCKS + 1) * D)) why += " pooled";
        if (!same(a.block_pos, b.block_pos, 1)) why += " block-position";
        return why.empty();
    };
    // one step on both states, everything compared; then a commit of `kept` tokens on both, everything kept compared
    auto step = [&](int p0, int T, int kept, float size) {
        std::string why;
        up(x, floats((size_t) MT * N, size));
        set_steps(p0, T);
        for (const State* q : {&a, &b}) {
            fill(q->raw, 0xab, (MT + 1) * D * 4); fill(q->query, 0xab, (MT + 1) * IQ * D * 4);
            fill(q->scores, 0xab, (size_t) (MT + 1) * BLOCKS * 4); fill(q->ids, 0xab, (size_t) (MT + 1) * CAP * 4);
        }
        present(a, T); scores(a, T);
        fused(b, T); scores(b, T);
        OK(cudaStreamSynchronize(st));
        if (!same(a.raw, b.raw, (MT + 1) * D)) why += " raw-keys";
        if (!same(a.query, b.query, (MT + 1) * IQ * D)) why += " queries";
        if (!same(a.scores, b.scores, (size_t) (MT + 1) * BLOCKS)) why += " scores";
        if (!same(a.ids, b.ids, (size_t) (MT + 1) * CAP)) why += " chosen-cells";
        const auto c = host(ctr, kQsaIndexCounters);
        if (std::any_of(c.begin(), c.end(), [](uint32_t v) { return v != 0; })) why += " counters-left";
        state_same(why);
        if (why.empty()) {   // the engine's commit: the tail back, the kept tokens appended again, -1 for the others
            std::vector<int32_t> hk(MT);
            for (int t = 0; t < MT; ++t) hk[t] = t < kept ? p0 + t : -1;
            up(keep, hk);
            for (const State* q : {&a, &b}) {
                copy_from_mapped(q->tail, q->snap, 3 * D, st);
                native_qsa_indexer_append_steps(q->raw, keep, 1, T, 0, gk, EPS, q->buffers(), s, CELLS, scaling, st);
            }
            OK(cudaStreamSynchronize(st));
            if (!state_same(why)) why += " after the commit";
        }
        return why.empty() ? why : why + " (cell " + std::to_string(p0) + ", kept " + std::to_string(kept) + ")";
    };
    auto fresh = [&](const std::vector<float>& t, const std::vector<float>& d, const std::vector<float>& p) {
        for (const State* q : {&a, &b}) { up(q->tail, t); up(q->dead, d); up(q->pooled, p); fill(q->block_pos, 0, 4); fill(q->snap, 0, 3 * D * 4); }
    };
    const std::vector<float> keys = floats((size_t) (BLOCKS + 1) * D, 0.09f), spare = floats(D, 0.09f);

    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32}) {
        if (only && T != only) continue;
        std::string why;
        int n = 0;
        for (int c0 : {0, 97, 5001, 30002}) {
            fresh(floats(3 * D, 1.0f), spare, keys);
            int p = c0;
            for (int i = 0; i < 7 && why.empty(); ++i, ++n) {
                const int kept = i == 0 ? T : 1 + (int) (rng() % (unsigned) T);
                why = step(p, T, kept, i == 3 ? 40.0f : 1.0f);
                p += kept;
            }
        }
        if (why.empty()) {   // the last cells of the capacity: tokens past it change nothing
            fresh(floats(3 * D, 1.0f), spare, keys);
            why = step(CELLS - 1 - T / 2, T, 1, 1.0f);
            if (!why.empty()) why += " (end of the capacity)";
        }
        if (why.empty()) {   // image positions: another rotary position per section
            std::vector<int32_t> tab((size_t) (CELLS + MT) * 3);
            for (int i = 0; i < CELLS + MT; ++i) { tab[i * 3] = i / 2; tab[i * 3 + 1] = i / 2 + i % 7; tab[i * 3 + 2] = i / 2 + i % 5; }
            int32_t* d = dev<int32_t>(tab.size());
            up(d, tab);
            mrope_table_set(d);
            fresh(floats(3 * D, 1.0f), spare, keys);
            why = step(1000 + T % 4, T, (T + 1) / 2, 1.0f);
            mrope_table_set(nullptr);
            OK(cudaFree(d));
            if (!why.empty()) why += " (image positions)";
        }
        ++cases;
        if (!why.empty()) ++bad;
        // the times: the chain up to and with the block scores, at 5,000 and at 30,000 cells
        double us[2][2];
        for (int k = 0; k < 2; ++k) {
            fresh(floats(3 * D, 1.0f), spare, keys);
            set_steps(k ? 30000 : 5000, T);
            us[k][0] = graph_us(st, 20, [&] { present(a, T); qsa_block_scores(a.pooled, a.dead, a.query, steps, T, BLOCKS, s, a.scores, st); });
            us[k][1] = graph_us(st, 20, [&] { fused(b, T); qsa_block_scores(b.pooled, b.dead, b.query, steps, T, BLOCKS, s, b.scores, st); });
        }
        std::printf("%2d tokens, %2d steps: %-9s 5,000 cells %6.1f -> %6.1f us, 30,000 cells %6.1f -> %6.1f us%s\n", T, n + 2, why.empty() ? "same" : "DIFFERENT",
                    us[0][0], us[0][1], us[1][0], us[1][1], why.c_str());
        std::fflush(stdout);
    }
    const bool ok = bad == 0 && cases > 0;
    std::printf("VERDICT: %s (%d widths, %d problems)\n", ok ? "SAME" : "DIFFERENT", cases, bad);
    return ok ? 0 : 1;
}
