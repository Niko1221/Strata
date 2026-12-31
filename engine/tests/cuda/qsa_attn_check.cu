// tests/cuda/qsa_attn_check.cu - qsa_attn.cu / qsa_attn_heads.cu (STRATA_QSA_ATTN_FUSE) against the engine's own kernels run token by token: q heads, the
// K/V pools behind the append and the q8_1 input of the output product, byte for byte; then the times of a chain of layers, old and new.
//
//   qsa_attn_check [-t]     -t: compare only, no times.   Last line: the verdict.  Exit code 0 = every byte the same, 1 = not.
//
// Link with the engine's libraries (scripts/kernel_check.sh).
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_attn.hpp"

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
#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nQSA ATTENTION CHECK: FAILED (a CUDA call failed)\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

static std::mt19937 rng(5);
static constexpr int HD = 256, NH = 16, NKV = 2, MT = 32;
static const int kTs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32};
static uint16_t half_of(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
template <class T> static T* dev(size_t n) { T* p = nullptr; OK(cudaMalloc((void**) &p, n * sizeof(T))); OK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static void put(T* p, const std::vector<T>& v) { OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }   // (followed by cudaDeviceSynchronize)
template <class T> static size_t off(const T* a, const T* b, size_t n) {
    std::vector<uint8_t> x(n * sizeof(T)), y(n * sizeof(T));
    OK(cudaMemcpy(x.data(), a, x.size(), cudaMemcpyDeviceToHost)); OK(cudaMemcpy(y.data(), b, y.size(), cudaMemcpyDeviceToHost));
    size_t k = 0;
    for (size_t i = 0; i < x.size(); ++i) k += x[i] != y[i];
    return k;
}
static std::vector<float> normals(size_t n, float s) { std::normal_distribution<float> d(0.0f, s); std::vector<float> v(n); for (float& f : v) f = d(rng); return v; }
static size_t g_cases = 0, g_bad = 0, g_declined = 0;
static void result(const std::string& what, size_t bad) {
    ++g_cases; g_bad += bad != 0;
    if (bad) { std::printf("  DIFFERS  %-70s %zu bytes\n", what.c_str(), bad); std::fflush(stdout); }
}

struct Pools { int8_t *k, *v; uint16_t *ks, *vs; };
struct Bench {
    QsaShapes s = qsa_real_shapes();
    int64_t cap = 0;
    size_t stride = 0;
    float *qf, *kc, *kn, *vc, *gq, *gk, *q, *scratch, *attn, *gated;
    int32_t *step, *pos_q, *pos_k, *ids, *table;
    void* xq;
};
static QsaAttnPools view(const Pools& p, const int32_t* table) {
    QsaAttnPools a;
    a.k_q = p.k; a.v_q = p.v; a.k_scale = p.ks; a.v_scale = p.vs; a.page_table = table;
#if defined(STRATA_KV_FP8)
    a.fp8 = false;
#endif
    return a;
}
static void engine_window(const Bench& b, const Pools& p, float* q, void* xq, int T, cudaStream_t s) {   // as verify.cpp launches it, on one stream
    native_qsa_rms_norm_rope(b.kc, HD, b.gk, b.kn, T * NKV, HD, 64, 1e-6f, rope_scaling(), b.pos_k, s);
    kv_append_q8_steps(p.k, p.v, p.ks, p.vs, b.table, b.step, kStepCount, b.kn, b.vc, NKV * HD, T, b.s, s, nullptr);
    native_qsa_rms_norm_rope(b.qf, 2 * HD, b.gq, q, T * NH, HD, 64, 1e-6f, rope_scaling(), b.pos_q, s);
    qsa_decode_attn_batch(q, view(p, b.table), b.ids, b.step, b.cap, b.s, b.scratch, b.attn, T, s);
    native_qsa_gate_apply(b.attn, b.qf, b.gated, T * NH, HD, s);
    native_quantize_q8_1(b.gated, xq, NH * HD, T, s);
}
static void new_window(const Bench& b, const Pools& p, float* q, void* xq, int T, bool q_apart, cudaStream_t s) {
    QsaHeads h;
    if (q_apart) native_qsa_rms_norm_rope(b.qf, 2 * HD, b.gq, q, T * NH, HD, 64, 1e-6f, rope_scaling(), b.pos_q, s);
    else { h.q_full = b.qf; h.g_q = b.gq; h.q = q; h.pos_q = b.pos_q; }
    h.k = b.kc; h.v = b.vc; h.g_k = b.gk; h.pos_k = b.pos_k; h.step = b.step; h.k_q = p.k; h.v_q = p.v; h.k_scale = p.ks; h.v_scale = p.vs; h.page_table = b.table;
    h.page_size = (int) b.s.page_size; h.T = T; h.eps = 1e-6f;
    qsa_heads(h, rope_scaling(), s);
    qsa_chunks(q, view(p, b.table), b.ids, b.step, b.cap, b.s, b.scratch, T, s);
    qsa_finish(b.scratch, b.step, b.cap, b.s, b.qf, xq, T, s);
}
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

int main(int argc, char** argv) {
    const bool times = !(argc > 1 && std::strcmp(argv[1], "-t") == 0);
#if !defined(_WIN32)
    setenv("STRATA_DF_PDL", "1", 0);
#endif
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Bench b;
    if (b.s.n_head != NH || b.s.n_head_kv != NKV || b.s.head_dim != HD) { std::printf("QSA ATTENTION CHECK: FAILED (built for another model)\n"); return 1; }
    qsa_attn_force(1, 0);
    qsa_attn_prepare(b.s, rope_scaling(), s);   // prints what it found
    OK(cudaDeviceSynchronize());
    constexpr int kMaxCells = 32768;
    b.cap = qsa_selection_width(kMaxCells, b.s);
    b.stride = (size_t) qsa_decode_attn_scratch_floats(b.cap, b.s);
    const int ps = (int) b.s.page_size;
    const size_t rows = (size_t) (kMaxCells + ps) * NKV;
    const int copies = times ? 8 : 1;   // layers with pools of their own: 280 MB
    std::vector<int8_t> hk(rows * HD), hv(rows * HD);
    for (size_t i = 0; i + 4 <= hk.size(); i += 4) { uint32_t r = rng(), q = rng(); std::memcpy(&hk[i], &r, 4); std::memcpy(&hv[i], &q, 4); }
    for (int8_t& c : hk) c = c == -128 ? (int8_t) -127 : c;
    for (int8_t& c : hv) c = c == -128 ? (int8_t) -127 : c;
    std::vector<uint16_t> hks(rows * 4), hvs(rows * 4);
    for (uint16_t& u : hks) u = half_of(0.002f + 0.012f * (float) (rng() % 1000) / 1000.0f);
    for (uint16_t& u : hvs) u = half_of(0.002f + 0.02f * (float) (rng() % 1000) / 1000.0f);
    auto pools = [&] { return Pools{dev<int8_t>(rows * HD), dev<int8_t>(rows * HD), dev<uint16_t>(rows * 4), dev<uint16_t>(rows * 4)}; };
    std::vector<Pools> P;
    for (int i = 0; i < std::max(2, copies); ++i) { P.push_back(pools()); put(P[i].k, hk); put(P[i].v, hv); put(P[i].ks, hks); put(P[i].vs, hvs); }
    b.qf = dev<float>((size_t) MT * NH * 2 * HD); b.kc = dev<float>((size_t) MT * NKV * HD); b.kn = dev<float>((size_t) MT * NKV * HD); b.vc = dev<float>((size_t) MT * NKV * HD);
    b.gq = dev<float>(HD); b.gk = dev<float>(HD); b.scratch = dev<float>(b.stride * MT); b.attn = dev<float>((size_t) MT * NH * HD); b.gated = dev<float>((size_t) MT * NH * HD);
    b.step = dev<int32_t>(MT * kStepCount); b.pos_q = dev<int32_t>(MT * NH); b.pos_k = dev<int32_t>(MT * NKV); b.ids = dev<int32_t>((size_t) MT * b.cap); b.table = dev<int32_t>(kMaxCells / ps + 1);
    float *q0 = dev<float>((size_t) MT * NH * HD), *q1 = dev<float>((size_t) MT * NH * HD);
    const size_t yb = (size_t) NH * HD / 32 * 36;
    uint8_t *y0 = dev<uint8_t>(yb * MT), *y1 = dev<uint8_t>(yb * MT);
    put(b.qf, normals((size_t) MT * NH * 2 * HD, 1.0f)); put(b.kc, normals((size_t) MT * NKV * HD, 1.0f)); put(b.vc, normals((size_t) MT * NKV * HD, 1.0f)); put(b.gq, normals(HD, 1.0f)); put(b.gk, normals(HD, 1.0f));

    // a window of T tokens at the end of a conversation of `cells` cells.  lists: 0 full, 1 of different lengths (down to one cell), 2 full, some pages missing
    auto window = [&](int cells, int T, int lists) {
        cells = std::max(cells, T);
        std::vector<int32_t> step(MT * kStepCount), pq(MT * NH), pk(MT * NKV), ids((size_t) MT * b.cap), table(kMaxCells / ps + 1);
        const int n_pages = (int) table.size();
        for (int i = 0; i < n_pages; ++i) table[i] = (int) (((long long) i * 7919 + 13) % n_pages);   // (n_pages and 7919 share no factor: every page once)
        if (lists == 2) for (int i = 0; i < cells / ps; ++i) if (i % 7 == 3) table[i] = -1;
        for (int t = 0; t < MT; ++t) {
            const int pos = std::min(cells - T + t, kMaxCells - 1), n_kv = pos + 1, full = (int) std::min<int64_t>(b.cap, n_kv);
            const int width = lists == 1 ? std::max(1, t % 4 == 0 ? 1 + t : t % 4 == 1 ? full / 2 : t % 4 == 2 ? std::min(full, 64) : std::min(full, 65)) : full;
            int32_t* st = &step[t * kStepCount];
            st[kStepPos] = pos; st[kStepNKv] = n_kv; st[kStepNBid] = n_kv / (int) b.s.idx_block; st[kStepWidth] = std::min(width, full);
            for (int h = 0; h < NH; ++h) pq[t * NH + h] = pos;
            for (int h = 0; h < NKV; ++h) pk[t * NKV + h] = pos;
            for (int i = 0; i < st[kStepWidth]; ++i) ids[(size_t) t * b.cap + i] = (int32_t) ((long long) (i + 1) * n_kv / st[kStepWidth] - 1);   // ascending, the new cell last
        }
        put(b.step, step); put(b.pos_q, pq); put(b.pos_k, pk); put(b.ids, ids); put(b.table, table);
        OK(cudaDeviceSynchronize());
    };

    if (!qsa_attn_ready(b.s, rope_scaling(), view(P[0], b.table), b.cap, 32)) { ++g_declined; std::printf("  DECLINED: the kernels are off on this card (see the line above)\n"); }
    else for (int cells : {3, 40, 64, 65, 300, 2051, 4100, 32768})
        for (int lists = 0; lists < 3; ++lists) {
            for (int T : kTs) {
                window(cells, T, lists);
                for (int i = 0; i < 2; ++i) { put(P[i].k, hk); put(P[i].v, hv); put(P[i].ks, hks); put(P[i].vs, hvs); }
                OK(cudaDeviceSynchronize());
                // the engine: the window's norms and appends, then every token by itself
                native_qsa_rms_norm_rope(b.kc, HD, b.gk, b.kn, T * NKV, HD, 64, 1e-6f, rope_scaling(), b.pos_k, s);
                kv_append_q8_steps(P[0].k, P[0].v, P[0].ks, P[0].vs, b.table, b.step, kStepCount, b.kn, b.vc, NKV * HD, T, b.s, s, nullptr);
                for (int t = 0; t < T; ++t) {
                    native_qsa_rms_norm_rope(b.qf + (size_t) t * NH * 2 * HD, 2 * HD, b.gq, q0 + (size_t) t * NH * HD, NH, HD, 64, 1e-6f, rope_scaling(), b.pos_q + t * NH, s);
                    qsa_decode_attn_batch(q0 + (size_t) t * NH * HD, view(P[0], b.table), b.ids + (size_t) t * b.cap, b.step + t * kStepCount, b.cap, b.s, b.scratch, b.attn, 1, s);
                    native_qsa_gate_apply(b.attn, b.qf + (size_t) t * NH * 2 * HD, b.gated, NH, HD, s);
                    native_quantize_q8_1(b.gated, y0 + yb * t, NH * HD, 1, s);
                }
                OK(cudaStreamSynchronize(s));
                for (int kind = 0; kind < 3; ++kind) {   // together; the q heads apart; early triggers
                    qsa_attn_force(1, kind == 2 ? 7 : 0);
                    OK(cudaMemsetAsync(q1, 0xff, (size_t) MT * NH * HD * 4, s)); OK(cudaMemsetAsync(y1, 0xff, yb * MT, s)); OK(cudaMemsetAsync(b.scratch, 0xff, b.stride * MT * 4, s));
                    new_window(b, P[1], q1, y1, T, kind == 1, s);
                    OK(cudaStreamSynchronize(s));
                    const std::string name = std::to_string(cells) + " cells, list " + std::to_string(lists) + ", " + std::to_string(T) + " tokens" + (kind == 1 ? ", q apart" : kind == 2 ? ", early" : "");
                    result(name + ": q heads", off(q0, q1, (size_t) T * NH * HD));
                    result(name + ": output's q8_1 input", off(y0, y1, yb * T));
                }
                const std::string name = std::to_string(cells) + " cells, list " + std::to_string(lists) + ", " + std::to_string(T) + " tokens";
                result(name + ": K codes", off(P[0].k, P[1].k, rows * HD)); result(name + ": V codes", off(P[0].v, P[1].v, rows * HD));
                result(name + ": K scales", off(P[0].ks, P[1].ks, rows * 4)); result(name + ": V scales", off(P[0].vs, P[1].vs, rows * 4));
            }
            std::printf("%6d cells, lists %s: compared\n", cells, lists == 0 ? "full" : lists == 1 ? "of different lengths" : "full, pages missing"); std::fflush(stdout);
        }

    if (times && g_declined == 0) {
        std::printf("\nus per layer in a linked graph, %d layers with K/V of their own (norm + rope, append, attention, gate, quantizer; one stream)\n%8s %8s %10s %10s\n", copies, "cells", "tokens", "engine", "new");
        for (int cells : {300, 4100, 32768})
            for (int T : {1, 2, 4, 8, 12, 16, 32}) {
                window(cells, T, 0);
                double us[2];
                for (int k = 0; k < 2; ++k)
                    us[k] = timed(s, copies, [&](int i) { if (k == 0) engine_window(b, P[i], q0, y0, T, s); else new_window(b, P[i], q1, y1, T, false, s); });
                std::printf("%8d %8d %10.1f %10.1f\n", cells, T, us[0], us[1]); std::fflush(stdout);
            }
    }
    const bool ok = g_bad == 0 && g_declined == 0 && g_cases > 0;
    std::printf("\nQSA ATTENTION CHECK: %s (%zu comparisons, %zu differ, %zu declined)\n", ok ? "ALL BYTES THE SAME" : "FAILED", g_cases, g_bad, g_declined);
    return ok ? 0 : 1;
}