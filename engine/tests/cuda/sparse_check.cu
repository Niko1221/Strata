// tests/cuda/sparse_check.cu - the fused router (router_fuse.cu) and the one-pass output matrix (head_wide.cu) against the engine's present kernels,
// byte for byte, and the time of the chains.  Output matrix: mode 1 against what the server runs at that width, mode 2 against the engine's step of ONE token,
// row by row.  Mode 2 is not meant to equal what the server runs at 2 to 32 tokens: how often its picks differ from it is printed, and is no problem.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// usage: sparse_check [all | router | head] [rows of the output matrix, default 248320]
// Must be linked with the engine's kernel library as the engine builds it: the two files need different compiler flags (head_wide.cu fast math, router_fuse.cu
// not), so do not compile them by hand with one set of flags.
// Last line: "VERDICT: SAME ..." with exit code 0, or "VERDICT: DIFFERENT ..." with exit code 1.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/head_wide.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qwen4_sm120_ops.hpp"
#include "strata/kernels/router_fuse.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nVERDICT: DIFFERENT (the check could not run)\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

static const int kWidths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32};
static int g_bad = 0, g_cases = 0;
static void say(const std::string& what, bool same, const std::string& more = "") {
    ++g_cases;
    if (!same) ++g_bad;
    std::printf("%-58s %s %s\n", what.c_str(), same ? "same" : "DIFFERENT", more.c_str());
    std::fflush(stdout);
}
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
template <class T> static bool eq(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0; }

// the median time of `chain` as a captured graph with linked launches, as in a verify window; us per link
static double graph_us(cudaStream_t s, int links, const std::function<void(int)>& chain) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = pdl_supported();
    for (int i = 0; i < links; ++i) chain(i);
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

// ---------------------------------------------------------------- the router
struct Plan {
    int groups = -1, entries = -1;
    std::map<unsigned long long, std::vector<int>> by_expert;   // blob address -> its entries, in order
    std::vector<int> uses;                                      // per group, in plan order
    bool sound = true;
};
static Plan read_plan(const std::vector<int32_t>& pl, long long capx) {
    Plan p;
    const int32_t *start = pl.data() + 4, *dst = start + capx + 1, *tok = dst + capx;
    const long long at = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    p.groups = pl[0]; p.entries = pl[1];
    if (p.groups < 0 || p.groups > capx || p.entries < 0 || p.entries > capx) { p.sound = false; return p; }
    if (p.groups == 0) return p;
    p.sound = start[0] == 0 && start[p.groups] == p.entries && pl[2] == 0 && pl[at + 4 * capx] == p.entries;
    for (int g = 0; g < p.groups && p.sound; ++g) {
        unsigned long long a;
        std::memcpy(&a, pl.data() + at + 2 * g, 8);
        if (start[g + 1] <= start[g] || p.by_expert.count(a)) { p.sound = false; break; }
        std::vector<int>& v = p.by_expert[a];
        for (int i = start[g]; i < start[g + 1]; ++i) { v.push_back(dst[i]); p.sound = p.sound && tok[i] == dst[i] / 8; }
        p.uses.push_back(start[g + 1] - start[g]);
        std::sort(v.begin(), v.end());
    }
    return p;
}

static void check_router(cudaStream_t s) {
    constexpr int N = 2048, NE = 256, K = 8, MT = 128;
    const long long capx = MT * K;
    const size_t plan_n = 4 + (capx + 1) + 2 * capx + 2 + 4 * capx + 64;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hw((size_t) NE * N), ha(N);
    auto bf = [&](float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
    for (auto& v : hw) v = bf(nd(rng) * 0.02f);
    for (auto& v : ha) v = bf(nd(rng) * 0.02f);
    uint16_t *w = dev<uint16_t>(hw.size()), *wa = dev<uint16_t>(ha.size());
    up(w, hw); up(wa, ha);
    float* x = dev<float>((size_t) 32 * N);
    std::vector<int32_t> hres(NE);
    for (int i = 0; i < NE; ++i) hres[i] = (i * 77 + 5) % NE;
    std::vector<unsigned long long> hoff(NE);
    for (int i = 0; i < NE; ++i) hoff[i] = (unsigned long long) i * 1770000ull + (i % 3) * 64;
    int32_t* res = dev<int32_t>(NE);
    unsigned long long* off = dev<unsigned long long>(NE);
    up(off, hoff);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(0x100000000ull);
    struct Out { float *logits, *g, *weights; int32_t *ids, *plan; uint32_t* err; } o[2];
    for (Out& q : o) q = {dev<float>(33 * NE), dev<float>(40), dev<float>(33 * K), dev<int32_t>(33 * K), dev<int32_t>(plan_n), dev<uint32_t>(1)};
    uint32_t* ctr = dev<uint32_t>(16);
    auto present = [&](int T, bool aux, bool offs) {
        const Out& q = o[0];
        bool done = false;
        if (aux) done = bf16_gemv_fp32_mmvf_multi_aux(x, N, w, q.logits, NE, N, NE, T, wa, q.g, 1, s);
        if (aux && !done) { std::printf("the present kernel declined the gate row at %d tokens\n", T); ++g_bad; }
        if (!done) bf16_gemv_fp32_mmvf_multi(x, N, w, q.logits, NE, N, NE, T, s);
        route_and_plan_256x8(q.logits, q.ids, q.weights, T, res, base, offs ? off : nullptr, 1770000, q.plan, capx, s, q.err);
    };
    auto fused = [&](int T, bool aux, bool offs) {
        const Out& q = o[1];
        if (!router_fuse(x, N, w, q.logits, NE, aux ? wa : nullptr, aux ? q.g : nullptr, q.ids, q.weights, T, res, base, offs ? off : nullptr, 1770000, q.plan, capx,
                         q.err, ctr, s)) { std::printf("router_fuse declined %d tokens\n", T); ++g_bad; }
    };
    for (int T : kWidths) {
        bool same = true, plans = true;
        std::string why;
        for (int round = 0; round < 12 && same && plans; ++round) {
            // rows that resemble each other (so experts repeat) in half of the rounds; ties and a missing expert in some
            std::vector<float> hx((size_t) 32 * N);
            for (int t = 0; t < 32; ++t)
                for (int i = 0; i < N; ++i) hx[(size_t) t * N + i] = (round & 1) && t > 0 ? hx[i] + 0.1f * nd(rng) : nd(rng) * (round == 4 ? 30.0f : 1.0f);
            if (round == 6) std::fill(hx.begin(), hx.begin() + N, 0.0f);   // 256 equal logits
            up(x, hx);
            std::vector<int32_t> r = hres;
            if (round == 8) for (int i = 0; i < NE; i += 2) r[i] = -1;     // experts that are not on the card
            up(res, r);
            const bool aux = T <= 8 && round % 3 != 2, offs = (round & 2) != 0;
            for (const Out& q : o) {
                fill(q.logits, 0xab, 33 * NE * 4); fill(q.g, 0xab, 40 * 4); fill(q.weights, 0xab, 33 * K * 4);
                fill(q.ids, 0xab, 33 * K * 4); fill(q.plan, 0, plan_n * 4); fill(q.err, 0, 4);
            }
            present(T, aux, offs);
            for (int again = 0; again < (round == 0 ? 20 : 2); ++again) fused(T, aux, offs);   // the counters must be zero again after every launch
            OK(cudaStreamSynchronize(s));
            if (!eq(host(o[0].logits, 33 * NE), host(o[1].logits, 33 * NE))) { same = false; why += " logits"; }
            if (!eq(host(o[0].g, 40), host(o[1].g, 40))) { same = false; why += " gate"; }
            if (!eq(host(o[0].ids, 33 * K), host(o[1].ids, 33 * K))) { same = false; why += " ids"; }
            if (!eq(host(o[0].weights, 33 * K), host(o[1].weights, 33 * K))) { same = false; why += " weights"; }
            if (!eq(host(o[0].err, 1), host(o[1].err, 1))) { same = false; why += " error-word"; }
            if (!eq(host(ctr, 16), std::vector<uint32_t>(16, 0u))) { same = false; why += " counters-left"; }
            const auto pa = host(o[0].plan, plan_n), pb = host(o[1].plan, plan_n);
            if (T <= 4) plans = eq(pa, pb);   // the present order is fixed: every byte
            else {                            // the present order within an expert (5+) and among equally used experts (9+) is left to chance: the same content
                const Plan a = read_plan(pa, capx), b = read_plan(pb, capx);
                plans = a.sound && b.sound && a.groups == b.groups && a.entries == b.entries && a.by_expert == b.by_expert && a.uses == b.uses;
            }
            if (!plans) why += " plan";
            if (!why.empty()) why += " (round " + std::to_string(round) + ")";
        }
        up(res, hres);
        const double a = graph_us(s, 40, [&](int) { present(T, T <= 8, false); }), b = graph_us(s, 40, [&](int) { fused(T, T <= 8, false); });
        char t[80];
        std::snprintf(t, sizeof t, "%6.2f -> %6.2f us", a, b);
        say("router, " + std::to_string(T) + " tokens", same && plans, t + why);
    }
}

// ---------------------------------------------------------------- the output matrix
static void check_head(cudaStream_t s, int rows) {
    constexpr int N = 2048;
    const size_t bytes = (size_t) rows * 1680;
    std::vector<uint8_t> hw(bytes);
    std::mt19937_64 rng(5);
    for (size_t i = 0; i + 8 <= bytes; i += 8) { const uint64_t r = rng(); std::memcpy(&hw[i], &r, 8); }
    auto scale = [&](size_t row, int sb, uint16_t half) { std::memcpy(&hw[row * 1680 + sb * 210 + 208], &half, 2); };
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < 8; ++b) scale(r, b, (uint16_t) (0x1000 + rng() % 0x0a00));   // halves of about 0.0005 to 0.002
    for (int b = 0; b < 8; ++b) scale(3, b, 0);                                           // a row of zeros
    std::memcpy(&hw[(size_t) (rows - 7) * 1680], &hw[(size_t) 40 * 1680], 1680);          // two equal rows
    uint8_t* w = dev<uint8_t>(bytes);
    up(w, hw);
    float *x = dev<float>((size_t) 32 * N), *ya = dev<float>((size_t) 33 * rows), *yb = dev<float>((size_t) 33 * rows);
    uint8_t *xq = dev<uint8_t>((size_t) 32 * 64 * 36), *xil = dev<uint8_t>(native_q8_1_il_bytes(N, 32) + 4096);
    uint8_t* scratch = dev<uint8_t>(head_wide_scratch_bytes(32));
    float* yr = dev<float>((size_t) 33 * rows);
    int32_t *ta = dev<int32_t>(32), *tb = dev<int32_t>(32), *tr = dev<int32_t>(32);
    uint32_t *fa = dev<uint32_t>(32 * kNonfiniteBlocks), *fb = dev<uint32_t>(32 * kNonfiniteBlocks);
    SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    auto product = [&](int T) {   // as verify.cpp calls it: the interleaved kernel wherever it takes the width (2 to 8 tokens on an RTX 5090)
        if (T <= 8 && native_mmvq_il_supported(14, T, rows)) {
            if (T >= 2) native_q8_1_interleave(xq, xil, N, T, s);
            native_mmvq_il(14, w, xq, xil, ya, N, rows, T, s);
        } else {
            native_mmvq(14, w, xq, ya, N, rows, T, s);
        }
    };
    auto present = [&](int T) {
        product(T);
        sample_tokens(ya, T, rows, nullptr, 0, greedy, ta, s);
        logits_nonfinite_rows(ya, T, rows, fa, s);
    };
    // the reference of mode 2: every token by itself through the engine's one-token kernel (sm120_v3::dense; the counter shows that it really ran)
    auto reference = [&](int T) {
        const uint64_t before = qwen4_sm120_v3_total_hits();
        for (int t = 0; t < T; ++t) native_mmvq(14, w, xq + (size_t) t * 64 * 36, yr + (size_t) t * rows, N, rows, 1, s);
        sample_tokens(yr, T, rows, nullptr, 0, greedy, tr, s);
        return qwen4_sm120_v3_total_hits() - before == (uint64_t) T;
    };
    auto declined = [&](bool done, int T) { if (!done) { std::printf("head_wide declined %d tokens\n", T); ++g_bad; } };
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto inputs = [&](int kind) {
        std::vector<float> hx((size_t) 32 * N);
        for (auto& v : hx) v = nd(rng) * (kind == 1 ? 40.0f : 1.0f);
        if (kind == 2) std::fill(hx.begin(), hx.begin() + N, 0.0f);   // a row of zeros: every logit equal, the pick is row 0
        up(x, hx);
        native_quantize_q8_1(x, xq, N, 32, s);
    };
    std::printf("output matrix: times are product + pick, present -> mode 1 -> mode 2\n");
    inputs(0);
    const bool lab = head_wide_lab(w, xq, 2, rows, yb, nullptr, nullptr, nullptr, 0, s);   // mode 2 is built for cards with many shader units; elsewhere the engine keeps its own kernel
    OK(cudaStreamSynchronize(s));
    if (!lab) std::printf("output matrix: mode 2 is off on this card, as in the engine (fewer than 84 shader units): not compared\n");
    for (int T : kWidths) {
        std::string why1, why2;
        bool ref_ok = true;
        for (int round = 0; round < 3 && why1.empty() && why2.empty(); ++round) {
            inputs(round);
            auto clear = [&] { fill(yb, 0xab, (size_t) 33 * rows * 4); fill(tb, 0xab, 32 * 4); fill(fb, 0xab, 32 * kNonfiniteBlocks * 4); };
            auto differ = [&](const float* p, const float* q) {   // "" or which rows of tokens differ, and in how many logits; what lies behind token T counts too
                const auto a = host(p, (size_t) 33 * rows), b = host(q, (size_t) 33 * rows);
                size_t n = 0;
                int first = -1;
                for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) { if (first < 0) first = (int) (i / rows); ++n; }
                return n == 0 ? std::string() : " logits (" + std::to_string(n) + " of " + std::to_string((size_t) T * rows) + ", first in token " + std::to_string(first) + ")";
            };
            auto false_flag = [&] { const auto nf = host(fb, T * kNonfiniteBlocks); return std::any_of(nf.begin(), nf.end(), [](uint32_t v) { return v != 0; }); };
            fill(ya, 0xab, (size_t) 33 * rows * 4); fill(yr, 0xab, (size_t) 33 * rows * 4); fill(ta, 0xab, 32 * 4); fill(tr, 0xab, 32 * 4);
            present(T);
            ref_ok = reference(T) && ref_ok;
            if (T >= 2) {   // mode 1 has the rounding of 2 to 32 tokens; one token has the other one
                clear();
                declined(head_wide(w, xq, T, rows, yb, nullptr, nullptr, nullptr, 0, s), T);
                declined(head_wide(w, xq, T, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s), T);
                OK(cudaStreamSynchronize(s));
                why1 = differ(ya, yb);
                if (!eq(host(ta, 32), host(tb, 32))) why1 += " picks";
                if (false_flag()) why1 += " false non-finite flag";
                if (!why1.empty()) why1 += " (round " + std::to_string(round) + ")";
            }
            if (!lab) continue;
            clear();
            declined(head_wide_lab(w, xq, T, rows, yb, nullptr, nullptr, nullptr, 0, s), T);
            declined(head_wide_lab(w, xq, T, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s), T);
            OK(cudaStreamSynchronize(s));
            why2 = differ(yr, yb);
            if (!eq(host(tr, 32), host(tb, 32))) why2 += " picks";
            if (false_flag()) why2 += " false non-finite flag";
            if (!why2.empty()) why2 += " (round " + std::to_string(round) + ")";
        }
        if (lab && !ref_ok) why2 += " THE REFERENCE DID NOT RUN on the one-token kernel (sm120_v3)";
        const double a = graph_us(s, 2, [&](int) { present(T); });
        const double b = graph_us(s, 2, [&](int) { (void) head_wide(w, xq, T, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s); });
        const double c = lab ? graph_us(s, 2, [&](int) { (void) head_wide_lab(w, xq, T, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s); }) : 0.0;
        char m[96];
        std::snprintf(m, sizeof m, "%7.1f -> %7.1f -> %7.1f us", a, b, c);
        if (T >= 2) say("output matrix, " + std::to_string(T) + " tokens, mode 1 = server's step", why1.empty(), (lab ? std::string() : std::string(m)) + why1);
        if (lab) say("output matrix, " + std::to_string(T) + " tokens, mode 2 = one-token step", why2.empty() && ref_ok, m + why2);
    }
    // how much the two roundings matter: mode 2 and the present wide kernel on the same input.  Information, not a check.
    if (lab) {
        size_t picks = 0, other = 0, logits = 0, unequal = 0, close = 0;
        double largest = 0.0, gap_min = 1e30;
        for (int round = 0; round < 32; ++round) {
            inputs(0);
            present(32);
            declined(head_wide_lab(w, xq, 32, rows, yb, nullptr, nullptr, nullptr, 0, s), 32);
            declined(head_wide_lab(w, xq, 32, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s), 32);
            OK(cudaStreamSynchronize(s));
            const auto p = host(ta, 32), q = host(tb, 32);
            for (int t = 0; t < 32; ++t) { ++picks; other += p[t] != q[t]; }
            if (round >= 2) continue;   // the logits themselves for 64 tokens
            const auto a = host(ya, (size_t) 32 * rows), b = host(yb, (size_t) 32 * rows);
            for (int t = 0; t < 32; ++t) {
                double worst = 0.0, one = -1e30, two = -1e30;
                for (int r = 0; r < rows; ++r) {
                    const double u = a[(size_t) t * rows + r], v = b[(size_t) t * rows + r];
                    ++logits;
                    unequal += u != v;
                    worst = std::max(worst, std::abs(u - v));
                    if (u > one) { two = one; one = u; } else if (u > two) two = u;
                }
                largest = std::max(largest, worst);
                gap_min = std::min(gap_min, one - two);
                close += one - two <= 2.0 * worst;
            }
        }
        std::printf("rounding, mode 2 against the present wide kernel (random matrix, not the model's): %zu of %zu picks differ; %zu of %zu logits differ, by at most %.3g;\n"
                    "    smallest lead of a best token over the second %.3g, close enough for the rounding to decide in %zu of 64 tokens\n",
                    other, picks, unequal, logits, largest, gap_min, close);
    }
    // an infinite scale in one row: the flags of every token, and the same picks as the sampler
    scale(77, 2, 0x7c00);
    OK(cudaMemcpy(w + (size_t) 77 * 1680, &hw[(size_t) 77 * 1680], 1680, cudaMemcpyHostToDevice));
    OK(cudaDeviceSynchronize());
    for (int mode = 1; mode <= (lab ? 2 : 1); ++mode) {
        fill(fb, 0xab, 32 * kNonfiniteBlocks * 4); fill(tb, 0xab, 32 * 4);
        if (mode == 1) {
            present(32);
            declined(head_wide(w, xq, 32, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s), 32);
        } else {
            (void) reference(32);
            logits_nonfinite_rows(yr, 32, rows, fa, s);
            declined(head_wide_lab(w, xq, 32, rows, nullptr, scratch, tb, fb, kNonfiniteBlocks, s), 32);
        }
        OK(cudaStreamSynchronize(s));
        const auto na = host(fa, 32 * kNonfiniteBlocks), nb = host(fb, 32 * kNonfiniteBlocks);
        bool flags = true;
        for (int t = 0; t < 32; ++t) {
            uint32_t p = 0, q = 0;
            for (int i = 0; i < kNonfiniteBlocks; ++i) { p |= na[t * kNonfiniteBlocks + i]; q |= nb[t * kNonfiniteBlocks + i]; }
            flags = flags && (p != 0) == (q != 0);
        }
        say("output matrix, a non-finite row: flags and picks, mode " + std::to_string(mode), flags && eq(host(mode == 1 ? ta : tr, 32), host(tb, 32)));
    }
}

int main(int argc, char** argv) {
    // as in the server's exact mode on an RTX 50 card; above 8 tokens the present kernels are the exact ones only with this switch
    for (const char* k : {"STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST", "STRATA_NV8211", "STRATA_MMVQ_WIDE_EXACT", "STRATA_DF_PDL"}) setenv(k, "1", 0);
    setenv("STRATA_HEAD_WIDE", "1", 1);   // head_wide is mode 1 here, mode 2 is called by its own name
    const std::string what = argc > 1 ? argv[1] : "all";
    const int rows = (argc > 2 ? std::atoi(argv[2]) : 248320) / 16 * 16;
    cudaStream_t s;
    OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (what == "all" || what == "router") check_router(s);
    if (what == "all" || what == "head") check_head(s, std::max(rows, 1024));
    const bool same = g_bad == 0 && g_cases > 0;
    std::printf("VERDICT: %s (%d cases, %d problems)\n", same ? "SAME" : "DIFFERENT", g_cases, g_bad);
    return same ? 0 : 1;
}
