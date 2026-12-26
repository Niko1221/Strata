// src/kernels/native_grouped_parity.cpp - native_expert_grouped's group stride (grid_groups) and its fused SwiGLU +
// q8_1 pass, against the launches before them (native_grouped_set_v1: a block row per possible group, SwiGLU and the
// q8_1 quantization as two kernels over all cap_entries).  Synthetic blobs, no model.
//
//     build/native_grouped_parity           the checks (a ctest; needs the GPU)
//     build/native_grouped_parity --bench   the checks, then v1/new timings of 48 calls in a graph (a window's layers)
//
// Every gate/up format with every down format; calls of 0..cap groups of 1..T entries each (an empty call is what the
// verify window's PCIe call usually is), entries from 0 and from past 0 (the PCIe call's follow the VRAM call's),
// scattered destinations, stale scratch, grid_groups 0 (= cap), 1, 2, 3, 4 and above cap: the output must be BITWISE
// equal to v1's, the rows the call must not write included (both start from the same NaN pattern).
//
// Random bytes are valid codes for every format here (every grid index is in range); only the fp16 block scales are
// set, small enough that the SwiGLU outputs keep a finite fp16 q8_1 scale.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 6: return "Q5_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 8 || t == 6 || t == 2 || t == 3 ? 32 : t == 42 ? 64 : 256; }   // (6 = Q5_0: 32-value blocks, each needs its own finite scale)

// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of its four scale words (bytes 48..55), the sign and the
            // exponent's top bits in the last: 0x1 / 0x2 there (0x9 / 0xA negative) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else {   // the other formats start their block with the fp16 scale: 2^-13 .. 2^-6
            // (Q4_K / Q5_K: 2^-14 .. 2^-11, their 6-bit sub-scales multiply it by up to 63)
            const int e = (t == 12 || t == 13) ? 1 + ex(rng) % 4 : ex(rng);
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m - the second fp16, as small
                const int em = (t == 7) ? ex(rng) : 1 + ex(rng) % 4;
                const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

// one window's worth of expert calls on one format pair: blobs, T tokens' q8_1 activations, cap = T * K entries
struct Setup {
    k::NativeExpertLayout L;
    int T = 0, K = 0, cap = 0, n_blobs = 0;
    int active_lo = 0, active_hi = 0;
    size_t slot = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    size_t out_floats = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng,
          cudaStream_t s) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens; K = k_per_token; cap = T * K; n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            // gate rows | up rows (format gu, H values each) | down rows (format dt, FF values each)
            auto blob = random_rows(gu, 2 * FF, H, rng);
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // a plan: `groups` groups of 1..T entries from entry `base` on (as many as fit in cap)
    int plan(int groups, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> size(1, T);
        std::vector<int> sizes;
        int used = base;
        for (int g = 0; g < groups; ++g) {
            const int m = std::min(size(rng), cap - used);
            if (m <= 0) break;
            sizes.push_back(m);
            used += m;
        }
        return plan_sizes(sizes, base, rng);
    }
    // groups of these sizes from entry `base` on, each its own blob (as long as there are enough: a window's groups
    // are different experts); scattered destinations, random tokens
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<int> order(n_blobs);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) order[p.size() % order.size()]));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        active_lo = base;
        active_hi = st.back();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);                  // scattered rows of `out`
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice), "tok");
        return ng;
    }
    void call(int64_t grid_groups, cudaStream_t s) {
        k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, grid_groups);
    }
    // `out` after one call from the NaN pattern, the scratch holding `junk` (what earlier calls left there)
    std::vector<uint32_t> result(bool v1, int64_t grid_groups, int junk, cudaStream_t s) {
        ck(cudaMemset(out, 0xFF, out_floats * 4), "memset");
        ck(cudaMemset(scr, junk, scr_bytes), "memset");
        k::native_grouped_set_v1(v1);
        call(grid_groups, s);
        k::native_grouped_set_v1(false);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        // Fused SwiGLU does not write h or inactive Q8 rows. Compare only the
        // active Q8_1 bytes, appended after the full output (including padding).
        const size_t fa = ((size_t) cap * L.n_ff * sizeof(float) + 255) & ~(size_t) 255;
        const size_t qrow = (size_t) (L.n_ff / 32) * 36;
        const size_t qb = (size_t) (active_hi - active_lo) * qrow;
        const size_t old = o.size();
        o.resize(old + qb / sizeof(uint32_t));
        if (qb)
            ck(cudaMemcpy(o.data() + old, scr + 3 * fa + active_lo * qrow, qb, cudaMemcpyDeviceToHost), "active hq");
        return o;
    }
};

// The words that differ between v1 and the new launches: where, their values, and whether it is a NaN / Inf pair or a finite difference.
void diff_list(const std::vector<uint32_t>& v1, const std::vector<uint32_t>& nw, int64_t H, size_t out_floats, const char* what) {
    size_t shown = 0, total = 0, nan_pairs = 0, fin = 0;
    double maxrel = 0;
    for (size_t i = 0; i < v1.size(); ++i) {
        if (v1[i] == nw[i]) continue;
        ++total;
        float a, b;
        std::memcpy(&a, &v1[i], 4);
        std::memcpy(&b, &nw[i], 4);
        const bool fa = std::isfinite(a), fb = std::isfinite(b);
        if (!fa && !fb) ++nan_pairs;
        if (fa && fb && i < out_floats) { ++fin; maxrel = std::max(maxrel, (double) std::fabs(a - b) / (std::fabs(a) + 1e-30)); }
        if (shown++ < 6) {
            if (i < out_floats)
                std::printf("      %s word %zu (row %zu col %lld): v1 %.9g (0x%08x)  new %.9g (0x%08x)\n", what, i, i / (size_t) H,
                            (long long) (i % (size_t) H), a, v1[i], b, nw[i]);
            else
                std::printf("      %s q8 word %zu (past the output): v1 0x%08x  new 0x%08x\n", what, i - out_floats, v1[i], nw[i]);
        }
    }
    std::printf("      %s: %zu words differ: %zu both non-finite, %zu finite output floats (max relative difference %.3e)\n", what, total,
                nan_pairs, fin, maxrel);
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    Setup S(gu, dt, H, FF, 6, 4, 9, rng, s);   // 6 tokens x 4 experts: cap 24 entries
    int calls = 0, bad = 0;
    size_t written = 0;
    for (const int base : {0, 7}) {
        for (const int groups : {0, 1, 2, 3, 5, 8, 24}) {
            const int ng = S.plan(groups, base, rng);
            const auto ref = S.result(true, 0, 0x00, s);
            size_t w = 0;
            for (size_t i = 0; i < S.out_floats; ++i) w += ref[i] != 0xFFFFFFFFu;
            written += w;
            for (const int64_t gy : {(int64_t) 0, (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 4, (int64_t) S.cap + 3}) {
                const auto got = S.result(false, gy, (calls & 1) ? 0x7F : 0x00, s);
                ++calls;
                size_t diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
                if (diff) {
                    std::printf("  %-8s/%-7s base %d, %d groups, grid_groups %lld: %zu of %zu output/Q8 words differ  FAIL\n",
                                name_of(gu), name_of(dt), base, ng, (long long) gy, diff, ref.size());
                    if (!bad) {
                        diff_list(ref, got, H, S.out_floats, "first failure");
                    }
                    ++bad;
                }
            }
        }
    }
    std::printf("%-8s/%-7s %5lld x %4lld  %d calls: %s (%zu output floats written in all)\n", name_of(gu), name_of(dt),
                (long long) H, (long long) FF, calls, bad ? "FAIL" : "bitwise equal to v1", written);
    if (written == 0) { std::printf("  nothing was written: the check checked nothing  FAIL\n"); ++bad; }
    g_fail += bad;
}

// ------------------------------------------------------------------------------------------------ --bench
// A window's 48 calls, one per layer, each with ITS OWN experts as the layers have: copies of the Setup's blobs in one
// arena, so the weights stream from DRAM as in the engine.  (48 calls re-reading the same 28 experts - 73 MB, about an
// Ada L2 - would read part of them from L2; the engine's layers share none.)
struct Layers {
    uint8_t* arena = nullptr;
    std::vector<unsigned long long*> ptr;           // per layer: its groups' blobs (device)
    Layers(Setup& S, int ng) {
        const int per = std::max(ng, 1);
        arena = dalloc<uint8_t>(S.slot * (size_t) (48 * per));
        for (int l = 0; l < 48; ++l) {
            std::vector<unsigned long long> p;
            for (int j = 0; j < per; ++j) {
                uint8_t* d = arena + S.slot * (size_t) (l * per + j);
                ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) ((l * per + j) % S.n_blobs), S.L.bytes,
                              cudaMemcpyDeviceToDevice), "blob copy");
                p.push_back((unsigned long long) d);
            }
            unsigned long long* dp = dalloc<unsigned long long>(p.size());
            ck(cudaMemcpy(dp, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
            ptr.push_back(dp);
        }
    }
    Layers(const Layers&) = delete;
    Layers& operator=(const Layers&) = delete;
    ~Layers() {
        for (auto* p : ptr) cudaFree(p);
        cudaFree(arena);
    }
};

// the 48 calls of one variant captured in one graph
cudaGraphExec_t make_graph(cudaStream_t s, Setup& S, const Layers& Ls, bool v1, int64_t gy) {
    k::native_grouped_set_v1(v1);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < 48; ++l)
        k::native_expert_grouped(S.L, Ls.ptr[l], S.start, S.n, S.dst, S.tok, S.cap, S.cap, S.xq, S.scr, S.out, s, gy);
    ck(cudaStreamEndCapture(s, &g), "capture");
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    ck(cudaGraphDestroy(g), "graph");
    k::native_grouped_set_v1(false);
    return ge;
}

// one launch of the graph: microseconds per call
float launch_us(cudaStream_t s, cudaGraphExec_t ge, cudaEvent_t e0, cudaEvent_t e1) {
    ck(cudaEventRecord(e0, s), "record");
    ck(cudaGraphLaunch(ge, s), "launch");
    ck(cudaEventRecord(e1, s), "record");
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    return 1e3f * ms / 48.0f;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// The two variants' launches ALTERNATE (v1-new, new-v1, ...) after a warm-up, and each reports its median: a card
// under sustained load steps its clock down after a fraction of a second (an RTX 4080 SUPER went from 80 to 89 us
// per gate/up call within one run), and whichever variant ran before the step would look faster.
constexpr int kWarmPairs = 20, kPairs = 40;

void bench(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench: microseconds per call, a window's 48 calls in a graph, each layer with its own experts (the\n"
                "weights stream from DRAM as in the engine); v1 / new (grid_groups): medians of %d launches each,\n"
                "alternating, after %d warm-up pairs - idle GPU assumed\n", kPairs, kWarmPairs);
    // a verify window's shape: 4 tokens x 10 experts, 2560 x 768 IQ3_S / IQ4_XS experts
    Setup S(21, 23, 2560, 768, 4, 10, 32, rng, s);
    std::vector<int> vram(16, 1);
    vram.insert(vram.end(), 12, 2);                                   // 28 groups, 40 entries
    const struct { const char* what; std::vector<int> sizes; int64_t gy; } rows[] = {
        {"no group (the PCIe call at pcie_frac 0)", {}, 4},
        {"1 group of 2 entries (a PCIe call)", {2}, 4},
        {"28 groups, 40 entries (a VRAM call)", vram, 0},
    };
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (const auto& r : rows) {
        const int ng = S.plan_sizes(r.sizes, 0, rng);
        const Layers Ls(S, ng);                                       // 48 x 28 experts: 3.7 GB for the VRAM call
        cudaGraphExec_t ga = make_graph(s, S, Ls, true, 0), gb = make_graph(s, S, Ls, false, r.gy);
        std::vector<float> ta, tb;
        for (int i = 0; i < kWarmPairs + kPairs; ++i) {
            const bool a_first = i % 2 == 0;
            const float x = launch_us(s, a_first ? ga : gb, e0, e1), y = launch_us(s, a_first ? gb : ga, e0, e1);
            if (i < kWarmPairs) continue;
            ta.push_back(a_first ? x : y);
            tb.push_back(a_first ? y : x);
        }
        ck(cudaGraphExecDestroy(ga), "graph");
        ck(cudaGraphExecDestroy(gb), "graph");
        std::printf("  %-42s %8.2f / %8.2f us (grid_groups %lld)\n", r.what, median(ta), median(tb), (long long) r.gy);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}


#if defined(STRATA_Q4_OPT) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
void check_moe_sh9(cudaStream_t s, std::mt19937& rng, bool do_bench) {
    int dev_cc = 0;
    {
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            dev_cc = strata::cc_of(maj, mnr);
            if (dev_cc < 75) {
                std::printf("SKIP moe_sh9: requires sm_75+ (this device: sm_%d)\n", dev_cc);
                return;
            }
        }
    }
    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };
    const char* prev_sh9 = std::getenv("STRATA_MOE_SH9");
    const std::string saved_sh9 = prev_sh9 ? prev_sh9 : "";
    const char* prev_kqp = std::getenv("STRATA_KQP_CUDA");
    const std::string saved_kqp = prev_kqp ? prev_kqp : "";
    const char* prev_nt512 = std::getenv("STRATA_GU_NT512");
    const std::string saved_nt512 = prev_nt512 ? prev_nt512 : "";
    k::native_expert_set_mode(8, 0);
    set_env("STRATA_MOE_SH9", "1");
    set_env("STRATA_KQP_CUDA", "1");
    set_env("STRATA_GU_NT512", "1");

    const std::pair<int, int> pairs[] = {
        {12, 13}, {12, 12},
#ifdef STRATA_Q6K_EXPERTS
        {13, 14}, {12, 14}, {14, 14},
#endif
        {13, 13}, {8, 8},
        // W4 Part 2 / N2: all 18 K-build pairs (Q2_0=42, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, IQ4_XS=23) at T=1,4,8,16
        {42, 42}, {42, 10}, {42, 11}, {42, 12},
        {10, 10}, {10, 11}, {10, 23},
        {11, 42}, {11, 10}, {11, 11}, {11, 12}, {11, 23},
        {12, 23},
        {13, 10},
        {23, 11}, {23, 12}, {23, 23},
    };
    const int n_embd = 2048, n_ff = 512, cap_groups = 128, cap_entries = 128;
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<float> hx((size_t) 16 * n_embd);
    for (float& v : hx) v = u(rng);
    float* d_xf = nullptr;
    void* d_x = nullptr;
    ck(cudaMalloc(&d_xf, hx.size() * 4), "sh9 xf");
    ck(cudaMalloc(&d_x, (size_t) 16 * (n_embd / 32) * 36), "sh9 xq");
    ck(cudaMemcpy(d_xf, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "sh9 xcp");
    k::quantize_q8_1_rows(d_xf, 16, n_embd, d_x, s);
    ck(cudaStreamSynchronize(s), "sh9 qsync");

    const size_t scratch_b = k::native_expert_scratch_bytes(cap_entries, n_ff);
    void *d_scratch = nullptr, *d_sh_hq = nullptr;
    float *d_out0 = nullptr, *d_out1 = nullptr, *d_sh_out0 = nullptr, *d_sh_out1 = nullptr;
    ck(cudaMalloc(&d_scratch, scratch_b), "sh9 scr");
    ck(cudaMalloc(&d_sh_hq, (size_t) 16 * (n_ff / 32) * 36), "sh9 shhq");
    ck(cudaMalloc(&d_out0, (size_t) cap_entries * n_embd * 4), "sh9 o0");
    ck(cudaMalloc(&d_out1, (size_t) cap_entries * n_embd * 4), "sh9 o1");
    ck(cudaMalloc(&d_sh_out0, (size_t) 16 * n_embd * 4), "sh9 so0");
    ck(cudaMalloc(&d_sh_out1, (size_t) 16 * n_embd * 4), "sh9 so1");

    // Realistic signed Q8_0 shared expert blob (positive & negative FP16 scales, full signed int8 quants)
    const k::NativeExpertLayout L8 = k::native_expert_layout(8, 8, n_embd, n_ff);
    uint8_t* d_sh_blob = nullptr;
    float *d_ref_gate = nullptr, *d_ref_up = nullptr;
    void* d_ref_hq = nullptr;
    ck(cudaMalloc(&d_sh_blob, L8.bytes), "sh9 shb");
    ck(cudaMalloc(&d_ref_gate, (size_t) 16 * n_ff * 4), "sh9 rg");
    ck(cudaMalloc(&d_ref_up, (size_t) 16 * n_ff * 4), "sh9 ru");
    ck(cudaMalloc(&d_ref_hq, (size_t) 16 * (n_ff / 32) * 36), "sh9 rhq");
    {
        std::vector<uint8_t> hb(L8.bytes, 0);
        auto fill_q8_0 = [&](size_t off, size_t n_blocks) {
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* p = hb.data() + off + b * 34;
                // Valid finite signed FP16 scales in ~[-0.08, 0.08]
                const uint16_t sign = (uint16_t) ((rng() & 1u) << 15);
                const uint16_t exp = (uint16_t) ((8u + (rng() % 5u)) << 10);
                const uint16_t mant = (uint16_t) (rng() & 0x3ffu);
                const uint16_t h = (uint16_t) (sign | exp | mant);
                p[0] = (uint8_t) (h & 0xffu);
                p[1] = (uint8_t) (h >> 8);
                for (int q = 0; q < 32; ++q) p[2 + q] = (uint8_t) (int8_t) ((int) (rng() % 255u) - 127);
            }
        };
        fill_q8_0(0, (size_t) n_ff * (n_embd / 32));
        fill_q8_0(L8.up_off, (size_t) n_ff * (n_embd / 32));
        fill_q8_0(L8.down_off, (size_t) n_embd * (n_ff / 32));
        ck(cudaMemcpy(d_sh_blob, hb.data(), L8.bytes, cudaMemcpyHostToDevice), "sh9 shbcp");
    }
    const uint8_t* sh_gate = d_sh_blob;
    const uint8_t* sh_up = d_sh_blob + L8.up_off;
    const uint8_t* sh_down = d_sh_blob + L8.down_off;

    unsigned long long *d_ptr = nullptr, *d_sh_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    int32_t *d_sh_start = nullptr, *d_sh_ng = nullptr, *d_sh_dst = nullptr, *d_sh_tok = nullptr;
    ck(cudaMalloc(&d_ptr, (size_t) cap_groups * 8), "sh9 p");
    ck(cudaMalloc(&d_start, (size_t) (cap_groups + 1) * 4), "sh9 s");
    ck(cudaMalloc(&d_ng, 4), "sh9 ng");
    ck(cudaMalloc(&d_dst, (size_t) cap_entries * 4), "sh9 d");
    ck(cudaMalloc(&d_tok, (size_t) cap_entries * 4), "sh9 t");
    ck(cudaMalloc(&d_sh_ptr, 8), "sh9 sp");
    ck(cudaMalloc(&d_sh_start, 8), "sh9 ss");
    ck(cudaMalloc(&d_sh_ng, 4), "sh9 sng");
    ck(cudaMalloc(&d_sh_dst, 64), "sh9 sd");
    ck(cudaMalloc(&d_sh_tok, 64), "sh9 st");

    const int counts_t8[] = {8, 7, 6, 5, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int ng_t8 = (int) (sizeof(counts_t8) / sizeof(counts_t8[0]));

    for (auto [tg, td] : pairs) {
        if (!k::native_expert_sh9_supported(tg, td, n_embd, n_ff)) {
            std::printf("  SKIP moe_sh9 (%d,%d): unsupported on this device/mode\n", tg, td);
            continue;
        }
        k::NativeExpertLayout L = k::native_expert_layout(tg, td, n_embd, n_ff);
        const size_t slot = (L.bytes + 255) & ~(size_t) 255;
        const int n_blobs = 32;
        uint8_t* d_blobs = nullptr;
        ck(cudaMalloc(&d_blobs, (size_t) n_blobs * slot), "sh9 blobs");
        std::vector<uint8_t> hblob(L.bytes);
        for (int b = 0; b < n_blobs; ++b) {
            for (size_t i = 0; i < L.bytes; ++i) hblob[i] = (uint8_t) (rng() & 0x2fu);
            ck(cudaMemcpy(d_blobs + (size_t) b * slot, hblob.data(), L.bytes, cudaMemcpyHostToDevice), "sh9 bcp");
        }
        for (int n_tok : {1, 4, 8, 16}) {
            const int ng = (n_tok == 1) ? 8 : (n_tok == 4 ? 20 : (n_tok == 8 ? ng_t8 : 44));
            std::vector<unsigned long long> hptr(cap_groups, 0);
            std::vector<int32_t> hstart(cap_groups + 1, 0), hdst(cap_entries, 0), htok(cap_entries, 0);
            int cur = 0;
            for (int g = 0; g < ng; ++g) {
                hptr[g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
                hstart[g] = cur;
                int c = (n_tok == 1) ? 1 : (n_tok == 4 ? (g < 12 ? 2 : 1) : (n_tok == 8 ? counts_t8[g] : (g < 12 ? 4 : (g < 32 ? 3 : 1))));
                if (cur + c > cap_entries) c = cap_entries - cur;
                for (int j = 0; j < c; ++j) {
                    hdst[cur] = cur;
                    htok[cur] = (cur + j) % n_tok;
                    ++cur;
                }
            }
            for (int g = ng; g <= cap_groups; ++g) hstart[g] = cur;
            ck(cudaMemcpy(d_ptr, hptr.data(), hptr.size() * 8, cudaMemcpyHostToDevice), "sh9 up");
            ck(cudaMemcpy(d_start, hstart.data(), hstart.size() * 4, cudaMemcpyHostToDevice), "sh9 us");
            ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "sh9 ung");
            ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4, cudaMemcpyHostToDevice), "sh9 ud");
            ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice), "sh9 ut");

            // Shared expert reference via native_expert_grouped(L8, ng=1, n_tok entries)
            const unsigned long long shp = (unsigned long long) d_sh_blob;
            const int32_t shs[2] = {0, n_tok};
            const int32_t shng = 1;
            int32_t shid[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            ck(cudaMemcpy(d_sh_ptr, &shp, 8, cudaMemcpyHostToDevice), "sh9 sp");
            ck(cudaMemcpy(d_sh_start, shs, 8, cudaMemcpyHostToDevice), "sh9 ss");
            ck(cudaMemcpy(d_sh_ng, &shng, 4, cudaMemcpyHostToDevice), "sh9 sng");
            ck(cudaMemcpy(d_sh_dst, shid, 64, cudaMemcpyHostToDevice), "sh9 sd");
            ck(cudaMemcpy(d_sh_tok, shid, 64, cudaMemcpyHostToDevice), "sh9 st");

            ck(cudaMemsetAsync(d_out0, 0x5a, (size_t) cap_entries * n_embd * 4, s), "sh9 z0");
            ck(cudaMemsetAsync(d_out1, 0x5a, (size_t) cap_entries * n_embd * 4, s), "sh9 z1");
            ck(cudaMemsetAsync(d_sh_out0, 0x5a, (size_t) 16 * n_embd * 4, s), "sh9 sz0");
            ck(cudaMemsetAsync(d_sh_out1, 0x5a, (size_t) 16 * n_embd * 4, s), "sh9 sz1");

            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries, d_x, d_scratch, d_out0, s, 0);
            // TRUE shared_expert_multi reference path (native_mmvq Q8_0 + native_swiglu_quantize_q8_1 + native_mmvq Q8_0)!
            if (!(n_tok > 1 && k::native_mmvq_pair(8, sh_gate, sh_up, d_x, d_ref_gate, d_ref_up, n_embd, n_ff, n_tok, s))) {
                k::native_mmvq(8, sh_gate, d_x, d_ref_gate, n_embd, n_ff, n_tok, s);
                k::native_mmvq(8, sh_up, d_x, d_ref_up, n_embd, n_ff, n_tok, s);
            }
            k::native_swiglu_quantize_q8_1(d_ref_gate, d_ref_up, d_ref_hq, n_ff, n_tok, s);
            k::native_mmvq(8, sh_down, d_ref_hq, d_sh_out0, n_ff, n_embd, n_tok, s);

            const bool ok = k::native_expert_grouped_sh9(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries,
                                                         d_x, d_scratch, d_out1, sh_gate, sh_up, sh_down, d_sh_hq, d_sh_out1, n_tok, s);
            ck(cudaStreamSynchronize(s), "sh9 sync");
            if (n_tok > 8 && dev_cc < 120) {
                // T=16 sh9 requires kqp_sh9_active() (sm_120+); verify clean decline on sm_<120.
                if (ok) {
                    std::printf("  FAIL moe_sh9 (%d,%d) T=%d unexpectedly accepted on sm_%d\n", tg, td, n_tok, dev_cc);
                    ++g_fail;
                } else {
                    std::printf("  PASS moe_sh9 (%d,%d) T=%d clean decline on sm_%d (T=16 is sm_120+ only)\n", tg, td, n_tok, dev_cc);
                }
                continue;
            }
            std::vector<float> o0((size_t) cap_entries * n_embd), o1((size_t) cap_entries * n_embd);
            std::vector<float> so0((size_t) 16 * n_embd), so1((size_t) 16 * n_embd);
            ck(cudaMemcpy(o0.data(), d_out0, o0.size() * 4, cudaMemcpyDeviceToHost), "sh9 r0");
            ck(cudaMemcpy(o1.data(), d_out1, o1.size() * 4, cudaMemcpyDeviceToHost), "sh9 r1");
            ck(cudaMemcpy(so0.data(), d_sh_out0, so0.size() * 4, cudaMemcpyDeviceToHost), "sh9 sr0");
            ck(cudaMemcpy(so1.data(), d_sh_out1, so1.size() * 4, cudaMemcpyDeviceToHost), "sh9 sr1");
            const bool ex_r = ok && std::memcmp(o0.data(), o1.data(), o0.size() * 4) == 0;
            const bool ex_s = ok && std::memcmp(so0.data(), so1.data(), so0.size() * 4) == 0;
            if (!ex_r || !ex_s) {
                std::printf("  FAIL moe_sh9 (%d,%d) T=%d ok=%d routed_exact=%d shared_exact=%d\n", tg, td, n_tok, (int) ok, (int) ex_r, (int) ex_s);
                if (ok && !ex_r) {
                    size_t nd = 0; float maxd = 0.0f; size_t fi = 0;
                    for (size_t i = 0; i < o0.size(); ++i) {
                        uint32_t u0, u1; std::memcpy(&u0, &o0[i], 4); std::memcpy(&u1, &o1[i], 4);
                        if (u0 != u1) {
                            if (nd == 0) fi = i;
                            ++nd;
                            maxd = std::max(maxd, std::fabs(o0[i] - o1[i]));
                        }
                    }
                    uint32_t u0 = 0, u1 = 0;
                    std::memcpy(&u0, &o0[fi], 4); std::memcpy(&u1, &o1[fi], 4);
                    std::printf("    routed diff: count=%zu/%zu first=%zu (row=%zu col=%zu) ref=%.9g(0x%08x) sh9=%.9g(0x%08x) maxabs=%.3e\n",
                                nd, o0.size(), fi, fi / (size_t) n_embd, fi % (size_t) n_embd, o0[fi], u0, o1[fi], u1, maxd);
                }
                ++g_fail;
            } else {
                std::printf("  PASS moe_sh9 (%d,%d) T=%d 0-ULP BITWISE EXACT (routed + 9th-route Q8_0 shared)\n", tg, td, n_tok);
            }
            if (do_bench && ((tg == 12 && td == 13) || (tg == 11 && td == 11) || (tg == 10 && td == 10) || (tg == 42 && td == 42)) &&
                (n_tok == 4 || n_tok == 8)) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                auto bench_fn = [&](bool fused) {
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "bcap0");
                    for (int r = 0; r < 16; ++r) {
                        if (fused) {
                            k::native_expert_grouped_sh9(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries,
                                                         d_x, d_scratch, d_out1, sh_gate, sh_up, sh_down, d_sh_hq, d_sh_out1, n_tok, s);
                        } else {
                            if (!(n_tok > 1 && k::native_mmvq_pair(8, sh_gate, sh_up, d_x, d_ref_gate, d_ref_up, n_embd, n_ff, n_tok, s))) {
                                k::native_mmvq(8, sh_gate, d_x, d_ref_gate, n_embd, n_ff, n_tok, s);
                                k::native_mmvq(8, sh_up, d_x, d_ref_up, n_embd, n_ff, n_tok, s);
                            }
                            k::native_swiglu_quantize_q8_1(d_ref_gate, d_ref_up, d_ref_hq, n_ff, n_tok, s);
                            k::native_mmvq(8, sh_down, d_ref_hq, d_sh_out0, n_ff, n_embd, n_tok, s);
                            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries, d_x, d_scratch, d_out0, s, 0);
                        }
                    }
                    ck(cudaStreamEndCapture(s, &gr), "bcap1");
                    ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "binst");
                    ck(cudaGraphDestroy(gr), "bgdes");
                    for (int w = 0; w < 3; ++w) ck(cudaGraphLaunch(ge, s), "bw");
                    ck(cudaStreamSynchronize(s), "bws");
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 10; ++it) ck(cudaGraphLaunch(ge, s), "bi");
                    cudaEventRecord(e1, s);
                    ck(cudaEventSynchronize(e1), "bes");
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    ck(cudaGraphExecDestroy(ge), "bgd");
                    return (double) ms * 1000.0 / 160.0;
                };
                const double us_sep = bench_fn(false);
                const double us_f = bench_fn(true);
                std::printf("  BENCH moe_sh9 (%d,%d) T=%d ng=%d: sep=%.2f us/L  fused_sh9=%.2f us/L  delta=%+.1f%% (40L: %.3f -> %.3f ms)\n",
                            tg, td, n_tok, ng, us_sep, us_f, 100.0 * (us_f - us_sep) / us_sep, us_sep * 0.04, us_f * 0.04);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
        }
        cudaFree(d_blobs);
    }

    k::native_expert_set_mode(-1, 0);
    set_env("STRATA_MOE_SH9", prev_sh9 ? saved_sh9.c_str() : nullptr);
    set_env("STRATA_KQP_CUDA", prev_kqp ? saved_kqp.c_str() : nullptr);
    set_env("STRATA_GU_NT512", prev_nt512 ? saved_nt512.c_str() : nullptr);
    cudaFree(d_xf); cudaFree(d_x); cudaFree(d_scratch); cudaFree(d_sh_hq);
    cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_sh_out0); cudaFree(d_sh_out1);
    cudaFree(d_ref_gate); cudaFree(d_ref_up); cudaFree(d_ref_hq); cudaFree(d_sh_blob); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_sh_ptr); cudaFree(d_sh_start); cudaFree(d_sh_ng); cudaFree(d_sh_dst); cudaFree(d_sh_tok);
}
#endif

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
void check_nvfp4_wide_tc(cudaStream_t s, std::mt19937& rng, bool do_bench) {
    {
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            const int cc = strata::cc_of(maj, mnr);
            if (cc < 80) {
                std::printf("SKIP nvfp4_wide_tc: requires sm_80+ (this device: sm_%d)\n", cc);
                return;
            }
        }
    }
    if (!k::native_expert_supported(40, 40, 2048, 512) || !k::native_expert_supported(40, 40, 2560, 640)) {
        std::printf("SKIP nvfp4_wide_tc: NVFP4 grouped experts not built\n");
        return;
    }

    auto set_env = [](const char* key, const char* val) {
#if defined(_WIN32)
        _putenv_s(key, val ? val : "");
#else
        if (val) setenv(key, val, 1);
        else unsetenv(key);
#endif
    };
    auto save_env = [](const char* key) -> std::pair<bool, std::string> {
        const char* v = std::getenv(key);
        return {v != nullptr, v ? std::string(v) : std::string()};
    };
    const auto prev_wide = save_env("STRATA_NVFP4_DEC_WIDE_TC");
    const auto prev_fast = save_env("STRATA_IQ_NVFP4_FAST_UNPACK");
    const auto prev_gud  = save_env("STRATA_IQ_NVFP4_FUSED_GUD");
    const auto prev_sm   = save_env("STRATA_NVFP4_DEC_SM120");
    auto restore_all = [&] {
        set_env("STRATA_NVFP4_DEC_WIDE_TC",   prev_wide.first ? prev_wide.second.c_str() : nullptr);
        set_env("STRATA_IQ_NVFP4_FAST_UNPACK", prev_fast.first ? prev_fast.second.c_str() : nullptr);
        set_env("STRATA_IQ_NVFP4_FUSED_GUD",   prev_gud.first  ? prev_gud.second.c_str()  : nullptr);
        set_env("STRATA_NVFP4_DEC_SM120",      prev_sm.first   ? prev_sm.second.c_str()   : nullptr);
    };

    // Bounded observable-op parity (rel_err <= 1e-5) vs baseline Split<40> / native_expert_grouped
    // across T = 9, 12, 16, 32, 48, 64 (plus T = 8 fallback), (2048, 512) and (2560, 640), sparse & skewed
    // expert groupings, empty groups, strided grid_groups, and CUDA Graph capture/replay.
    struct Shape {
        int64_t H, FF;
        int K;
    };
    const Shape shapes[] = {{2048, 512, 8}, {2560, 640, 10}};
    constexpr double kRelTol = 1e-5;
    int total_cases = 0, bad_cases = 0;

    for (const Shape& sh : shapes) {
        const k::NativeExpertLayout L = k::native_expert_layout(40, 40, sh.H, sh.FF);
        const size_t slot = (L.bytes + 255u) & ~size_t(255);
        constexpr int kMaxT = 64;
        const int max_cap = kMaxT * sh.K;
        const int n_blobs = 24;

        uint8_t* d_blobs = dalloc<uint8_t>(slot * static_cast<size_t>(n_blobs));
        {
            std::uniform_int_distribution<int> byte_d(0, 255), sc_d(24, 72);
            std::vector<uint8_t> hb(L.bytes);
            for (int b = 0; b < n_blobs; ++b) {
                const size_t nblk = L.tail_off / 36u;
                for (size_t i = 0; i < nblk; ++i) {
                    for (int q = 0; q < 4; ++q) {
                        uint8_t sc = static_cast<uint8_t>(sc_d(rng));
                        if (((i + static_cast<size_t>(q)) & 63u) == 0u) sc = 0x00u;
                        else if (((i + static_cast<size_t>(q)) & 127u) == 1u) sc = 0x7Fu;
                        else if (((i + static_cast<size_t>(q)) & 255u) == 2u) sc = 0xFFu;
                        hb[i * 36u + q] = sc;
                    }
                    for (int q = 4; q < 36; ++q) hb[i * 36u + q] = static_cast<uint8_t>(byte_d(rng));
                }
                const float tail[4] = {
                    (b & 1) ? 0.014f : 0.017f,
                    (b & 2) ? 0.016f : 0.012f,
                    (1 + (b & 3)) * 0.00025f,
                    0.0f
                };
                std::memcpy(hb.data() + L.tail_off, tail, sizeof tail);
                ck(cudaMemcpy(d_blobs + slot * static_cast<size_t>(b), hb.data(), L.bytes, cudaMemcpyHostToDevice), "nvtc blob");
            }
        }

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx(static_cast<size_t>(kMaxT) * static_cast<size_t>(sh.H));
        for (float& v : hx) v = nd(rng);
        float* d_xf = dalloc<float>(hx.size());
        ck(cudaMemcpy(d_xf, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "nvtc x");
        uint8_t* d_xq = dalloc<uint8_t>(static_cast<size_t>(kMaxT) * static_cast<size_t>(sh.H / 32) * 36u);
        k::quantize_q8_1_rows(d_xf, kMaxT, sh.H, d_xq, s);
        ck(cudaStreamSynchronize(s), "nvtc quant");
        cudaFree(d_xf);

        const size_t scr_bytes = k::native_expert_scratch_bytes(max_cap, sh.FF);
        uint8_t* d_scr = dalloc<uint8_t>(scr_bytes);
        const size_t max_out_floats = static_cast<size_t>(max_cap) * static_cast<size_t>(sh.H);
        float* d_out_ref = dalloc<float>(max_out_floats);
        float* d_out_got = dalloc<float>(max_out_floats);
        unsigned long long* d_ptr = dalloc<unsigned long long>(static_cast<size_t>(max_cap));
        int32_t* d_start = dalloc<int32_t>(static_cast<size_t>(max_cap + 1));
        int32_t* d_ng = dalloc<int32_t>(1);
        int32_t* d_dst = dalloc<int32_t>(static_cast<size_t>(max_cap));
        int32_t* d_tok = dalloc<int32_t>(static_cast<size_t>(max_cap));

        auto run_case = [&](int T, const char* tag, const std::vector<int>& sizes, int base,
                            int64_t gy, bool use_graph, bool fast_unpack) {
            const int cap = T * sh.K;
            const int ng = static_cast<int>(sizes.size());
            std::vector<unsigned long long> hp(static_cast<size_t>(std::max(ng, 1)), 0ull);
            std::vector<int32_t> hs(static_cast<size_t>(ng + 1), base);
            for (int g = 0; g < ng; ++g) {
                hp[g] = reinterpret_cast<unsigned long long>(d_blobs + slot * static_cast<size_t>(g % n_blobs));
                hs[g + 1] = hs[g] + sizes[g];
            }
            if (hs.back() > cap) {
                std::fprintf(stderr, "nvfp4_wide_tc internal error: %d > cap %d\n", hs.back(), cap);
                std::exit(2);
            }
            std::vector<int32_t> hdst(static_cast<size_t>(cap)), htok(static_cast<size_t>(cap));
            std::iota(hdst.begin(), hdst.end(), 0);
            std::shuffle(hdst.begin(), hdst.end(), rng);
            std::uniform_int_distribution<int> tk_d(0, T - 1);
            for (int e = 0; e < cap; ++e) htok[e] = tk_d(rng);

            if (ng > 0) ck(cudaMemcpy(d_ptr, hp.data(), static_cast<size_t>(ng) * 8u, cudaMemcpyHostToDevice), "nvtc ptr");
            ck(cudaMemcpy(d_start, hs.data(), static_cast<size_t>(ng + 1) * 4u, cudaMemcpyHostToDevice), "nvtc start");
            ck(cudaMemcpy(d_ng, &ng, 4u, cudaMemcpyHostToDevice), "nvtc ng");
            ck(cudaMemcpy(d_dst, hdst.data(), static_cast<size_t>(cap) * 4u, cudaMemcpyHostToDevice), "nvtc dst");
            ck(cudaMemcpy(d_tok, htok.data(), static_cast<size_t>(cap) * 4u, cudaMemcpyHostToDevice), "nvtc tok");

            const size_t out_n = static_cast<size_t>(cap) * static_cast<size_t>(sh.H);
            const size_t call_scr = k::native_expert_scratch_bytes(cap, sh.FF);

            // Baseline: standard Split<40> / native_expert_grouped (wide TC disabled)
            set_env("STRATA_NVFP4_DEC_WIDE_TC", "0");
            set_env("STRATA_IQ_NVFP4_FAST_UNPACK", "0");
            set_env("STRATA_IQ_NVFP4_FUSED_GUD", "0");
            set_env("STRATA_NVFP4_DEC_SM120", "0");
            ck(cudaMemsetAsync(d_out_ref, 0xFF, out_n * 4u, s), "nvtc zref");
            ck(cudaMemsetAsync(d_scr, 0x00, call_scr, s), "nvtc sref");
            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out_ref, s, gy);
            ck(cudaStreamSynchronize(s), "nvtc ref sync");

            // Candidate: STRATA_NVFP4_DEC_WIDE_TC=1 (optionally composed with FAST_UNPACK=1 and CUDA Graph)
            set_env("STRATA_NVFP4_DEC_WIDE_TC", "1");
            set_env("STRATA_IQ_NVFP4_FAST_UNPACK", fast_unpack ? "1" : "0");
            ck(cudaMemsetAsync(d_out_got, 0xFF, out_n * 4u, s), "nvtc zgot");
            ck(cudaMemsetAsync(d_scr, 0x7F, call_scr, s), "nvtc sgot");
            if (use_graph) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "nvtc cap0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out_got, s, gy);
                ck(cudaStreamEndCapture(s, &gr), "nvtc cap1");
                ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "nvtc inst");
                ck(cudaGraphDestroy(gr), "nvtc gdes");
                ck(cudaGraphLaunch(ge, s), "nvtc gln");
                ck(cudaStreamSynchronize(s), "nvtc gsync");
                ck(cudaGraphExecDestroy(ge), "nvtc gedes");
            } else {
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out_got, s, gy);
                ck(cudaStreamSynchronize(s), "nvtc got sync");
            }

            std::vector<uint32_t> r_bits(out_n), g_bits(out_n);
            ck(cudaMemcpy(r_bits.data(), d_out_ref, out_n * 4u, cudaMemcpyDeviceToHost), "nvtc d2h ref");
            ck(cudaMemcpy(g_bits.data(), d_out_got, out_n * 4u, cudaMemcpyDeviceToHost), "nvtc d2h got");

            size_t written = 0, mask_err = 0, nonfin = 0, bit_diff = 0;
            double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < out_n; ++i) {
                const bool r_unw = (r_bits[i] == 0xFFFFFFFFu);
                const bool g_unw = (g_bits[i] == 0xFFFFFFFFu);
                if (r_unw != g_unw) { ++mask_err; continue; }
                if (r_unw) continue;
                ++written;
                float a = 0.0f, b = 0.0f;
                std::memcpy(&a, &r_bits[i], 4u);
                std::memcpy(&b, &g_bits[i], 4u);
                if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfin; continue; }
                if (r_bits[i] != g_bits[i]) ++bit_diff;
                const double diff = static_cast<double>(b) - static_cast<double>(a);
                sum_sq_err += diff * diff;
                sum_sq_ref += static_cast<double>(a) * static_cast<double>(a);
                max_abs = std::max(max_abs, std::fabs(diff));
            }
            const bool expect_empty = (hs.back() == base);
            const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
            const double rms_ref = (written > 0) ? std::sqrt(sum_sq_ref / static_cast<double>(written)) : 0.0;
            const double max_rel = (rms_ref > 0.0) ? (max_abs / rms_ref) : 0.0;
            const bool ok = (mask_err == 0) && (nonfin == 0) &&
                            (expect_empty ? (written == 0) : (written > 0 && sum_sq_ref > 0.0)) &&
                            std::isfinite(rel_l2) && rel_l2 <= kRelTol && max_rel <= kRelTol;
            ++total_cases;
            if (!ok) {
                ++bad_cases;
                std::printf("  FAIL nvfp4_wide_tc %lldx%lld T=%2d %-12s (ng=%2d ent=%3d gy=%lld graph=%d): "
                            "rel_l2=%.3e max_rel=%.3e mask_err=%zu nonfin=%zu bit_diff=%zu written=%zu\n",
                            (long long) sh.H, (long long) sh.FF, T, tag, ng, hs.back() - base, (long long) gy,
                            (int) use_graph, rel_l2, max_rel, mask_err, nonfin, bit_diff, written);
            } else {
                std::printf("  PASS nvfp4_wide_tc %lldx%lld T=%2d %-12s (ng=%2d ent=%3d gy=%lld graph=%d): "
                            "rel_l2=%.3e max_rel=%.3e bit_diff=%zu\n",
                            (long long) sh.H, (long long) sh.FF, T, tag, ng, hs.back() - base, (long long) gy,
                            (int) use_graph, rel_l2, max_rel, bit_diff);
            }
        };

        // T = 8 fallback check (must fall back cleanly to Split<40>, 0 bit diffs)
        run_case(8, "t8_fallback", {8, 6, 5, 4, 3, 2, 2, 1, 1}, 0, 0, false, true);

        // T = 9, 12, 16, 32, 48, 64: sparse, skewed, empty, mixed-empty, strided, and CUDA Graph capture
        for (int T : {9, 12, 16, 32, 48, 64}) {
            const int cap = T * sh.K;
            // 1. Sparse grouping (many cold cnt=1..3 + medium cnt=4..6 groups)
            {
                std::vector<int> sparse;
                int used = 0;
                int step = 0;
                while (used < cap && static_cast<int>(sparse.size()) < std::min(cap, 64)) {
                    const int c = std::min(cap - used, 1 + (step % 5));
                    sparse.push_back(c);
                    used += c;
                    ++step;
                }
                run_case(T, "sparse", sparse, 0, 0, false, true);
            }
            // 2. Skewed grouping (hot cnt=T, 3T/4, T/2, ..., cold tail, non-zero base offset)
            {
                const int base = 3;
                int rem = cap - base;
                std::vector<int> skewed;
                for (int want : {T, std::max(1, T * 3 / 4), std::max(1, T / 2), 9, 5, 4, 2, 1, 1, 1}) {
                    if (rem <= 0) break;
                    const int c = std::min(want, rem);
                    skewed.push_back(c);
                    rem -= c;
                }
                while (rem > 0 && static_cast<int>(skewed.size()) < 48) {
                    const int c = std::min(rem, 1 + (rem & 1));
                    skewed.push_back(c);
                    rem -= c;
                }
                run_case(T, "skewed", skewed, base, 0, (T == 16 || T == 64), (T != 12));
            }
        }
        // 3. Empty calls (*n_groups == 0), mixed zero-length groups, and strided grid_groups
        run_case(16, "empty_all",   {}, 0, 0, false, true);
        run_case(16, "empty_mixed", {0, 16, 0, 9, 0, 5, 0, 1, 0}, 2, 0, false, true);
        run_case(16, "strided_gy3", {12, 9, 7, 5, 3, 2, 1, 1}, 0, 3, false, true);

        if (do_bench) {
            // 40-layer alternating ABBA CUDA Graph timing on T=16 skewed G=50 workload (distinct blobs -> DRAM streaming)
            const int T = 16;
            const int cap = T * sh.K;
            std::vector<int> b_sizes;
            int used = 0;
            for (int c : {14, 12, 10, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 3}) {
                if (used + c <= cap) { b_sizes.push_back(c); used += c; }
            }
            while (used < cap && static_cast<int>(b_sizes.size()) < 50) {
                const int c = std::min(cap - used, (static_cast<int>(b_sizes.size()) < 30) ? 2 : 1);
                b_sizes.push_back(c);
                used += c;
            }
            const int ng = static_cast<int>(b_sizes.size());
            constexpr int kLayers = 40;
            uint8_t* d_arena = dalloc<uint8_t>(slot * static_cast<size_t>(kLayers * ng));
            std::vector<unsigned long long*> l_ptrs(kLayers, nullptr);
            for (int l = 0; l < kLayers; ++l) {
                std::vector<unsigned long long> hp(static_cast<size_t>(ng));
                for (int g = 0; g < ng; ++g) {
                    uint8_t* dst_b = d_arena + slot * static_cast<size_t>(l * ng + g);
                    ck(cudaMemcpy(dst_b, d_blobs + slot * static_cast<size_t>((l * ng + g) % n_blobs), L.bytes,
                                  cudaMemcpyDeviceToDevice), "nvtc arena");
                    hp[g] = reinterpret_cast<unsigned long long>(dst_b);
                }
                l_ptrs[l] = dalloc<unsigned long long>(static_cast<size_t>(ng));
                ck(cudaMemcpy(l_ptrs[l], hp.data(), static_cast<size_t>(ng) * 8u, cudaMemcpyHostToDevice), "nvtc lp");
            }
            std::vector<int32_t> hs(static_cast<size_t>(ng + 1), 0), hdst(static_cast<size_t>(cap)), htok(static_cast<size_t>(cap));
            for (int g = 0; g < ng; ++g) hs[g + 1] = hs[g] + b_sizes[g];
            std::iota(hdst.begin(), hdst.end(), 0);
            for (int e = 0; e < cap; ++e) htok[e] = e % T;
            ck(cudaMemcpy(d_start, hs.data(), hs.size() * 4u, cudaMemcpyHostToDevice), "nvtc bs");
            ck(cudaMemcpy(d_ng, &ng, 4u, cudaMemcpyHostToDevice), "nvtc bng");
            ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4u, cudaMemcpyHostToDevice), "nvtc bd");
            ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4u, cudaMemcpyHostToDevice), "nvtc bt");

            auto build_graph = [&](bool wide_on) -> cudaGraphExec_t {
                set_env("STRATA_NVFP4_DEC_WIDE_TC", wide_on ? "1" : "0");
                set_env("STRATA_IQ_NVFP4_FAST_UNPACK", "1");
                set_env("STRATA_IQ_NVFP4_FUSED_GUD", "0");
                set_env("STRATA_NVFP4_DEC_SM120", "0");
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "nvtc bcap0");
                for (int l = 0; l < kLayers; ++l) {
                    k::native_expert_grouped(L, l_ptrs[l], d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out_got, s, 0);
                }
                ck(cudaStreamEndCapture(s, &gr), "nvtc bcap1");
                ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "nvtc binst");
                ck(cudaGraphDestroy(gr), "nvtc bgd");
                return ge;
            };
            cudaGraphExec_t ga = build_graph(false);
            cudaGraphExec_t gb = build_graph(true);
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev0");
            ck(cudaEventCreate(&e1), "ev1");
            auto time_ms = [&](cudaGraphExec_t ge) -> float {
                ck(cudaEventRecord(e0, s), "er0");
                ck(cudaGraphLaunch(ge, s), "egl");
                ck(cudaEventRecord(e1, s), "er1");
                ck(cudaEventSynchronize(e1), "es");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "ee");
                return ms;
            };
            std::vector<float> ta, tb;
            for (int it = 0; it < 20; ++it) {
                const bool a_first = (it & 1) == 0;
                const float x0 = time_ms(a_first ? ga : gb);
                const float x1 = time_ms(a_first ? gb : ga);
                if (it < 6) continue;
                ta.push_back(a_first ? x0 : x1);
                tb.push_back(a_first ? x1 : x0);
            }
            const float ma = median(ta), mb = median(tb);
            std::printf("  BENCH nvfp4_wide_tc %lldx%lld T=%d ng=%d ent=%d (40L DRAM): base=%.3f ms/w  wide_tc=%.3f ms/w  delta=%+.1f%% (%.2fx)\n",
                        (long long) sh.H, (long long) sh.FF, T, ng, used, ma, mb, 100.0f * (mb - ma) / ma, ma / mb);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            ck(cudaGraphExecDestroy(ga), "ga");
            ck(cudaGraphExecDestroy(gb), "gb");
            for (auto* p : l_ptrs) cudaFree(p);
            cudaFree(d_arena);
        }

        cudaFree(d_blobs); cudaFree(d_xq); cudaFree(d_scr);
        cudaFree(d_out_ref); cudaFree(d_out_got);
        cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }

    restore_all();
    std::printf("nvfp4_wide_tc: %d/%d cases passed (observable-op parity rel_err <= %.1e)\n",
                total_cases - bad_cases, total_cases, kRelTol);
    g_fail += bad_cases;
}
#endif

#if defined(STRATA_Q4_OPT) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
void check_nvfp4_sh9(cudaStream_t s, std::mt19937& rng, bool do_bench) {
    {
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            const int cc = strata::cc_of(maj, mnr);
            if (cc < 75) {
                std::printf("SKIP nvfp4_sh9: requires sm_75+ (this device: sm_%d)\n", cc);
                return;
            }
        }
    }
    if (!k::native_expert_supported(40, 40, 2048, 512)) {
        std::printf("SKIP nvfp4_sh9: NVFP4 grouped experts not built\n");
        return;
    }

    auto set_env = [](const char* key, const char* val) {
#if defined(_WIN32)
        _putenv_s(key, val ? val : "");
#else
        if (val) setenv(key, val, 1);
        else unsetenv(key);
#endif
    };
    auto save_env = [](const char* key) -> std::pair<bool, std::string> {
        const char* v = std::getenv(key);
        return {v != nullptr, v ? std::string(v) : std::string()};
    };
    const auto prev_nvfp4_sh9 = save_env("STRATA_NVFP4_SH9");
    const auto prev_moe_sh9   = save_env("STRATA_MOE_SH9");
    const auto prev_fast      = save_env("STRATA_IQ_NVFP4_FAST_UNPACK");
    const auto prev_gud       = save_env("STRATA_IQ_NVFP4_FUSED_GUD");
    const auto prev_wide      = save_env("STRATA_NVFP4_DEC_WIDE_TC");
    const auto prev_sm120     = save_env("STRATA_NVFP4_DEC_SM120");
    auto restore_all = [&] {
        k::native_expert_set_mode(-1, 0);
        set_env("STRATA_NVFP4_SH9",            prev_nvfp4_sh9.first ? prev_nvfp4_sh9.second.c_str() : nullptr);
        set_env("STRATA_MOE_SH9",              prev_moe_sh9.first   ? prev_moe_sh9.second.c_str()   : nullptr);
        set_env("STRATA_IQ_NVFP4_FAST_UNPACK", prev_fast.first      ? prev_fast.second.c_str()      : nullptr);
        set_env("STRATA_IQ_NVFP4_FUSED_GUD",   prev_gud.first       ? prev_gud.second.c_str()       : nullptr);
        set_env("STRATA_NVFP4_DEC_WIDE_TC",    prev_wide.first      ? prev_wide.second.c_str()      : nullptr);
        set_env("STRATA_NVFP4_DEC_SM120",      prev_sm120.first     ? prev_sm120.second.c_str()     : nullptr);
    };

    k::native_expert_set_mode(8, 0);
    set_env("STRATA_IQ_NVFP4_FUSED_GUD", "0");
    set_env("STRATA_NVFP4_DEC_WIDE_TC", "0");
    set_env("STRATA_NVFP4_DEC_SM120", "0");

    constexpr int n_embd = 2048;
    constexpr int n_ff   = 512;
    constexpr int kMaxT  = 16;
    constexpr int kTopK  = 8;
    constexpr int kMaxCap = kMaxT * kTopK;   // 128

    // 1. Gating contract: default OFF, opt-in via STRATA_NVFP4_SH9=1 alone, respects STRATA_MOE_SH9=0 override
    int gate_bad = 0;
    set_env("STRATA_NVFP4_SH9", "0");
    set_env("STRATA_MOE_SH9", nullptr);
    if (k::native_expert_sh9_supported(40, 40, n_embd, n_ff)) {
        std::printf("  FAIL nvfp4_sh9 gate: supported=true when STRATA_NVFP4_SH9=0\n");
        ++gate_bad;
    }
    set_env("STRATA_MOE_SH9", "1");
    if (k::native_expert_sh9_supported(40, 40, n_embd, n_ff)) {
        std::printf("  FAIL nvfp4_sh9 gate: supported=true when STRATA_MOE_SH9=1 but STRATA_NVFP4_SH9=0\n");
        ++gate_bad;
    }
    set_env("STRATA_NVFP4_SH9", "1");
    set_env("STRATA_MOE_SH9", "0");
    if (k::native_expert_sh9_enabled()) {
        std::printf("  FAIL nvfp4_sh9 gate: enabled=true when STRATA_MOE_SH9=0\n");
        ++gate_bad;
    }
    set_env("STRATA_MOE_SH9", nullptr);
    if (!k::native_expert_sh9_enabled() || !k::native_expert_sh9_supported(40, 40, n_embd, n_ff)) {
        std::printf("  FAIL nvfp4_sh9 gate: enabled=%d supported=%d when STRATA_NVFP4_SH9=1\n",
                    (int) k::native_expert_sh9_enabled(), (int) k::native_expert_sh9_supported(40, 40, n_embd, n_ff));
        ++gate_bad;
    }
    if (k::native_expert_sh9_supported(40, 40, 2560, 640) || k::native_expert_sh9_supported(40, 12, n_embd, n_ff)) {
        std::printf("  FAIL nvfp4_sh9 gate: accepted unsupported shape or mixed type\n");
        ++gate_bad;
    }
    if (gate_bad) {
        g_fail += gate_bad;
        restore_all();
        return;
    }

    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, n_embd, n_ff);
    if (L.tail_off == 0) {
        std::printf("  FAIL nvfp4_sh9: expected nonzero L.tail_off for NVFP4 layout\n");
        ++g_fail;
        restore_all();
        return;
    }
    const size_t slot = (L.bytes + 255u) & ~size_t(255);
    const int n_blobs = 32;

    // NVFP4 blobs with nonzero L.tail_off, edge UE4M3 scales (0x00/0x7F/0x80/0xFF), and distinct s_gate/s_up/s_down
    uint8_t* d_blobs = dalloc<uint8_t>(slot * static_cast<size_t>(n_blobs));
    {
        std::uniform_int_distribution<int> byte_d(0, 255), sc_d(24, 72);
        std::vector<uint8_t> hb(L.bytes, 0);
        const size_t nblk = L.tail_off / 36u;
        for (int b = 0; b < n_blobs; ++b) {
            for (size_t i = 0; i < nblk; ++i) {
                for (int q = 0; q < 4; ++q) {
                    uint8_t sc = static_cast<uint8_t>(sc_d(rng));
                    const size_t idx = i + static_cast<size_t>(q);
                    if ((idx & 63u) == 0u) sc = 0x00u;
                    else if ((idx & 127u) == 1u) sc = 0x7Fu;
                    else if ((idx & 255u) == 2u) sc = 0x80u;
                    else if ((idx & 255u) == 3u) sc = 0xFFu;
                    hb[i * 36u + q] = sc;
                }
                for (int q = 4; q < 36; ++q) hb[i * 36u + q] = static_cast<uint8_t>(byte_d(rng));
            }
            // Strictly distinct per-projection FP32 scales per blob so swapping/dropping any scale fails immediately
            const float s_gate = 0.0117f + 0.0023f * static_cast<float>(b % 5);
            const float s_up   = 0.0293f + 0.0031f * static_cast<float>((b + 2) % 7);
            const float s_down = 0.00027f * static_cast<float>(1 + (b % 6));
            const float tail[4] = {s_gate, s_up, s_down, 0.0f};
            std::memcpy(hb.data() + L.tail_off, tail, sizeof tail);
            ck(cudaMemcpy(d_blobs + slot * static_cast<size_t>(b), hb.data(), L.bytes, cudaMemcpyHostToDevice), "nvsh9 blob");
        }
    }

    // Realistic signed Q8_0 shared expert blob (2048 -> 512 -> 2048)
    const k::NativeExpertLayout L8 = k::native_expert_layout(8, 8, n_embd, n_ff);
    uint8_t* d_sh_blob = dalloc<uint8_t>(L8.bytes);
    {
        std::vector<uint8_t> hb(L8.bytes, 0);
        auto fill_q8_0 = [&](size_t off, size_t n_blocks) {
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* p = hb.data() + off + b * 34u;
                const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
                const uint16_t exp  = static_cast<uint16_t>((8u + (rng() % 5u)) << 10);
                const uint16_t mant = static_cast<uint16_t>(rng() & 0x3ffu);
                const uint16_t h    = static_cast<uint16_t>(sign | exp | mant);
                p[0] = static_cast<uint8_t>(h & 0xffu);
                p[1] = static_cast<uint8_t>(h >> 8);
                for (int q = 0; q < 32; ++q) p[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127));
            }
        };
        fill_q8_0(0, static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 32));
        fill_q8_0(L8.up_off, static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 32));
        fill_q8_0(L8.down_off, static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 32));
        ck(cudaMemcpy(d_sh_blob, hb.data(), L8.bytes, cudaMemcpyHostToDevice), "nvsh9 shb");
    }
    const uint8_t* sh_gate = d_sh_blob;
    const uint8_t* sh_up   = d_sh_blob + L8.up_off;
    const uint8_t* sh_down = d_sh_blob + L8.down_off;

    // Input Q8_1 activations for up to kMaxT=16 tokens
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<float> hx(static_cast<size_t>(kMaxT) * static_cast<size_t>(n_embd));
    for (float& v : hx) v = u(rng);
    float* d_xf = dalloc<float>(hx.size());
    ck(cudaMemcpy(d_xf, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "nvsh9 x");
    uint8_t* d_xq = dalloc<uint8_t>(static_cast<size_t>(kMaxT) * static_cast<size_t>(n_embd / 32) * 36u);
    k::quantize_q8_1_rows(d_xf, kMaxT, n_embd, d_xq, s);
    ck(cudaStreamSynchronize(s), "nvsh9 qsync");
    cudaFree(d_xf);

    const size_t scr_bytes    = k::native_expert_scratch_bytes(kMaxCap, n_ff);
    const size_t sh_hq_bytes  = static_cast<size_t>(kMaxT) * static_cast<size_t>(n_ff / 32) * 36u;
    const size_t sh_out_words = static_cast<size_t>(kMaxT) * static_cast<size_t>(n_embd);
    const size_t max_out_words = static_cast<size_t>(kMaxCap) * static_cast<size_t>(n_embd);
    uint8_t* d_scr0    = dalloc<uint8_t>(scr_bytes);
    uint8_t* d_scr1    = dalloc<uint8_t>(scr_bytes);
    float* d_out0      = dalloc<float>(max_out_words);
    float* d_out1      = dalloc<float>(max_out_words);
    float* d_ref_gate  = dalloc<float>(static_cast<size_t>(kMaxT) * static_cast<size_t>(n_ff));
    float* d_ref_up    = dalloc<float>(static_cast<size_t>(kMaxT) * static_cast<size_t>(n_ff));
    uint8_t* d_ref_hq  = dalloc<uint8_t>(sh_hq_bytes);
    uint8_t* d_sh_hq   = dalloc<uint8_t>(sh_hq_bytes);
    float* d_sh_out0   = dalloc<float>(sh_out_words);
    float* d_sh_out1   = dalloc<float>(sh_out_words);
    unsigned long long* d_ptr = dalloc<unsigned long long>(static_cast<size_t>(kMaxCap));
    int32_t* d_start = dalloc<int32_t>(static_cast<size_t>(kMaxCap + 1));
    int32_t* d_ng    = dalloc<int32_t>(1);
    int32_t* d_dst   = dalloc<int32_t>(static_cast<size_t>(kMaxCap));
    int32_t* d_tok   = dalloc<int32_t>(static_cast<size_t>(kMaxCap));

    int total_cases = 0, bad_cases = 0;

    auto run_case = [&](int T, const char* tag, const std::vector<int>& sizes, int base, bool use_graph, int fast_unpack) {
        const int cap = T * kTopK;
        const int ng = static_cast<int>(sizes.size());
        std::vector<unsigned long long> hp(static_cast<size_t>(cap), 0ull);
        std::vector<int32_t> hs(static_cast<size_t>(cap + 1), base);
        for (int g = 0; g < ng; ++g) {
            hp[g] = reinterpret_cast<unsigned long long>(d_blobs + slot * static_cast<size_t>(g % n_blobs));
            hs[g + 1] = hs[g] + sizes[g];
        }
        const int active_end = hs[ng];
        for (int g = ng + 1; g <= cap; ++g) hs[g] = active_end;
        if (active_end > cap) {
            std::fprintf(stderr, "nvfp4_sh9 internal error: %d > cap %d\n", active_end, cap);
            std::exit(2);
        }
        std::vector<int32_t> hdst(static_cast<size_t>(cap)), htok(static_cast<size_t>(cap));
        std::iota(hdst.begin(), hdst.end(), 0);
        std::shuffle(hdst.begin(), hdst.end(), rng);
        std::uniform_int_distribution<int> tk_d(0, T - 1);
        for (int e = 0; e < cap; ++e) htok[e] = tk_d(rng);

        ck(cudaMemcpy(d_ptr, hp.data(), static_cast<size_t>(cap) * 8u, cudaMemcpyHostToDevice), "nvsh9 ptr");
        ck(cudaMemcpy(d_start, hs.data(), static_cast<size_t>(cap + 1) * 4u, cudaMemcpyHostToDevice), "nvsh9 st");
        ck(cudaMemcpy(d_ng, &ng, 4u, cudaMemcpyHostToDevice), "nvsh9 ng");
        ck(cudaMemcpy(d_dst, hdst.data(), static_cast<size_t>(cap) * 4u, cudaMemcpyHostToDevice), "nvsh9 dst");
        ck(cudaMemcpy(d_tok, htok.data(), static_cast<size_t>(cap) * 4u, cudaMemcpyHostToDevice), "nvsh9 tok");

        const size_t out_n = static_cast<size_t>(cap) * static_cast<size_t>(n_embd);
        const size_t call_scr = k::native_expert_scratch_bytes(cap, n_ff);
        const size_t fa = (static_cast<size_t>(cap) * static_cast<size_t>(n_ff) * sizeof(float) + 255u) & ~size_t(255);
        const size_t hq_bytes = static_cast<size_t>(cap) * static_cast<size_t>(n_ff / 32) * 36u;

        set_env("STRATA_IQ_NVFP4_FAST_UNPACK", fast_unpack ? "1" : "0");
        ck(cudaMemsetAsync(d_scr0,    0x5a, call_scr, s), "nvsh9 s0");
        ck(cudaMemsetAsync(d_scr1,    0x5a, call_scr, s), "nvsh9 s1");
        ck(cudaMemsetAsync(d_out0,    0x5a, out_n * 4u, s), "nvsh9 o0");
        ck(cudaMemsetAsync(d_out1,    0x5a, out_n * 4u, s), "nvsh9 o1");
        ck(cudaMemsetAsync(d_ref_hq,  0x5a, sh_hq_bytes, s), "nvsh9 rhq");
        ck(cudaMemsetAsync(d_sh_hq,   0x5a, sh_hq_bytes, s), "nvsh9 shhq");
        ck(cudaMemsetAsync(d_sh_out0, 0x5a, sh_out_words * 4u, s), "nvsh9 so0");
        ck(cudaMemsetAsync(d_sh_out1, 0x5a, sh_out_words * 4u, s), "nvsh9 so1");

        // Reference: unfused Split<40> routed experts + unfused shared_expert_multi (native_mmvq + swiglu_q8_1 + native_mmvq)
        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr0, d_out0, s, 0);
        if (!(T > 1 && k::native_mmvq_pair(8, sh_gate, sh_up, d_xq, d_ref_gate, d_ref_up, n_embd, n_ff, T, s))) {
            k::native_mmvq(8, sh_gate, d_xq, d_ref_gate, n_embd, n_ff, T, s);
            k::native_mmvq(8, sh_up, d_xq, d_ref_up, n_embd, n_ff, T, s);
        }
        k::native_swiglu_quantize_q8_1(d_ref_gate, d_ref_up, d_ref_hq, n_ff, T, s);
        k::native_mmvq(8, sh_down, d_ref_hq, d_sh_out0, n_ff, n_embd, T, s);

        // Candidate: fused 9th-route NVFP4 + Q8_0 shared expert (direct or CUDA Graph capture/replay)
        bool ok = false;
        if (use_graph) {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "nvsh9 cap0");
            ok = k::native_expert_grouped_sh9(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap,
                                              d_xq, d_scr1, d_out1, sh_gate, sh_up, sh_down, d_sh_hq, d_sh_out1, T, s);
            ck(cudaStreamEndCapture(s, &gr), "nvsh9 cap1");
            ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "nvsh9 inst");
            ck(cudaGraphDestroy(gr), "nvsh9 gdes");
            if (ok) ck(cudaGraphLaunch(ge, s), "nvsh9 gln");
            ck(cudaStreamSynchronize(s), "nvsh9 gsync");
            ck(cudaGraphExecDestroy(ge), "nvsh9 gedes");
        } else {
            ok = k::native_expert_grouped_sh9(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap,
                                              d_xq, d_scr1, d_out1, sh_gate, sh_up, sh_down, d_sh_hq, d_sh_out1, T, s);
            ck(cudaStreamSynchronize(s), "nvsh9 sync");
        }

        // For T > 8 without KQP (max_sh_ntok == 8), native_expert_grouped_sh9 must decline cleanly without writing outputs
        if (!ok && T > 8) {
            std::vector<uint32_t> o1(out_n), so1(sh_out_words);
            ck(cudaMemcpy(o1.data(), d_out1, out_n * 4u, cudaMemcpyDeviceToHost), "nvsh9 decl o1");
            ck(cudaMemcpy(so1.data(), d_sh_out1, sh_out_words * 4u, cudaMemcpyDeviceToHost), "nvsh9 decl so1");
            size_t dirty = 0;
            for (uint32_t w : o1) dirty += (w != 0x5a5a5a5au);
            for (uint32_t w : so1) dirty += (w != 0x5a5a5a5au);
            ++total_cases;
            if (dirty != 0) {
                ++bad_cases;
                std::printf("  FAIL nvfp4_sh9 fast=%d T=%2d %-11s: declined but modified %zu sentinel words\n",
                            fast_unpack, T, tag, dirty);
            } else {
                std::printf("  PASS nvfp4_sh9 fast=%d T=%2d %-11s: declined cleanly (max_sh_ntok=8, 0 bytes touched)\n",
                            fast_unpack, T, tag);
            }
            return;
        }

        std::vector<uint32_t> o0(out_n), o1(out_n), so0(sh_out_words), so1(sh_out_words);
        std::vector<uint8_t> hq0(hq_bytes), hq1(hq_bytes), sh_hq0(sh_hq_bytes), sh_hq1(sh_hq_bytes);
        ck(cudaMemcpy(o0.data(), d_out0, out_n * 4u, cudaMemcpyDeviceToHost), "nvsh9 ro0");
        ck(cudaMemcpy(o1.data(), d_out1, out_n * 4u, cudaMemcpyDeviceToHost), "nvsh9 ro1");
        ck(cudaMemcpy(hq0.data(), d_scr0 + 3 * fa, hq_bytes, cudaMemcpyDeviceToHost), "nvsh9 rhq0");
        ck(cudaMemcpy(hq1.data(), d_scr1 + 3 * fa, hq_bytes, cudaMemcpyDeviceToHost), "nvsh9 rhq1");
        ck(cudaMemcpy(sh_hq0.data(), d_ref_hq, sh_hq_bytes, cudaMemcpyDeviceToHost), "nvsh9 rshq0");
        ck(cudaMemcpy(sh_hq1.data(), d_sh_hq, sh_hq_bytes, cudaMemcpyDeviceToHost), "nvsh9 rshq1");
        ck(cudaMemcpy(so0.data(), d_sh_out0, sh_out_words * 4u, cudaMemcpyDeviceToHost), "nvsh9 rso0");
        ck(cudaMemcpy(so1.data(), d_sh_out1, sh_out_words * 4u, cudaMemcpyDeviceToHost), "nvsh9 rso1");

        size_t diff_out = 0, diff_hq = 0, diff_sh_hq = 0, diff_sh_out = 0, written_r = 0, written_s = 0;
        for (size_t i = 0; i < out_n; ++i) {
            diff_out += (o0[i] != o1[i]);
            written_r += (o0[i] != 0x5a5a5a5au);
        }
        for (size_t i = 0; i < hq_bytes; ++i) diff_hq += (hq0[i] != hq1[i]);
        for (size_t i = 0; i < sh_hq_bytes; ++i) diff_sh_hq += (sh_hq0[i] != sh_hq1[i]);
        for (size_t i = 0; i < sh_out_words; ++i) {
            diff_sh_out += (so0[i] != so1[i]);
            written_s += (so0[i] != 0x5a5a5a5au);
        }
        const bool expect_routed = (active_end > base);
        const bool pass = ok && diff_out == 0 && diff_hq == 0 && diff_sh_hq == 0 && diff_sh_out == 0 &&
                          written_s > 0 && (expect_routed ? (written_r > 0) : (written_r == 0));
        ++total_cases;
        if (!pass) {
            ++bad_cases;
            std::printf("  FAIL nvfp4_sh9 fast=%d T=%2d %-11s (ng=%2d ent=%3d graph=%d): ok=%d "
                        "bit_diff[out=%zu hq=%zu sh_hq=%zu sh_out=%zu] written[r=%zu s=%zu]\n",
                        fast_unpack, T, tag, ng, active_end - base, (int) use_graph, (int) ok,
                        diff_out, diff_hq, diff_sh_hq, diff_sh_out, written_r, written_s);
        } else {
            std::printf("  PASS nvfp4_sh9 fast=%d T=%2d %-11s (ng=%2d ent=%3d graph=%d): 0-ULP bit-exact "
                        "(out/hq/sh_hq/sh_out bit_diff=0)\n",
                        fast_unpack, T, tag, ng, active_end - base, (int) use_graph);
        }
    };

    for (int fast_unpack : {0, 1}) {
        // T = 1..8: cover every cn=1..4 chunk remainder, single & multi-chunk, skewed groups, and CUDA Graph capture
        for (int T = 1; T <= 8; ++T) {
            const int cap = T * kTopK;
            std::vector<int> sizes;
            int rem = cap;
            for (int want : {T, std::max(1, T - 1), std::max(1, T / 2), 3, 2, 2, 1, 1}) {
                if (rem <= 0) break;
                const int c = std::min(want, rem);
                sizes.push_back(c);
                rem -= c;
            }
            while (rem > 0) {
                const int c = std::min(rem, 1 + (static_cast<int>(sizes.size()) & 1));
                sizes.push_back(c);
                rem -= c;
            }
            run_case(T, "skewed", sizes, 0, (T == 4 || T == 8), fast_unpack);
        }
        // Edge cases: empty routed call (ng=0, live shared expert), mixed zero-length groups + nonzero base
        run_case(4, "empty_ng0",   {}, 0, false, fast_unpack);
        run_case(6, "zero_mixed",  {0, 6, 0, 4, 0, 2, 1, 0}, 3, false, fast_unpack);
        // Extended T = 9..16 (active when kqp_sh9_active(), else verifies clean decline)
        for (int T : {9, 12, 16}) {
            const int cap = T * kTopK;
            std::vector<int> sizes;
            int rem = cap;
            for (int want : {T, T / 2, 7, 5, 4, 3, 2, 2, 1}) {
                if (rem <= 0) break;
                const int c = std::min(want, rem);
                sizes.push_back(c);
                rem -= c;
            }
            while (rem > 0) {
                const int c = std::min(rem, 1 + (static_cast<int>(sizes.size()) % 3));
                sizes.push_back(c);
                rem -= c;
            }
            run_case(T, "wide_kqp", sizes, 0, (T == 16), fast_unpack);
        }
    }

    if (do_bench) {
        // 40-layer alternating ABBA CUDA Graph timing on T=8 ng=28 (distinct blobs -> DRAM streaming)
        constexpr int T = 8;
        constexpr int cap = T * kTopK;
        const int counts_t8[] = {8, 7, 6, 5, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        constexpr int ng = static_cast<int>(sizeof(counts_t8) / sizeof(counts_t8[0]));
        constexpr int kLayers = 40;
        const size_t sh_slot = (L8.bytes + 255u) & ~size_t(255);
        uint8_t* d_arena = dalloc<uint8_t>(slot * static_cast<size_t>(kLayers * ng));
        uint8_t* d_sh_arena = dalloc<uint8_t>(sh_slot * static_cast<size_t>(kLayers));
        std::vector<unsigned long long*> l_ptrs(kLayers, nullptr);
        for (int l = 0; l < kLayers; ++l) {
            std::vector<unsigned long long> hp(static_cast<size_t>(ng));
            for (int g = 0; g < ng; ++g) {
                uint8_t* dst_b = d_arena + slot * static_cast<size_t>(l * ng + g);
                ck(cudaMemcpy(dst_b, d_blobs + slot * static_cast<size_t>((l * ng + g) % n_blobs), L.bytes,
                              cudaMemcpyDeviceToDevice), "nvsh9 arena");
                hp[g] = reinterpret_cast<unsigned long long>(dst_b);
            }
            l_ptrs[l] = dalloc<unsigned long long>(static_cast<size_t>(ng));
            ck(cudaMemcpy(l_ptrs[l], hp.data(), static_cast<size_t>(ng) * 8u, cudaMemcpyHostToDevice), "nvsh9 lp");
            ck(cudaMemcpy(d_sh_arena + sh_slot * static_cast<size_t>(l), d_sh_blob, L8.bytes,
                          cudaMemcpyDeviceToDevice), "nvsh9 sha");
        }
        std::vector<int32_t> hs(static_cast<size_t>(cap + 1), 0), hdst(static_cast<size_t>(cap)), htok(static_cast<size_t>(cap));
        int cur = 0;
        for (int g = 0; g < ng; ++g) {
            hs[g] = cur;
            for (int j = 0; j < counts_t8[g]; ++j) {
                hdst[cur] = cur;
                htok[cur] = (cur + j) % T;
                ++cur;
            }
        }
        for (int g = ng; g <= cap; ++g) hs[g] = cur;
        ck(cudaMemcpy(d_start, hs.data(), hs.size() * 4u, cudaMemcpyHostToDevice), "nvsh9 bs");
        ck(cudaMemcpy(d_ng, &ng, 4u, cudaMemcpyHostToDevice), "nvsh9 bng");
        ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4u, cudaMemcpyHostToDevice), "nvsh9 bd");
        ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4u, cudaMemcpyHostToDevice), "nvsh9 bt");

        for (int fast_unpack : {0, 1}) {
            set_env("STRATA_IQ_NVFP4_FAST_UNPACK", fast_unpack ? "1" : "0");
            auto build_graph = [&](bool fused) -> cudaGraphExec_t {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "nvsh9 bcap0");
                for (int l = 0; l < kLayers; ++l) {
                    const uint8_t* sb = d_sh_arena + sh_slot * static_cast<size_t>(l);
                    const uint8_t* sg = sb;
                    const uint8_t* su = sb + L8.up_off;
                    const uint8_t* sd = sb + L8.down_off;
                    if (fused) {
                        k::native_expert_grouped_sh9(L, l_ptrs[l], d_start, d_ng, d_dst, d_tok, cap, cap,
                                                     d_xq, d_scr1, d_out1, sg, su, sd, d_sh_hq, d_sh_out1, T, s);
                    } else {
                        k::native_expert_grouped(L, l_ptrs[l], d_start, d_ng, d_dst, d_tok, cap, cap,
                                                 d_xq, d_scr0, d_out0, s, 0);
                        if (!k::native_mmvq_pair(8, sg, su, d_xq, d_ref_gate, d_ref_up, n_embd, n_ff, T, s)) {
                            k::native_mmvq(8, sg, d_xq, d_ref_gate, n_embd, n_ff, T, s);
                            k::native_mmvq(8, su, d_xq, d_ref_up, n_embd, n_ff, T, s);
                        }
                        k::native_swiglu_quantize_q8_1(d_ref_gate, d_ref_up, d_ref_hq, n_ff, T, s);
                        k::native_mmvq(8, sd, d_ref_hq, d_sh_out0, n_ff, n_embd, T, s);
                    }
                }
                ck(cudaStreamEndCapture(s, &gr), "nvsh9 bcap1");
                ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "nvsh9 binst");
                ck(cudaGraphDestroy(gr), "nvsh9 bgd");
                return ge;
            };
            cudaGraphExec_t ga = build_graph(false);
            cudaGraphExec_t gb = build_graph(true);
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "nvsh9 ev0");
            ck(cudaEventCreate(&e1), "nvsh9 ev1");
            auto time_ms = [&](cudaGraphExec_t ge) -> float {
                ck(cudaEventRecord(e0, s), "nvsh9 er0");
                ck(cudaGraphLaunch(ge, s), "nvsh9 egl");
                ck(cudaEventRecord(e1, s), "nvsh9 er1");
                ck(cudaEventSynchronize(e1), "nvsh9 es");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "nvsh9 ee");
                return ms;
            };
            std::vector<float> ta, tb;
            for (int it = 0; it < 20; ++it) {
                const bool a_first = (it & 1) == 0;
                const float x0 = time_ms(a_first ? ga : gb);
                const float x1 = time_ms(a_first ? gb : ga);
                if (it < 6) continue;
                ta.push_back(a_first ? x0 : x1);
                tb.push_back(a_first ? x1 : x0);
            }
            const float ma = median(ta), mb = median(tb);
            std::printf("  BENCH nvfp4_sh9 fast=%d T=%d ng=%d (40L DRAM): unfused=%.3f ms/w  fused_sh9=%.3f ms/w  delta=%+.1f%% (%.2fx)\n",
                        fast_unpack, T, ng, ma, mb, 100.0f * (mb - ma) / ma, ma / mb);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            ck(cudaGraphExecDestroy(ga), "nvsh9 ga");
            ck(cudaGraphExecDestroy(gb), "nvsh9 gb");
        }
        for (auto* p : l_ptrs) cudaFree(p);
        cudaFree(d_arena);
        cudaFree(d_sh_arena);
    }

    restore_all();
    cudaFree(d_blobs); cudaFree(d_sh_blob); cudaFree(d_xq);
    cudaFree(d_scr0); cudaFree(d_scr1); cudaFree(d_out0); cudaFree(d_out1);
    cudaFree(d_ref_gate); cudaFree(d_ref_up); cudaFree(d_ref_hq); cudaFree(d_sh_hq);
    cudaFree(d_sh_out0); cudaFree(d_sh_out1);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    std::printf("nvfp4_sh9: %d/%d cases passed (0-ULP bit-exact routed + 9th-route Q8_0 shared)\n",
                total_cases - bad_cases, total_cases);
    g_fail += bad_cases;
}
#endif

// #8706 (A24.1): verify decode grouped-expert null-pointer guard across both mode 0 (separate GU/Down)
// and mode 8 (fused GU + LDS Down). Passing grp_ptr[g] == 0 for one group alongside valid sibling groups
// must record the hit, zero the null group's output rows cleanly (over pre-poisoned NaNs), keep sibling
// outputs bit-exact, and trigger 0 CUDA illegal-address errors.
void check_null_expert_guard(cudaStream_t s, std::mt19937& rng) {
    constexpr int gu = 21;   // IQ3_S
    constexpr int dt = 21;   // IQ3_S (or 20 IQ4_NL fallback)
    const int use_dt = k::native_expert_supported(gu, dt, 2048, 512) ? dt : 20;
    if (!k::native_expert_supported(gu, use_dt, 2048, 512)) {
        std::printf("SKIP null_expert_guard: IQ3_S grouped experts not built\n");
        return;
    }
    const auto L = k::native_expert_layout(gu, use_dt, 2048, 512);
    const size_t slot = (L.bytes + 255u) & ~size_t(255u);
    constexpr int n_blobs = 2;
    constexpr int ng = 3;   // group 0 valid, group 1 NULL (#8706), group 2 valid
    constexpr int T = 4;
    constexpr int n_ent = 6;   // 2 entries per group

    uint8_t* d_blobs = dalloc<uint8_t>(slot * n_blobs);
    for (int b = 0; b < n_blobs; ++b) {
        auto blob = random_rows(gu, 2 * L.n_ff, L.n_embd, rng);
        const auto down = random_rows(use_dt, L.n_embd, L.n_ff, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        ck(cudaMemcpy(d_blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "null_guard blob");
    }

    std::vector<float> hx((size_t) T * (size_t) L.n_embd);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (float& v : hx) v = ud(rng);
    float* d_x = dalloc<float>(hx.size());
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "null_guard x");
    void* d_xq = dalloc<uint8_t>((size_t) T * (size_t) (L.n_embd / 32) * 36u);
    k::quantize_q8_1_rows(d_x, T, L.n_embd, d_xq, s);

    void* d_scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(n_ent, L.n_ff));
    float* d_out_ref = dalloc<float>((size_t) n_ent * (size_t) L.n_embd);
    float* d_out_got = dalloc<float>((size_t) n_ent * (size_t) L.n_embd);

    unsigned long long* d_ptr = dalloc<unsigned long long>(ng);
    int32_t* d_start = dalloc<int32_t>(ng + 1);
    int32_t* d_ng = dalloc<int32_t>(1);
    int32_t* d_dst = dalloc<int32_t>(n_ent);
    int32_t* d_tok = dalloc<int32_t>(n_ent);

    const int32_t h_start[ng + 1] = {0, 2, 4, 6};
    const int32_t h_dst[n_ent] = {0, 1, 2, 3, 4, 5};
    const int32_t h_tok[n_ent] = {0, 1, 2, 3, 1, 2};
    ck(cudaMemcpy(d_start, h_start, sizeof(h_start), cudaMemcpyHostToDevice), "null_guard start");
    ck(cudaMemcpy(d_ng, &ng, sizeof(ng), cudaMemcpyHostToDevice), "null_guard ng");
    ck(cudaMemcpy(d_dst, h_dst, sizeof(h_dst), cudaMemcpyHostToDevice), "null_guard dst");
    ck(cudaMemcpy(d_tok, h_tok, sizeof(h_tok), cudaMemcpyHostToDevice), "null_guard tok");

    const unsigned long long ptr_valid[ng] = {
        reinterpret_cast<unsigned long long>(d_blobs),
        reinterpret_cast<unsigned long long>(d_blobs),
        reinterpret_cast<unsigned long long>(d_blobs + slot),
    };
    const unsigned long long ptr_null[ng] = {
        reinterpret_cast<unsigned long long>(d_blobs),
        0ull,
        reinterpret_cast<unsigned long long>(d_blobs + slot),
    };

    const size_t out_n = (size_t) n_ent * (size_t) L.n_embd;
    std::vector<uint32_t> h_ref(out_n), h_got(out_n);

    for (int mode : {0, 8}) {
        k::native_expert_set_mode(mode, 0);
        // Reference with all valid pointers
        ck(cudaMemsetAsync(d_out_ref, 0xFF, out_n * sizeof(float), s), "null_guard poison ref");
        ck(cudaMemcpyAsync(d_ptr, ptr_valid, sizeof(ptr_valid), cudaMemcpyHostToDevice, s), "null_guard ptr valid");
        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, ng, n_ent, d_xq, d_scr, d_out_ref, s, 0);
        ck(cudaStreamSynchronize(s), "null_guard ref sync");
        (void) k::native_expert_null_hits_take();

        // Guarded run with group 1 == nullptr over pre-poisoned NaN output buffer
        ck(cudaMemsetAsync(d_out_got, 0xFF, out_n * sizeof(float), s), "null_guard poison got");
        ck(cudaMemcpyAsync(d_ptr, ptr_null, sizeof(ptr_null), cudaMemcpyHostToDevice, s), "null_guard ptr null");
        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, ng, n_ent, d_xq, d_scr, d_out_got, s, 0);
        ck(cudaStreamSynchronize(s), "null_guard got sync");
        const uint32_t hits = k::native_expert_null_hits_take();

        ck(cudaMemcpy(h_ref.data(), d_out_ref, out_n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "null_guard d2h ref");
        ck(cudaMemcpy(h_got.data(), d_out_got, out_n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "null_guard d2h got");

        size_t null_nonzero = 0, sib_diff = 0;
        for (int e = 0; e < n_ent; ++e) {
            const size_t off = (size_t) e * (size_t) L.n_embd;
            if (e >= 2 && e < 4) {
                for (int64_t r = 0; r < L.n_embd; ++r) {
                    if (h_got[off + (size_t) r] != 0u) ++null_nonzero;
                }
            } else {
                for (int64_t r = 0; r < L.n_embd; ++r) {
                    if (h_got[off + (size_t) r] != h_ref[off + (size_t) r]) ++sib_diff;
                }
            }
        }
        if (hits == 0u || null_nonzero != 0u || sib_diff != 0u) {
            std::printf("  FAIL null_expert_guard mode=%d: hits=%u null_nonzero=%zu sib_diff=%zu\n",
                        mode, hits, null_nonzero, sib_diff);
            ++g_fail;
        } else {
            std::printf("  PASS null_expert_guard mode=%d: hits=%u null_group_exact_zero=1 siblings_bit_exact=1\n",
                        mode, hits);
        }
    }
    k::native_expert_set_mode(-1, 0);

    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_scr);
    cudaFree(d_out_ref); cudaFree(d_out_got);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // keep the trail on a crash
#if defined(__HIP_PLATFORM_AMD__)
    {   // gfx1151 defaults to expert mode 8 (the fused gate/up + SwiGLU + q8_1 LDS kernel) for an unstrided call and to the CUDA layout
        // for a strided one; the two sum in a different order, so "bitwise equal to v1" does not hold between them there (summation
        // order only: round 0214 diagnosis, RESULTS-ENGAMD.md).  Pin the CUDA layout for both runs unless the caller chose a mode.
        cudaDeviceProp prop;
        if (std::getenv("STRATA_EXP_MODE") == nullptr && cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
            std::strstr(prop.gcnArchName, "gfx1151") != nullptr) {
#ifdef _WIN32
            _putenv_s("STRATA_EXP_MODE", "0");
#else
            setenv("STRATA_EXP_MODE", "0", 1);
#endif
            std::printf("gfx1151: STRATA_EXP_MODE=0 pinned for both runs (mode 8 and the CUDA layout differ in summation order)\n");
        }
    }
#endif
    bool do_bench = false, sh9_only = false, nvfp4_wide_only = false, nvfp4_sh9_only = false;
    for (int ai = 1; ai < argc; ++ai) {
        if (std::string(argv[ai]) == "--bench") do_bench = true;
        if (std::string(argv[ai]) == "--sh9-only") sh9_only = true;
        if (std::string(argv[ai]) == "--nvfp4-wide-tc-only") nvfp4_wide_only = true;
        if (std::string(argv[ai]) == "--nvfp4-sh9-only") nvfp4_sh9_only = true;
    }
    const bool any_only = sh9_only || nvfp4_wide_only || nvfp4_sh9_only;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(316);
    if (!any_only) {
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42, 12, 13,
#ifdef STRATA_Q6K_EXPERTS
                   14,
#endif
                   8})        // STRATA_GU_FMTS
        for (int dt : {20, 23, 42, 7, 8, 6, 12}) check(gu, dt, 512, 256, s, rng);   // STRATA_D_FMTS (6 = Q5_0: UD-IQ4_XS / Q3_K_XL, 12 = Q4_K: heretic); IQ4_XS: n_ff % 256
    check(42, 42, 2560, 640, s, rng);
    check(21, 20, 2560, 640, s, rng);                                   // a model's shapes
    // round 0214: every expert type pair of the new Unsloth Qwen3.8-Flash-Next sets at the model's 2560 x 640
    // (IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/Q2_0/IQ3_XXS/IQ4_XS gate/up; Q2_0/IQ4_NL/Q5_0/Q8_0 down; IQ4_XS is 256-wide so n_ff 640 needs a 32-block down)
    for (int gu : {29, 16, 17, 22, 42, 18, 23})
        for (int dt : {42, 20, 6, 8}) check(gu, dt, 2560, 640, s, rng);
    check(21, 23, 2560, 768, s, rng);
    // Qwen4-35B-A3B's UD-IQ2_* files: IQ2_XXS / IQ2_XS / IQ2_S gate/up with the same three as downs, at the model's 2048 x 512
    for (int gu : {16, 17, 22})
        for (int dt : {16, 17, 22}) check(gu, dt, 2048, 512, s, rng);
    // ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B GGUFs at their shape (n_embd 2048, expert FF 512): every gate/up type they use
    // (IQ1_S and IQ1_M, IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S) with every IQ down type (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S).
    // Last, so the checks above keep their random data.
    for (int gu : {19, 29, 16, 17, 22, 18, 21})
        for (int dt : {16, 17, 22, 18, 21}) check(gu, dt, 2048, 512, s, rng);
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!any_only || sh9_only) check_moe_sh9(s, rng, do_bench);
#endif
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (!any_only || nvfp4_wide_only) check_nvfp4_wide_tc(s, rng, do_bench);
#endif
#if defined(STRATA_Q4_OPT) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (!any_only || nvfp4_sh9_only) check_nvfp4_sh9(s, rng, do_bench);
#endif
    if (do_bench && !any_only) bench(s, rng);
    if (!any_only) check_null_expert_guard(s, rng);
    std::printf("native_grouped_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
