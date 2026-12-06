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
void check_pk_moe_q4(cudaStream_t s, std::mt19937& rng, bool do_bench) {
    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };
    const char* prev_em = std::getenv("STRATA_EXP_MODE");
    const std::string saved_em = prev_em ? prev_em : "";
    const char* prev_pk = std::getenv("STRATA_PK_MOE");
    const std::string saved_pk = prev_pk ? prev_pk : "";

    // Test all 4 UD-Q4_K_XL pairs (+ Q4_K/Q4_K) at N=2048, FF=512 across T=1,4,8 (including hot experts cn=5..8, scattered dst, e0>0, and ng=0!)
    const std::pair<int, int> pairs[] = {{12, 13}, {13, 14}, {12, 14}, {13, 13}, {12, 12}};
    const int n_embd = 2048, n_ff = 512;
    const int cap_groups = 64, cap_entries = 64;

    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<float> hx((size_t) 8 * n_embd);
    for (float& v : hx) v = u(rng);
    void* d_x = nullptr;
    float* d_xf = nullptr;
    ck(cudaMalloc(&d_xf, hx.size() * 4), "pk xf");
    ck(cudaMalloc(&d_x, (size_t) 8 * (n_embd / 32) * 36), "pk xq");
    ck(cudaMemcpy(d_xf, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "pk xcp");
    k::quantize_q8_1_rows(d_xf, 8, n_embd, d_x, s);
    ck(cudaStreamSynchronize(s), "pk qsync");

    const size_t scratch_b = k::native_expert_scratch_bytes(cap_entries, n_ff);
    void* d_scratch = nullptr;
    float *d_out0 = nullptr, *d_out1 = nullptr;
    ck(cudaMalloc(&d_scratch, scratch_b), "pk scr");
    ck(cudaMalloc(&d_out0, (size_t) cap_entries * n_embd * 4), "pk o0");
    ck(cudaMalloc(&d_out1, (size_t) cap_entries * n_embd * 4), "pk o1");

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    ck(cudaMalloc(&d_ptr, (size_t) cap_groups * 8), "pk ptr");
    ck(cudaMalloc(&d_start, (size_t) (cap_groups + 1) * 4), "pk st");
    ck(cudaMalloc(&d_ng, 4), "pk ng");
    ck(cudaMalloc(&d_dst, (size_t) cap_entries * 4), "pk dst");
    ck(cudaMalloc(&d_tok, (size_t) cap_entries * 4), "pk tok");

    // Skewed T=8 routing plan with hot experts (cn = 8, 7, 6, 5, 4, 3, 2, 1, ...) -> 28 active groups, 64 entries!
    const int counts_t8[] = {8, 7, 6, 5, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int ng_t8 = (int) (sizeof(counts_t8) / sizeof(counts_t8[0]));

    for (auto [tg, td] : pairs) {
        k::NativeExpertLayout L = k::native_expert_layout(tg, td, n_embd, n_ff);
        const size_t slot = (L.bytes + 255) & ~(size_t) 255;
        // Allocate 32 distinct synthetic expert blobs with valid finite normal scales
        const int n_blobs = 32;
        uint8_t* d_blobs = nullptr;
        ck(cudaMalloc(&d_blobs, (size_t) n_blobs * slot), "pk blobs");
        std::vector<uint8_t> hblob(L.bytes);
        for (int b = 0; b < n_blobs; ++b) {
            for (size_t i = 0; i < L.bytes; ++i) hblob[i] = (uint8_t) (rng() & 0x2fu);   // finite normal FP16 scales & nibbles
            ck(cudaMemcpy(d_blobs + (size_t) b * slot, hblob.data(), L.bytes, cudaMemcpyHostToDevice), "pk bcp");
        }

        // Test 4 regimes: ng=0 (empty), ng=8 (T=1), ng=28 (skewed T=8 cn=1..8 scattered dst), ng=6 (past-0 e0=10 PCIe-style) + CUDA Graph 3x replay!
        for (int reg = 0; reg < 4; ++reg) {
            int ng = (reg == 0) ? 0 : (reg == 1 ? 8 : (reg == 2 ? ng_t8 : 6));
            std::vector<unsigned long long> hptr(cap_groups, 0);
            std::vector<int32_t> hstart(cap_groups + 1, 0), hdst(cap_entries, 0), htok(cap_entries, 0);
            int cur = (reg == 3) ? 10 : 0;   // reg==3 tests PCIe-style non-zero start offset!
            for (int g = 0; g < ng; ++g) {
                hptr[g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
                hstart[g] = cur;
                int c = (reg == 1) ? 1 : (reg == 2 ? counts_t8[g] : (g + 2));   // reg==3: cn = 2..7
                for (int j = 0; j < c; ++j) {
                    hdst[cur] = (reg == 2) ? (cap_entries - 1 - cur) : cur;     // scattered dst in reg==2
                    htok[cur] = (cur + j) % 8;
                    ++cur;
                }
            }
            for (int g = ng; g <= cap_groups; ++g) hstart[g] = cur;
            ck(cudaMemcpy(d_ptr, hptr.data(), hptr.size() * 8, cudaMemcpyHostToDevice), "pk p");
            ck(cudaMemcpy(d_start, hstart.data(), hstart.size() * 4, cudaMemcpyHostToDevice), "pk s");
            ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "pk ng");
            ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4, cudaMemcpyHostToDevice), "pk d");
            ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice), "pk t");

            // Reference: STRATA_EXP_MODE=8 STRATA_PK_MOE=0 (native_gu_fused<512> + native_down_lds<512>)
            set_env("STRATA_EXP_MODE", "8");
            set_env("STRATA_PK_MOE", "0");
            ck(cudaMemsetAsync(d_out0, 0x5a, (size_t) cap_entries * n_embd * 4, s), "pk z0");
            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries, d_x, d_scratch, d_out0, s, 0);

            // Candidate: STRATA_EXP_MODE=8 STRATA_PK_MOE=1 (captured in CUDA Graph & replayed 3x to verify counter reset!)
            set_env("STRATA_PK_MOE", "1");
            ck(cudaMemsetAsync(d_out1, 0x5a, (size_t) cap_entries * n_embd * 4, s), "pk z1");
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "pk cap0");
            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries, d_x, d_scratch, d_out1, s, 0);
            ck(cudaStreamEndCapture(s, &gr), "pk cap1");
            ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "pk inst");
            ck(cudaGraphDestroy(gr), "pk gdes");
            for (int rep = 0; rep < 3; ++rep) ck(cudaGraphLaunch(ge, s), "pk gl");
            ck(cudaStreamSynchronize(s), "pk sync");
            ck(cudaGraphExecDestroy(ge), "pk gedes");

            // Compare ALL cap_entries * n_embd floats (including unwritten sentinel rows!)
            std::vector<float> o0((size_t) cap_entries * n_embd), o1((size_t) cap_entries * n_embd);
            ck(cudaMemcpy(o0.data(), d_out0, o0.size() * 4, cudaMemcpyDeviceToHost), "pk rd0");
            ck(cudaMemcpy(o1.data(), d_out1, o1.size() * 4, cudaMemcpyDeviceToHost), "pk rd1");
            const bool exact = std::memcmp(o0.data(), o1.data(), o0.size() * 4) == 0;
            float md = 0.0f;
            for (size_t i = 0; i < o0.size(); ++i) md = std::max(md, std::fabs(o0[i] - o1[i]));
            if (!exact) {
                std::printf("  FAIL pk_moe_q4 (%d,%d) reg=%d ng=%d cur=%d max_diff=%.3e (not bitwise!)\n", tg, td, reg, ng, cur, md);
                ++g_fail;
            } else {
                std::printf("  PASS pk_moe_q4 (%d,%d) reg=%d ng=%d cur=%d 0-ULP BITWISE EXACT (graph x3)\n", tg, td, reg, ng, cur);
            }
        }

        if (do_bench && ((tg == 12 && td == 13) || (tg == 13 && td == 14) || (tg == 12 && td == 14))) {
            // Re-upload reg==2 (skewed T=8 ng=28 cn=1..8) before benchmarking!
            int ng = ng_t8;
            std::vector<unsigned long long> hptr(cap_groups, 0);
            std::vector<int32_t> hstart(cap_groups + 1, 0), hdst(cap_entries, 0), htok(cap_entries, 0);
            int cur = 0;
            for (int g = 0; g < ng; ++g) {
                hptr[g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
                hstart[g] = cur;
                for (int j = 0; j < counts_t8[g]; ++j) {
                    hdst[cur] = cur;
                    htok[cur] = j % 8;
                    ++cur;
                }
            }
            for (int g = ng; g <= cap_groups; ++g) hstart[g] = cur;
            ck(cudaMemcpy(d_ptr, hptr.data(), hptr.size() * 8, cudaMemcpyHostToDevice), "bp");
            ck(cudaMemcpy(d_start, hstart.data(), hstart.size() * 4, cudaMemcpyHostToDevice), "bs");
            ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "bng");
            ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4, cudaMemcpyHostToDevice), "bd");
            ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice), "bt");

            // 40-layer-equivalent microbench for base vs pk_moe_q4 at T=8 (ng=28, cn=1..8)
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            auto bench_mode = [&](const char* pk_val) {
                set_env("STRATA_EXP_MODE", "8");
                set_env("STRATA_PK_MOE", pk_val);
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "bcap0");
                for (int r = 0; r < 16; ++r)
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_groups, cap_entries, d_x, d_scratch, d_out1, s, 0);
                ck(cudaStreamEndCapture(s, &gr), "bcap1");
                ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "binst");
                ck(cudaGraphDestroy(gr), "bgdes");
                for (int w = 0; w < 3; ++w) ck(cudaGraphLaunch(ge, s), "bwarm");
                ck(cudaStreamSynchronize(s), "bwsync");
                cudaEventRecord(e0, s);
                for (int it = 0; it < 10; ++it) ck(cudaGraphLaunch(ge, s), "bit");
                cudaEventRecord(e1, s);
                ck(cudaEventSynchronize(e1), "besync");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                ck(cudaGraphExecDestroy(ge), "bgedes");
                return (double) ms * 1000.0 / 160.0;   // us per layer
            };
            const double us_base = bench_mode("0");
            const double us_pk = bench_mode("1");
            std::printf("  BENCH pk_moe_q4 (%d,%d) T=8 ng=28: base=%.2f us/L  pk=%.2f us/L  delta=%+.1f%% (40L: %.3f -> %.3f ms)\n",
                        tg, td, us_base, us_pk, 100.0 * (us_pk - us_base) / us_base, us_base * 0.04, us_pk * 0.04);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_blobs);
    }

    set_env("STRATA_EXP_MODE", prev_em ? saved_em.c_str() : nullptr);
    set_env("STRATA_PK_MOE", prev_pk ? saved_pk.c_str() : nullptr);
    cudaFree(d_xf); cudaFree(d_x); cudaFree(d_scratch); cudaFree(d_out0); cudaFree(d_out1);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
}
#endif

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
    bool do_bench = false, pk_only = false;
    for (int ai = 1; ai < argc; ++ai) {
        if (std::string(argv[ai]) == "--bench") do_bench = true;
        if (std::string(argv[ai]) == "--pk-only") pk_only = true;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(316);
    if (!pk_only) {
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
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    check_pk_moe_q4(s, rng, do_bench);
#endif
    if (do_bench && !pk_only) bench(s, rng);
    std::printf("native_grouped_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
