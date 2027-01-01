// tests/cuda/expert_wide_check.cu - STRATA_EXPERT_WIDE's kernel (expert_wide.cu) against the engine's present path for steps of 9 to 32 tokens.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Present path: native_expert_grouped, shared_expert_multi, bf16_gemv_fp32_mmvf_multi (the shared expert's gate), native_moe_combine_multi.
// Compared byte for byte, for every pair of formats, 9 to 32 tokens, with realistic group sizes, with all tokens on 8 experts, with 256 experts of one
// token, and with missing experts: every expert's output, the shared expert's output, the gate, the combined result, and nothing written behind them.
// The present path is also held against itself with one token at a time.  Then linked chains of 40 layers: the same results again, and microseconds a layer.
// Synthetic data, no model.  usage: expert_wide_check [quick]     (quick: no chains)     Last line: PASS or FAIL; exit code 0 or 1.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/expert_wide.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>

using namespace strata::kernels;
#define OK(e) do { const cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nEXPERT WIDE CHECK: FAIL (a CUDA call failed)\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

namespace {
constexpr int N = 2048, K = 8, LAYERS = 40, KINDS = 12;

uint16_t half_of(float f) { const __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
void random_blocks(int type, uint8_t* p, size_t bytes, std::mt19937& r) {   // random codes, sensible scales
    for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t v = r(); std::memcpy(p + i, &v, 4); }
    const size_t b = type == 23 ? 136 : type == 12 ? 144 : type == 11 ? 110 : type == 10 ? 84 : 34;
    for (size_t i = 0; i + b <= bytes; i += b) {
        const float sign = (type == 23 || type == 11) && (r() & 1) ? -1.0f : 1.0f;
        const uint16_t d = half_of(sign * (0.0005f + 0.001f * (float) (r() % 1000) / 1000.0f)), m = half_of(0.002f + 0.01f * (float) (r() % 1000) / 1000.0f);
        if (type == 23 || type == 8) std::memcpy(p + i, &d, 2);
        else if (type == 12) { std::memcpy(p + i, &d, 2); std::memcpy(p + i + 2, &m, 2); }
        else if (type == 11) std::memcpy(p + i + 108, &d, 2);
        else { std::memcpy(p + i + 80, &d, 2); std::memcpy(p + i + 82, &m, 2); }
    }
}

struct Step {                                  // which experts the tokens go to, in the plan's form
    int n_tok = 0, groups = 0;
    std::vector<int32_t> start, dst, tok;
    std::vector<int> size;
};
Step step_of(int n_tok, int want, std::mt19937& r) {   // want: about so many different experts; 8: all tokens on the same; 8 n: all different
    std::vector<std::vector<int>> who(n_tok);
    int found = 0;
    for (int pool = 8; pool <= 512; pool += 2) {
        std::set<int> all;
        for (int t = 0; t < n_tok; ++t) {
            std::set<int> s;
            if (want == 8 * n_tok) for (int k = 0; k < 8; ++k) s.insert(8 * t + k);
            else s.insert(0);                                   // one expert has every token
            while ((int) s.size() < 8) {
                const double u = (double) (r() % 1000000) / 1e6;
                s.insert(want == 8 ? (int) s.size() : (int) ((double) pool * u * u));   // the others: some often, most rarely
            }
            who[t].assign(s.begin(), s.end());
            all.insert(s.begin(), s.end());
        }
        found = (int) all.size();
        if (found >= want || want == 8) break;
    }
    std::vector<std::vector<std::pair<int, int>>> of(1024);     // expert -> (token, rank)
    for (int t = 0; t < n_tok; ++t) for (int k = 0; k < 8; ++k) of[who[t][k]].push_back({t, k});
    of.erase(std::remove_if(of.begin(), of.end(), [](const auto& v) { return v.empty(); }), of.end());
    std::stable_sort(of.begin(), of.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    Step s;
    s.n_tok = n_tok; s.groups = (int) of.size(); s.start.push_back(0);
    for (const auto& g : of) {
        for (const auto& e : g) { s.tok.push_back(e.first); s.dst.push_back(e.first * 8 + e.second); }
        s.start.push_back((int32_t) s.tok.size());
        s.size.push_back((int) g.size());
    }
    s.start.resize(8 * n_tok + 1, 8 * n_tok);
    return s;
}

template <class T> T* put(const std::vector<T>& v) { T* p = nullptr; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

struct Card {
    uint8_t *arena = nullptr, *sh = nullptr, *xq = nullptr, *scratch = nullptr, *shq = nullptr;
    uint16_t* gate_row = nullptr;
    float *x = nullptr, *parts = nullptr, *shared = nullptr, *g = nullptr, *w = nullptr, *y = nullptr, *tmp_g = nullptr, *tmp_u = nullptr;
    cudaStream_t s = nullptr;
};
constexpr size_t kShGu = (size_t) N * 512 / 32 * 34;

// one layer; mode 0: the present path, 1 / 2: expert_wide with one / two launches.  y0: where the combined rows go
void layer(const Card& c, const NativeExpertLayout& L, const unsigned long long* ptr, const int32_t* start, const int32_t* ng, const int32_t* dst, const int32_t* tok, int n, int l,
           int mode, float* y0) {
    const uint8_t* sh = c.sh + 3 * kShGu * (size_t) l;
    const int cap = 8 * n;
    if (mode == 0) {
        native_expert_grouped(L, ptr, start, ng, dst, tok, cap, cap, c.xq, c.scratch, c.parts, c.s);
        NativeSharedWeights nw;
        nw.gate_type = nw.up_type = nw.down_type = 8;
        nw.gate_data = sh; nw.up_data = sh + kShGu; nw.down_data = sh + 2 * kShGu; nw.q8_1 = c.shq;
        shared_expert_multi(n, c.x, nullptr, nw, c.gate_row, c.tmp_g, c.tmp_u, c.g, c.shared, N, 512, c.s, c.xq);
        native_moe_combine_multi(c.parts, c.w, c.shared, y0, N, K, n, c.s);
        return;
    }
    expert_wide_force(mode);
    ExpertWideShared e;
    e.gate = sh; e.up = sh + kShGu; e.down = sh + 2 * kShGu; e.hq = c.shq; e.out = c.shared; e.gate_row = c.gate_row; e.x = c.x; e.gate_value = c.g;
    if (!expert_wide_launch(L, ptr, start, ng, dst, tok, n, c.xq, c.scratch, c.parts, e, c.s)) {
        std::printf("gate/up %d, down %d, %d tokens: not taken\nEXPERT WIDE CHECK: FAIL (the kernel does not run on this card)\n", L.gu_type, L.d_type, n);
        std::exit(1);
    }
    native_moe_combine_multi_hits_gated(c.parts, c.w, c.shared, c.g, y0, N, K, n, c.s);
}

struct Result { std::vector<uint32_t> parts, shared, g, y; };
Result read_back(const Card& c) {
    Result r;
    r.parts.resize((size_t) 256 * N); r.shared.resize((size_t) 32 * N); r.g.resize(36); r.y.resize((size_t) 32 * N);
    OK(cudaStreamSynchronize(c.s));
    OK(cudaMemcpy(r.parts.data(), c.parts, r.parts.size() * 4, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(r.shared.data(), c.shared, r.shared.size() * 4, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(r.g.data(), c.g, r.g.size() * 4, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(r.y.data(), c.y, r.y.size() * 4, cudaMemcpyDeviceToHost));
    return r;
}
void wipe(const Card& c) {
    OK(cudaMemset(c.parts, 0xff, (size_t) 256 * N * 4)); OK(cudaMemset(c.shared, 0xff, (size_t) 32 * N * 4)); OK(cudaMemset(c.g, 0xff, 36 * 4)); OK(cudaMemset(c.y, 0xff, (size_t) 32 * N * 4));
}
size_t differ(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) { size_t d = 0; for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i]; return d; }
}  // namespace

int main(int argc, char** argv) {
    // the engine's own defaults for this card (its line "strata start: ... switches="), before anything reads them
    if (std::getenv("EXPERT_WIDE_CHECK_READY") == nullptr) {
        for (const char* k : {"STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST", "STRATA_NV8211", "STRATA_MMVQ_WIDE_EXACT", "STRATA_DF_PDL", "STRATA_LFUSE", "STRATA_Q80_ROWS1"}) setenv(k, "1", 0);
        setenv("STRATA_EXP_MODE", "8", 0); setenv("STRATA_LFUSE_PAIR", "0", 0); setenv("STRATA_SMALL_UNR", "3", 0);
        setenv("EXPERT_WIDE_CHECK_READY", "1", 1);
        execv("/proc/self/exe", argv);
        std::printf("EXPERT WIDE CHECK: FAIL (could not start again with the engine's switches)\n");
        return 1;
    }
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    shared_expert_set_native_bf16(true);
    native_moe_combine_set_enabled(true);
    std::mt19937 rng(11);
    Card c;
    OK(cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking));
    size_t free_b = 0, total_b = 0;
    OK(cudaMemGetInfo(&free_b, &total_b));
    const size_t arena_b = std::min<size_t>(6000000000ull, free_b / 2);
    OK(cudaMalloc(&c.arena, arena_b)); OK(cudaMalloc(&c.sh, 3 * kShGu * LAYERS));
    std::vector<uint8_t> hs(3 * kShGu);
    random_blocks(8, hs.data(), hs.size(), rng);
    for (int l = 0; l < LAYERS; ++l) OK(cudaMemcpy(c.sh + 3 * kShGu * (size_t) l, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) 32 * N), hw((size_t) 32 * K);
    for (float& v : hx) v = nd(rng);
    for (int i = 0; i < 40; ++i) hx[rng() % hx.size()] *= 60.0f;              // a few large activations, as in the model
    for (float& v : hw) v = 0.02f + 0.3f * (float) (rng() % 1000) / 1000.0f;
    std::vector<uint16_t> hg(N);
    for (uint16_t& v : hg) { const float f = 0.03f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    c.x = put(hx); c.w = put(hw); c.gate_row = put(hg);
    OK(cudaMalloc(&c.xq, (size_t) 32 * 64 * 36)); OK(cudaMalloc(&c.scratch, native_expert_scratch_bytes(256, 512) + 4096)); OK(cudaMalloc(&c.shq, (size_t) 32 * 64 * 36 + 4096));
    OK(cudaMalloc(&c.parts, (size_t) 256 * N * 4)); OK(cudaMalloc(&c.shared, (size_t) 32 * N * 4)); OK(cudaMalloc(&c.g, 36 * 4));
    OK(cudaMalloc(&c.y, (size_t) 32 * N * 4 * (LAYERS + 1))); OK(cudaMalloc(&c.tmp_g, (size_t) 32 * 512 * 4)); OK(cudaMalloc(&c.tmp_u, (size_t) 32 * 512 * 4));
    quantize_q8_1_rows(c.x, 32, N, c.xq, c.s);
    OK(cudaStreamSynchronize(c.s));

    int cases = 0, bad = 0, reference_bad = 0;
    double sum_old = 0.0, sum_new = 0.0;
    const int pairs[][2] = {{23, 23}, {23, 12}, {11, 23}, {12, 12}, {10, 23}, {11, 12}, {12, 23}};
    const int steps[][2] = {{9, 30}, {12, 36}, {16, 43}, {24, 53}, {31, 60}, {32, 61}, {32, 8}, {32, 256}};
    for (const auto& pr : pairs) {
        const NativeExpertLayout L = native_expert_layout(pr[0], pr[1], N, 512);
        const size_t blob = (L.bytes + 255) & ~(size_t) 255;
        const int n_arena = (int) std::min<size_t>(arena_b / blob, 4000);
        std::vector<uint8_t> hb(blob);
        for (int e = 0; e < n_arena; ++e) {
            if (e < KINDS) {
                random_blocks(pr[0], hb.data(), L.up_off, rng); random_blocks(pr[0], hb.data() + L.up_off, L.down_off - L.up_off, rng);
                random_blocks(pr[1], hb.data() + L.down_off, N * L.d_row, rng);
                OK(cudaMemcpy(c.arena + blob * (size_t) e, hb.data(), blob, cudaMemcpyHostToDevice));
            } else OK(cudaMemcpyAsync(c.arena + blob * (size_t) e, c.arena + blob * (size_t) (e % KINDS), blob, cudaMemcpyDeviceToDevice));
        }
        OK(cudaDeviceSynchronize());
        for (const auto& st : steps) {
            const int n = st[0];
            const Step S = step_of(n, st[1], rng);
            int32_t *start = put(S.start), *dst = put(S.dst), *tok = put(S.tok), *ng = put(std::vector<int32_t>{S.groups});
            std::vector<unsigned long long> hp((size_t) 256 * LAYERS);
            for (int l = 0; l < LAYERS; ++l) {
                std::set<int> used;
                for (int g = 0; g < 256; ++g) {
                    int e; do e = (int) (rng() % n_arena); while (!used.insert(e).second);
                    hp[(size_t) l * 256 + g] = (unsigned long long) (uintptr_t) (c.arena + blob * (size_t) e);
                }
            }
            hp[3] = 0ull; hp[S.groups - 1] = 0ull;                    // layer 0: two experts are missing
            hp[256 + 1] = (unsigned long long) (uintptr_t) (c.arena + blob * (size_t) (n_arena - 1));   // layer 1: the last bytes of the arena
            unsigned long long* ptr = put(hp);
            size_t d[2] = {0, 0}, single = 0;
            for (int l = 0; l < 3; ++l) {
                wipe(c);
                layer(c, L, ptr + 256 * l, start, ng, dst, tok, n, l, 0, c.y);
                Result want = read_back(c);
                {   // the shared expert before its gate, and the gate alone: what the new kernel hands to the combine
                    NativeSharedWeights nw;
                    const uint8_t* sh = c.sh + 3 * kShGu * (size_t) l;
                    nw.gate_type = nw.up_type = nw.down_type = 8; nw.gate_data = sh; nw.up_data = sh + kShGu; nw.down_data = sh + 2 * kShGu; nw.q8_1 = c.shq;
                    OK(cudaMemset(c.shared, 0xff, (size_t) 32 * N * 4)); OK(cudaMemset(c.g, 0xff, 36 * 4));
                    shared_expert_multi(n, c.x, nullptr, nw, c.gate_row, c.tmp_g, c.tmp_u, c.g, c.shared, N, 512, c.s, c.xq, 1);
                    bf16_gemv_fp32_mmvf_multi(c.x, N, c.gate_row, c.g, 1, N, 1, n, c.s);
                    const Result raw = read_back(c);
                    want.shared = raw.shared; want.g = raw.g;
                }
                if (l == 1) {   // the present path with one token at a time: eight experts, one entry each
                    std::vector<unsigned long long> p1(8); std::vector<int32_t> s1(9), t1(8, 0), d1(8), n1{8};
                    for (int i = 0; i <= 8; ++i) s1[i] = i;
                    for (int i = 0; i < 8; ++i) d1[i] = i;
                    for (int t = 0; t < n; t += std::max(1, n / 4)) {
                        for (int g = 0; g < S.groups; ++g) for (int e = S.start[g]; e < S.start[g + 1]; ++e) if (S.tok[e] == t) p1[S.dst[e] - 8 * t] = hp[(size_t) 256 * l + g];
                        unsigned long long* a = put(p1); int32_t *b0 = put(s1), *b1 = put(t1), *b2 = put(d1), *b3 = put(n1);
                        OK(cudaMemset(c.parts, 0xff, (size_t) 256 * N * 4));
                        native_expert_grouped(L, a, b0, b3, b2, b1, 8, 8, c.xq + (size_t) t * 64 * 36, c.scratch, c.parts, c.s);
                        const Result one = read_back(c);
                        for (size_t i = 0; i < (size_t) 8 * N; ++i) single += one.parts[i] != want.parts[(size_t) t * 8 * N + i];
                        OK(cudaFree(a)); OK(cudaFree(b0)); OK(cudaFree(b1)); OK(cudaFree(b2)); OK(cudaFree(b3));
                    }
                }
                for (int mode = 1; mode <= 2; ++mode) {
                    wipe(c);
                    layer(c, L, ptr + 256 * l, start, ng, dst, tok, n, l, mode, c.y);
                    const Result got = read_back(c);
                    const size_t a = differ(want.parts, got.parts), b = differ(want.shared, got.shared), e = differ(want.g, got.g), y = differ(want.y, got.y);
                    if (a + b + e + y != 0 && d[mode - 1] == 0)
                        std::printf("   layer %d, STRATA_EXPERT_WIDE=%d: %zu of the experts' values, %zu of the shared expert's, %zu gates, %zu results differ\n", l, mode, a, b, e, y);
                    d[mode - 1] += a + b + e + y;
                }
            }
            double us[3] = {0, 0, 0};
            size_t chain[2] = {0, 0};
            if (!quick) {
                std::vector<uint32_t> ys[3];
                hp[3] = hp[4]; hp[S.groups - 1] = hp[5];
                OK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
                for (int mode = 0; mode < 3; ++mode) {
                    cudaGraph_t g; cudaGraphExec_t ge;
                    OK(cudaMemset(c.y, 0xff, (size_t) 32 * N * 4 * LAYERS));
                    OK(cudaStreamBeginCapture(c.s, cudaStreamCaptureModeThreadLocal));
                    pdl_scope() = pdl_supported();
                    for (int l = 0; l < LAYERS; ++l) layer(c, L, ptr + 256 * l, start, ng, dst, tok, n, l, mode, c.y + (size_t) l * 32 * N);
                    pdl_scope() = false;
                    OK(cudaStreamEndCapture(c.s, &g)); OK(cudaGraphInstantiate(&ge, g, 0));
                    cudaEvent_t a, b;
                    OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b));
                    std::vector<float> ms;
                    for (int r = 0; r < 11; ++r) {
                        OK(cudaEventRecord(a, c.s)); OK(cudaGraphLaunch(ge, c.s)); OK(cudaEventRecord(b, c.s)); OK(cudaEventSynchronize(b));
                        float m = 0; OK(cudaEventElapsedTime(&m, a, b)); ms.push_back(m);
                    }
                    std::sort(ms.begin(), ms.end());
                    us[mode] = ms[ms.size() / 2] * 1000.0 / LAYERS;
                    ys[mode].resize((size_t) 32 * N * LAYERS);
                    OK(cudaMemcpy(ys[mode].data(), c.y, ys[mode].size() * 4, cudaMemcpyDeviceToHost));
                    if (mode > 0) chain[mode - 1] = differ(ys[0], ys[mode]);
                    OK(cudaEventDestroy(a)); OK(cudaEventDestroy(b)); OK(cudaGraphExecDestroy(ge)); OK(cudaGraphDestroy(g));
                }
                sum_old += us[0]; sum_new += std::min(us[1], us[2]);
            }
            const bool ok = d[0] + d[1] + chain[0] + chain[1] == 0;
            ++cases; bad += !ok; reference_bad += single != 0;
            std::printf("gate/up %2d down %2d  %2d tokens on %3d experts (largest %2d): %s%s", pr[0], pr[1], n, S.groups, S.size[0], ok ? "same bytes" : "DIFFERENT",
                        single != 0 ? ", but the present path differs from one token at a time" : "");
            if (chain[0] + chain[1] != 0) std::printf(" (chains: %zu, %zu values)", chain[0], chain[1]);
            if (!quick) std::printf("   us a layer: now %6.1f, one launch %6.1f, two launches %6.1f", us[0], us[1], us[2]);
            std::printf("\n");
            std::fflush(stdout);
            OK(cudaFree(start)); OK(cudaFree(dst)); OK(cudaFree(tok)); OK(cudaFree(ng)); OK(cudaFree(ptr));
        }
    }
    if (!quick) std::printf("all cases together, us a layer: now %.0f, the better of the two new ways %.0f (now: the shared expert in line; in the engine it runs beside the experts)\n", sum_old, sum_new);
    if (reference_bad != 0) std::printf("note: in %d cases the present path itself differs from one token at a time\n", reference_bad);
    if (bad == 0) std::printf("EXPERT WIDE CHECK: PASS (%d cases, every byte the same)\n", cases);
    else std::printf("EXPERT WIDE CHECK: FAIL (%d of %d cases differ)\n", bad, cases);
    return bad == 0 ? 0 : 1;
}
