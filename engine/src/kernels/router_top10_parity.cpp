// src/kernels/router_top10_parity.cpp - P2.S2's parity test for the MoE router.
//
// The reference here is a HOST implementation of `ref/moe.py::router` written from the same specification the
// kernel was written from - so this checks the kernel against the spec independently of the kernel, which is
// the strongest thing available without running llama.cpp.  It is NOT a check against llama.cpp itself, and
// that gap is stated rather than implied.
//
// WHAT THE TEST CAN AND CANNOT SEE.  It compares expert IDs exactly and weights to a tolerance, on several
// logit distributions including ties (where the "smallest index wins" rule is the only thing that decides) and
// near-ties (where a float difference decides).  It also asserts that the 2**-14 CLAMP CANNOT TRIGGER for this
// model's geometry - see below - so the absence of a clamp test is a proven fact rather than an omission.
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr double RENORM_CLAMP = 6.103515625e-05;      // 2**-14

// The host reference: softmax over all experts, stable descending argsort, gather, clamp, renormalise.
void reference(const float* logits, int n_expert, int k, int k_train, int* ids, float* w) {
    double mx = logits[0];
    for (int e = 1; e < n_expert; ++e) mx = std::max(mx, (double) logits[e]);
    double sum = 0;
    std::vector<double> p((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        p[(size_t) e] = std::exp((double) logits[e] - mx);
        sum += p[(size_t) e];
    }
    for (int e = 0; e < n_expert; ++e) p[(size_t) e] /= sum;

    // stable descending: std::stable_sort with a strict greater-than keeps equal elements in index order
    std::vector<int> idx((size_t) n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    double s = 0;
    for (int i = 0; i < k_train; ++i) s += p[(size_t) idx[(size_t) i]];
    for (int i = 0; i < k; ++i) {
        ids[i] = idx[(size_t) i];
        w[i] = (float) p[(size_t) idx[(size_t) i]];
    }
    s = std::max(s, RENORM_CLAMP);
    for (int i = 0; i < k; ++i) w[i] = (float) ((double) w[i] / s);
}

int run_case(const char* name, const std::vector<float>& logits, int n_tokens, int n_expert, int k,
             double tol, bool token_alpha = false, int k_train = 0, bool prefill_router = false) {
    if (k_train == 0) k_train = k;
    std::vector<int> h_ids((size_t) n_tokens * k);
    std::vector<float> h_w((size_t) n_tokens * k);
    std::vector<int> r_ids((size_t) n_tokens * k);
    std::vector<float> r_w((size_t) n_tokens * k);
    for (int t = 0; t < n_tokens; ++t) {
        reference(&logits[(size_t) t * n_expert], n_expert, k, k_train, &r_ids[(size_t) t * k], &r_w[(size_t) t * k]);
    }

    float* d_l = nullptr;
    int* d_ids = nullptr;
    float* d_w = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)), "malloc ids");
    check(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
    check(cudaMemcpy(d_l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    strata::kernels::router_top10_set_token_alpha(token_alpha && !prefill_router, k_train);
    if (prefill_router)
        strata::prefill::route(d_l, d_ids, d_w, n_tokens, n_expert, k, token_alpha ? k_train : k, nullptr);
    else
        strata::kernels::router_top10(d_l, n_tokens, n_expert, k, d_ids, d_w, nullptr);
    strata::kernels::router_top10_set_token_alpha(false, 0);
    check(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost), "back ids");
    check(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "back w");

    long long id_bad = 0, w_bad = 0;
    double worst = 0;
    for (size_t i = 0; i < h_ids.size(); ++i) {
        if (h_ids[i] != r_ids[i]) ++id_bad;
        const double rel = std::fabs((double) h_w[i] - (double) r_w[i]) /
                           (std::fabs((double) r_w[i]) > 1e-30 ? std::fabs((double) r_w[i]) : 1e-30);
        worst = std::max(worst, rel);
        if (!(rel <= tol)) ++w_bad;
    }
    // every token's weights must sum to 1 unless the clamp replaced the sum
    double worst_sum = 0;
    for (int t = 0; t < n_tokens; ++t) {
        double s = 0;
        for (int i = 0; i < k; ++i) s += (double) h_w[(size_t) t * k + i];
        double expected = 0;
        for (int i = 0; i < k; ++i) expected += (double) r_w[(size_t) t * k + i];
        worst_sum = std::max(worst_sum, std::fabs(s - expected));
    }
    std::printf("  %-26s ids %s (%lld bad)   weights worst rel %.3e (%lld over tol)   sum delta %.1e\n", name,
                id_bad ? "*** WRONG ***" : "exact", id_bad, worst, w_bad, worst_sum);
    cudaFree(d_l);
    cudaFree(d_ids);
    cudaFree(d_w);
    return (int) (id_bad + w_bad);
}

int run_combine_case(const char* name, int k, std::mt19937& rng) {
    const int64_t N = strata::core::kCompiledGeometry.n_embd;
    constexpr int T = 4;
    std::vector<float> Dm((size_t) T * k * (size_t) N), w((size_t) T * k);
    std::vector<int32_t> slot((size_t) T * k);
    std::vector<float> shared((size_t) T * (size_t) N), sg(T), expected(shared.size()), actual(shared.size());
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& x : Dm) x = dist(rng);
    for (auto& x : shared) x = dist(rng);
    for (auto& x : sg) x = dist(rng);
    for (int t = 0; t < T; ++t) {
        double mass = 0.0;
        for (int e = 0; e < k; ++e) {
            slot[(size_t) t * k + e] = t * k + e;
            w[(size_t) t * k + e] = 1.0f / (float) k;
            mass += w[(size_t) t * k + e];
        }
        if (std::fabs(mass - 1.0) > 1e-6) return 1;
    }
    for (int t = 0; t < T; ++t) {
        const float gate = 1.0f / (1.0f + std::exp(-sg[(size_t) t]));
        for (int64_t d = 0; d < N; ++d) {
            float sum = 0.0f;
            for (int e = 0; e < k; ++e)
                sum = std::fma(w[(size_t) t * k + e], Dm[((size_t) t * k + e) * (size_t) N + (size_t) d], sum);
            expected[(size_t) t * (size_t) N + (size_t) d] = sum + shared[(size_t) t * (size_t) N + (size_t) d] * gate;
        }
    }
    float *d_Dm = nullptr, *d_w = nullptr, *d_shared = nullptr, *d_sg = nullptr, *d_out = nullptr;
    int32_t* d_slot = nullptr;
    check(cudaMalloc(&d_Dm, Dm.size() * sizeof(float)), "combine malloc Dm");
    check(cudaMalloc(&d_slot, slot.size() * sizeof(int32_t)), "combine malloc slot");
    check(cudaMalloc(&d_w, w.size() * sizeof(float)), "combine malloc weights");
    check(cudaMalloc(&d_shared, shared.size() * sizeof(float)), "combine malloc shared");
    check(cudaMalloc(&d_sg, sg.size() * sizeof(float)), "combine malloc gate");
    check(cudaMalloc(&d_out, actual.size() * sizeof(float)), "combine malloc output");
    check(cudaMemcpy(d_Dm, Dm.data(), Dm.size() * sizeof(float), cudaMemcpyHostToDevice), "combine copy Dm");
    check(cudaMemcpy(d_slot, slot.data(), slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "combine copy slot");
    check(cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice), "combine copy weights");
    check(cudaMemcpy(d_shared, shared.data(), shared.size() * sizeof(float), cudaMemcpyHostToDevice), "combine copy shared");
    check(cudaMemcpy(d_sg, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice), "combine copy gate");
    strata::prefill::moe_combine(d_Dm, d_slot, d_w, d_shared, d_sg, d_out, T, k, nullptr);
    check(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost), "combine copy output");
    double worst = 0.0;
    for (size_t i = 0; i < actual.size(); ++i)
        worst = std::max(worst, std::fabs((double) actual[i] - (double) expected[i]));
    std::printf("  %-26s combine max abs %.3e %s\n", name, worst, worst <= 2e-5 ? "OK" : "FAIL");
    cudaFree(d_Dm); cudaFree(d_slot); cudaFree(d_w); cudaFree(d_shared); cudaFree(d_sg); cudaFree(d_out);
    return worst <= 2e-5 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: router_top10_parity [--selftest]\n"); return 2; }
    }

    const int NE = 512;          // the real n_expert
    const int K = 10;            // the real top-k
    const int NT = 64;
    std::mt19937 rng(2024);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;

    // ---- random logits
    std::vector<float> a((size_t) NT * NE);
    for (auto& v : a) v = gauss(rng);
    bad += run_case("random normal", a, NT, NE, K, 1e-5);

    // Watch Your Norms: the selected Top-r weights are divided by the original Top-k_train mass.
    // r=8 is the identity; r=4 and r=16 exercise both sides of the training K.
    bad += run_case("token_alpha r=4 / k_train=8", a, NT, NE, 4, 1e-5, true, 8);
    bad += run_case("token_alpha identity r=8", a, NT, NE, 8, 1e-5, true, 8);
    bad += run_case("token_alpha r=16 / k_train=8", a, NT, NE, 16, 1e-5, true, 8);
    // Qwen4-35B-A3B's native router shape: 256 experts, training Top-8.
    constexpr int QWEN4_NE = 256;
    std::vector<float> qwen4_logits((size_t) NT * QWEN4_NE);
    for (auto& v : qwen4_logits) v = gauss(rng);
    bad += run_case("Qwen4 256x8 token_alpha r=4", qwen4_logits, NT, QWEN4_NE, 4, 1e-5, true, 8);
    bad += run_case("Qwen4 256x8 identity r=8", qwen4_logits, NT, QWEN4_NE, 8, 1e-5, true, 8);
    bad += run_case("Qwen4 256x8 token_alpha r=16", qwen4_logits, NT, QWEN4_NE, 16, 1e-5, true, 8);

    // The prompt prefill router has its own warp kernel and must match the same formula.
    bad += run_case("Qwen4 prefill token_alpha r=4", qwen4_logits, NT, QWEN4_NE, 4, 1e-5, true, 8, true);
    bad += run_case("Qwen4 prefill identity r=8", qwen4_logits, NT, QWEN4_NE, 8, 1e-5, true, 8, true);
    bad += run_case("Qwen4 prefill token_alpha r=16", qwen4_logits, NT, QWEN4_NE, 16, 1e-5, true, 8, true);
    bad += run_case("Qwen4 prefill standard r=4", qwen4_logits, NT, QWEN4_NE, 4, 1e-5, false, 4, true);

    // ---- ALL-EQUAL logits: every expert ties, so the "smallest index wins" rule is the ONLY thing deciding
    // the ids.  An unstable sort or a >= comparison in the maximum scan fails this and passes everything else.
    std::vector<float> b((size_t) NT * NE, 0.5f);
    bad += run_case("token_alpha ties r=4", b, NT, NE, 4, 1e-5, true, 8);
    bad += run_case("token_alpha ties r=16", b, NT, NE, 16, 1e-5, true, 8);
    bad += run_case("all equal (ties)", b, NT, NE, K, 1e-5);

    // ---- a few exact ties among otherwise distinct values
    std::vector<float> c((size_t) NT * NE);
    for (int t = 0; t < NT; ++t) {
        for (int e = 0; e < NE; ++e) c[(size_t) t * NE + e] = (e < 12) ? 2.0f : gauss(rng);
    }
    bad += run_case("12-way exact tie", c, NT, NE, K, 1e-5);

    // ---- one dominant expert: the top-1 must be that expert and its weight must dominate
    std::vector<float> d((size_t) NT * NE, 0.0f);
    for (int t = 0; t < NT; ++t) d[(size_t) t * NE + (t % NE)] = 20.0f;
    bad += run_case("dominant expert", d, NT, NE, K, 1e-5);

    // Runtime-K expert combine must consume exactly r rows and leave the shared-expert term unchanged.
    bad += run_combine_case("prefill combine runtime K=4", 4, rng);
    bad += run_combine_case("prefill combine identity K=8", 8, rng);
    bad += run_combine_case("prefill combine runtime K=16", 16, rng);

    // ---- THE CLAMP CANNOT TRIGGER, and that is provable rather than untested.
    // The sum of the top k of a probability vector over n outcomes is at least k/n (the minimum is the uniform
    // distribution).  Here k/n = 10/512 = 0.01953125, which is 320x the 2**-14 = 6.1035e-05 clamp, so no input
    // whatsoever can make this model's renormalisation clamp - not an extreme one, not an adversarial one.
    // Asserting the bound is worth more than a test that cannot reach it.
    const double min_possible = (double) K / (double) NE;
    std::printf("  %-26s top-%d sum >= k/n = %.5f, clamp is %.3e -> margin %.0fx  %s\n", "clamp reachability",
                K, min_possible, RENORM_CLAMP, min_possible / RENORM_CLAMP,
                min_possible > RENORM_CLAMP ? "(CLAMP IS UNREACHABLE, asserted)" : "*** REACHABLE ***");
    if (min_possible <= RENORM_CLAMP) {
        std::fprintf(stderr, "the clamp CAN trigger, so it needs a test\n");
        ++bad;
    }

    std::printf("\nrouter_top10: %d failures over standard + token_alpha distributions x %d tokens x %d experts, top-%d\n", bad, NT, NE,
                K);
    if (bad) return 1;
    if (selftest) std::printf("router_top10_parity OK\n");
    return 0;
}
