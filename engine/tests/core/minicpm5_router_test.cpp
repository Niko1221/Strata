// tests/core/minicpm5_router_test.cpp - the MiniCPM5 host router against the llama.cpp SIGMOID/top-k contract.
#include "strata/core/minicpm5_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

bool close(float a, float b, float eps = 1e-6f) { return std::fabs(a - b) <= eps; }

void reference(const std::vector<float>& logits, const std::vector<float>* bias, int n_tokens, int n_expert, int top_k,
               float scale, bool normalize, std::vector<int32_t>& ids, std::vector<float>& weights) {
    ids.assign((size_t) n_tokens * top_k, 0);
    weights.assign((size_t) n_tokens * top_k, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<int> order((size_t) n_expert);
        std::iota(order.begin(), order.end(), 0);
        const float* row = logits.data() + (size_t) t * n_expert;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const float pa = sigmoid(row[a]) + (bias ? (*bias)[(size_t) a] : 0.0f);
            const float pb = sigmoid(row[b]) + (bias ? (*bias)[(size_t) b] : 0.0f);
            if (pa != pb) return pa > pb;
            return a < b;
        });
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            ids[(size_t) t * top_k + r] = order[(size_t) r];
            sum += sigmoid(row[order[(size_t) r]]);
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int r = 0; r < top_k; ++r) {
            float w = sigmoid(row[order[(size_t) r]]);
            if (normalize) w /= denom;
            if (scale != 0.0f && scale != 1.0f) w *= scale;
            weights[(size_t) t * top_k + r] = w;
        }
    }
}

bool same(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a == b; }
bool close_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!close(a[i], b[i], 2e-6f)) return false;
    return true;
}

}  // namespace

int main() {
    std::printf("MiniCPM5 host router\n");
    const int n_expert = 160, top_k = 16;
    std::vector<float> ids_f(4, 0.0f);
    std::vector<int32_t> ids(4 * top_k), want_ids;
    std::vector<float> weights(4 * top_k), want_weights;

    // a small, exactly checkable case: equal logits take the lower indices in order
    {
        std::vector<float> logits(8, 0.0f);
        std::vector<int32_t> one(2), ref_ids;
        std::vector<float> one_w(2), ref_w;
        check(strata::core::minicpm5_router(logits.data(), nullptr, 1, 8, 2, 1.0f, true, one.data(), one_w.data()),
              "equal logits: the call succeeds");
        reference(logits, nullptr, 1, 8, 2, 1.0f, true, ref_ids, ref_w);
        check(same(one, ref_ids), "equal logits: the tie goes to the lower expert index");
        check(close_vectors(one_w, ref_w), "equal logits: the two weights are 1/2 each");
        check(close(one_w[0], 0.5f) && close(one_w[1], 0.5f), "equal logits: weights sum to one");
    }

    // selection bias decides the experts, but the weight is the unbiased sigmoid probability
    {
        std::vector<float> logits = {10.0f, 0.0f, 0.0f};
        std::vector<float> bias = {-20.0f, 5.0f, 0.0f};
        std::vector<int32_t> one(3 * 2);
        std::vector<float> one_w(3 * 2);
        check(strata::core::minicpm5_router(logits.data(), bias.data(), 1, 3, 2, 1.0f, true, one.data(), one_w.data()),
              "bias: the call succeeds");
        check(one[0] == 1 && one[1] == 2, "bias: the biased expert is not selected and 1/2 win");
        check(close(one_w[0], 0.5f) && close(one_w[1], 0.5f), "bias: weights are the unbiased p (not p + bias)");
    }

    // the scale is applied after the normalisation
    {
        std::vector<float> logits(n_expert);
        for (int e = 0; e < n_expert; ++e) logits[(size_t) e] = std::sin((float) e) * 3.0f;
        check(strata::core::minicpm5_router(logits.data(), nullptr, 1, n_expert, top_k, 3.66f, true, ids.data(),
                                            weights.data()),
              "scale: the call succeeds");
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += weights[(size_t) r];
        check(close(sum, 3.66f, 2e-5f), "scale: normalized weights sum to 3.66");
        reference(logits, nullptr, 1, n_expert, top_k, 3.66f, true, want_ids, want_weights);
        check(same(std::vector<int32_t>(ids.begin(), ids.begin() + top_k), want_ids), "scale: top-16 order matches the reference");
        check(close_vectors(std::vector<float>(weights.begin(), weights.begin() + top_k), want_weights),
              "scale: normalized top-16 weights match the reference");
    }

    // norm_w=false leaves the p values alone; scale 0 behaves as 1
    {
        std::vector<float> logits = {0.0f, 0.0f};
        std::vector<int32_t> one(2);
        std::vector<float> one_w(2);
        check(strata::core::minicpm5_router(logits.data(), nullptr, 1, 2, 1, 1.0f, false, one.data(), one_w.data()),
              "norm off: the call succeeds");
        check(one[0] == 0 && close(one_w[0], 0.5f), "norm off: one weight is p, not one");
        check(strata::core::minicpm5_router(logits.data(), nullptr, 1, 2, 1, 0.0f, true, one.data(), one_w.data()),
              "scale zero: the call succeeds");
        check(close(one_w[0], 1.0f), "scale zero behaves as one");
    }

    // the real shape, several rows, and an independent reference implementation
    {
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        std::vector<float> logits((size_t) 4 * n_expert);
        std::vector<float> bias((size_t) n_expert);
        for (float& v : logits) v = dist(rng);
        for (float& v : bias) v = dist(rng) * 0.25f;
        check(strata::core::minicpm5_router(logits.data(), bias.data(), 4, n_expert, top_k, 3.66f, true, ids.data(),
                                            weights.data()),
              "random rows: the call succeeds");
        reference(logits, &bias, 4, n_expert, top_k, 3.66f, true, want_ids, want_weights);
        check(same(ids, want_ids), "random rows: ids match the stable reference");
        check(close_vectors(weights, want_weights), "random rows: weights match the reference");
        check(strata::core::minicpm5_router(logits.data(), bias.data(), 4, n_expert, top_k, 3.66f, true, ids.data(),
                                            weights.data()),
              "random rows: the call is repeatable");
    }

    // invalid shapes fail instead of writing outside the caller's buffers
    check(!strata::core::minicpm5_router(nullptr, nullptr, 1, n_expert, top_k, 1.0f, true, ids.data(), weights.data()),
          "a null logits buffer is refused");
    check(!strata::core::minicpm5_router(ids_f.data(), nullptr, 1, 8, 0, 1.0f, true, ids.data(), weights.data()),
          "a zero top-k is refused");
    check(!strata::core::minicpm5_router(ids_f.data(), nullptr, 1, 8, 9, 1.0f, true, ids.data(), weights.data()),
          "top-k above n_expert is refused");

    std::printf(g_fail == 0 ? "ALL PASSED\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
