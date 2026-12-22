// engine/tests/xing4_gguf/router_test.cpp - Xing4.0's top-4 sigmoid router on the host: unbiased weights,
// bias only ranks, ties keep the lower expert index, and the k range the CUDA kernel now accepts.
#include "strata/xing4_gguf/router.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    std::printf("  %-84s %s\n", label.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool close_to(double got, double want, double tol) {
    return std::fabs(got - want) <= tol * (1.0 + std::fabs(want));
}

}  // namespace

int main() {
    const int n_expert = 8, k = 4;
    const float logits[] = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 2.0f, 0.75f, -1.0f};
    const float bias[] = {0.0f, 0.0f, 0.05f, -0.1f, 0.2f, 0.0f, -0.05f, 0.1f};
    const int32_t want_ids[] = {5, 3, 0, 2};
    const double want_w[] = {0.5527628660202026, 0.5978081226348877, 0.4587913453578949, 0.3906375765800476};
    int32_t ids[4];
    float w[4];
    bool ok = strata::xing4_0::router_topk_sigmoid(logits, bias, n_expert, k, 1, 2.0f, ids, w);
    check(ok, "top-4 over 8 experts runs");
    bool ids_ok = true, w_ok = true;
    for (int r = 0; r < k; ++r) {
        ids_ok = ids_ok && ids[r] == want_ids[r];
        w_ok = w_ok && close_to(w[r], want_w[r], 2e-6);
    }
    check(ids_ok, "ids are best first: 5, 3, 0, 2 (bias only reorders the rank)");
    check(w_ok, "weights are the unbiased sigmoid, normalised and scaled by 2");

    // An exact tie keeps the lower expert index.
    {
        const float tie[] = {1.0f, 1.0f, 0.5f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f};
        int32_t ti[2];
        float tw[2];
        strata::xing4_0::router_topk_sigmoid(tie, nullptr, n_expert, 2, 1, 1.0f, ti, tw);
        check(ti[0] == 0 && ti[1] == 1, "an exact tie goes to the lower expert index");
        check(close_to(tw[0], 0.5, 1e-6) && close_to(tw[1], 0.5, 1e-6), "tied probabilities split the weight evenly");
    }

    // The bias can select a low-probability expert; the weight must still be the unbiased p.
    {
        const float biased[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f};
        const float flip[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f};   // expert 7 wins on rank
        int32_t fi[2];
        float fw[2];
        strata::xing4_0::router_topk_sigmoid(biased, flip, n_expert, 2, 1, 1.0f, fi, fw);
        const double p7 = 1.0 / (1.0 + std::exp(2.0));
        check(fi[0] == 7, "a large bias can lift a low-probability expert into the top-k");
        check(close_to(fw[0], p7 / (p7 + 0.5), 2e-6), "its weight is the unbiased sigmoid, not rank or bias");
    }

    // scale 0 behaves as 1 (the engine's documented default).
    {
        int32_t zi[1];
        float zw[1];
        strata::xing4_0::router_topk_sigmoid(logits, nullptr, n_expert, 1, 1, 0.0f, zi, zw);
        check(close_to(zw[0], 1.0, 1e-6) && zi[0] == 3, "scale 0 behaves as 1 (single expert weight 1)");
    }

    check(strata::xing4_0::router_topk_sigmoid_supported(64, 4), "top-4 over 64 experts is supported");
    check(strata::xing4_0::router_topk_sigmoid_supported(4096, 16), "top-16 at the expert cap is still supported");
    check(!strata::xing4_0::router_topk_sigmoid_supported(64, 0), "k=0 is refused");
    check(!strata::xing4_0::router_topk_sigmoid_supported(64, 17), "k=17 is refused (shared-memory cap 16)");
    check(!strata::xing4_0::router_topk_sigmoid_supported(3, 4), "k greater than the expert count is refused");

    std::printf("xing4 router: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
