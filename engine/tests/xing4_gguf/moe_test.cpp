// engine/tests/xing4_gguf/moe_test.cpp - Xing4.0's standard MoE on the host: routed SwiGLU experts summed by
// the router's weights, plus the shared expert reading the original residual.  The multi-row case is held
// against the real HuggingFace `Xing4_0MoE` (values generated 2026-12-17, also checked by
// verify_hf_reference.py).
#include "strata/xing4_gguf/moe.hpp"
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

float silu(float v) { return v / (1.0f + std::exp(-v)); }

}  // namespace

int main() {
    using strata::xing4_0::router_topk_sigmoid;
    using strata::xing4_0::standard_moe;

    // One expert, one unit: out = silu(1) * 1.  This also exercises n_shared_ff == 0 with null shared buffers.
    {
        const float x[] = {1.0f}, gate[] = {1.0f}, up[] = {1.0f}, down[] = {1.0f};
        const int32_t ids[] = {0};
        const float w[] = {1.0f};
        float out[1], scratch[1];
        const bool ok = standard_moe(x, gate, up, down, nullptr, nullptr, nullptr, ids, w,
                                     1, 1, 1, 1, 1, 0, out, scratch);
        check(ok && close_to(out[0], silu(1.0f), 1e-7), "one 1-wide expert: out = silu(1)");
    }

    // The shared expert's contribution is additive: routed silu(1) + shared silu(1).
    {
        const float x[] = {1.0f}, gate[] = {1.0f}, up[] = {1.0f}, down[] = {1.0f};
        const float sg[] = {1.0f}, su[] = {1.0f}, sd[] = {1.0f};
        const int32_t ids[] = {0};
        const float w[] = {1.0f};
        float out[1], scratch[1];
        const bool ok = standard_moe(x, gate, up, down, sg, su, sd, ids, w,
                                     1, 1, 1, 1, 1, 1, out, scratch);
        check(ok && close_to(out[0], 2.0 * silu(1.0f), 1e-7), "shared expert adds silu(1) to the routed silu(1)");
    }

    // Two experts, weights 0.25 / 0.75: out = 0.25*silu(1) + 0.75*silu(2).
    {
        const float x[] = {1.0f};
        const float gate[] = {1.0f, 2.0f}, up[] = {1.0f, 1.0f}, down[] = {1.0f, 1.0f};
        const int32_t ids[] = {0, 1};
        const float w[] = {0.25f, 0.75f};
        float out[1], scratch[1];
        const bool ok = standard_moe(x, gate, up, down, nullptr, nullptr, nullptr, ids, w,
                                     1, 1, 1, 2, 2, 0, out, scratch);
        check(ok && close_to(out[0], 0.25 * silu(1.0f) + 0.75 * silu(2.0f), 1e-7),
              "two experts sum with their own ids and weights");
    }

    // A weight of 0.5 halves the routed output.
    {
        const float x[] = {1.0f}, gate[] = {1.0f}, up[] = {1.0f}, down[] = {1.0f};
        const int32_t ids[] = {0};
        const float w[] = {0.5f};
        float out[1], scratch[1];
        standard_moe(x, gate, up, down, nullptr, nullptr, nullptr, ids, w, 1, 1, 1, 1, 1, 0, out, scratch);
        check(close_to(out[0], 0.5 * silu(1.0f), 1e-7), "the routed weight multiplies the expert output");
    }

    // A bad id is refused instead of read out of bounds.
    {
        const float x[] = {1.0f}, gate[] = {1.0f}, up[] = {1.0f}, down[] = {1.0f};
        const int32_t ids[] = {3};
        const float w[] = {1.0f};
        float out[1], scratch[1];
        check(!standard_moe(x, gate, up, down, nullptr, nullptr, nullptr, ids, w, 1, 1, 1, 1, 1, 0, out, scratch),
              "an expert id above n_expert is refused");
    }

    // ---------------- HuggingFace golden: 2 tokens, n_embd 3, 3 experts with top-2, shared width 2.
    {
        const int n_tok = 2, n_embd = 3, n_ff = 2, n_expert = 3, top_k = 2, n_shared_ff = 2;
        const float x[] = {0.5f, -0.25f, 0.75f, -1.0f, 0.125f, 0.375f};
        const float router_w[] = {-0.6f, 0.5f, 0.3f, 0.1f, -0.1f, -0.3f, -0.5f, 0.6f, 0.4f};
        const float router_b[] = {-0.4f, 0.1f, -0.3f};
        const float gate[] = {-0.375f, 0.125f, -0.25f, 0.25f, -0.125f, 0.375f, 0.0f, -0.375f, 0.125f,
                              -0.25f, 0.25f, -0.125f, 0.375f, 0.0f, -0.375f, 0.125f, -0.25f, 0.25f};
        const float up[] = {0.4f, 0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f, -0.1f,
                            0.4f, 0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f, -0.1f};
        const float down[] = {-0.5f, 0.6f, 0.4f, 0.2f, 0.0f, -0.2f, -0.4f, -0.6f, 0.5f,
                              0.3f, 0.1f, -0.1f, -0.3f, -0.5f, 0.6f, 0.4f, 0.2f, 0.0f};
        const float sg[] = {0.0f, -0.375f, 0.125f, -0.25f, 0.25f, -0.125f};
        const float su[] = {-0.3f, 0.2f, -0.2f, 0.3f, -0.1f, 0.4f};
        const float sd[] = {0.5f, 0.3f, 0.1f, -0.1f, -0.3f, -0.5f};
        const int32_t hf_ids[] = {1, 2, 1, 2};
        const float hf_w[] = {0.986720621585846f, 1.0132794380187988f, 0.7944687008857727f, 1.205531358718872f};
        const float hf_out[] = {-0.005633513f, -0.032660678f, 0.033283889f, 0.027220361f, -0.009231974f, 0.019255165f};

        float logits[n_tok * n_expert];
        for (int t = 0; t < n_tok; ++t)
            for (int e = 0; e < n_expert; ++e) {
                float v = 0.0f;
                for (int d = 0; d < n_embd; ++d) v += router_w[e * n_embd + d] * x[t * n_embd + d];
                logits[t * n_expert + e] = v;
            }
        int32_t ids[n_tok * top_k];
        float weights[n_tok * top_k];
        const bool routed = router_topk_sigmoid(logits, router_b, n_expert, top_k, n_tok, 2.0f, ids, weights);
        check(routed, "the golden's router runs");
        bool ids_ok = true, w_ok = true;
        for (int i = 0; i < n_tok * top_k; ++i) {
            ids_ok = ids_ok && ids[i] == hf_ids[i];
            w_ok = w_ok && close_to(weights[i], hf_w[i], 2e-6);
        }
        check(ids_ok, "router ids match HuggingFace (row 0: 1, 2; row 1: 1, 2)");
        check(w_ok, "router weights match HuggingFace (normalised, x2)");

        float out[n_tok * n_embd], scratch[n_ff > n_shared_ff ? n_ff : n_shared_ff];
        const bool ok = standard_moe(x, gate, up, down, sg, su, sd, ids, weights, n_tok, n_embd, n_ff, n_expert,
                                     top_k, n_shared_ff, out, scratch);
        bool out_ok = ok;
        for (int i = 0; i < n_tok * n_embd; ++i) out_ok = out_ok && close_to(out[i], hf_out[i], 2e-5);
        check(out_ok, "the MoE output matches the HuggingFace module (2 rows x 3 units)");
    }

    std::printf("xing4 moe: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
