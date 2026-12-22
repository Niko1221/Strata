// engine/tests/xing4_gguf/mla_test.cpp - Xing4.0's MLA attention on the host: q/kv LoRA projections, the
// interleaved rope on the 64-wide tail, causal softmax over the full 192-wide q/k, and o_proj.  The golden is
// the real HuggingFace `Xing4_0Attention` on a tiny config (values generated 2026-12-17, also checked by
// verify_hf_reference.py).
#include "strata/xing4_gguf/mla.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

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
    using strata::xing4_0::mla_attention;
    using strata::xing4_0::mla_workspace_floats;
    using strata::xing4_0::MlaShape;

    // 3 tokens, 4-wide hidden, 2 heads, q_lora/kv_lora 2, qk 2+2, value 2.
    MlaShape shape;
    shape.n_tok = 3;
    shape.n_embd = 4;
    shape.n_head = 2;
    shape.q_lora = 2;
    shape.kv_lora = 2;
    shape.qk_nope = 2;
    shape.qk_rope = 2;
    shape.v_head = 2;
    shape.rms_eps = 1.0e-6f;
    shape.scale = 0.5f;  // (qk_nope + qk_rope)^-0.5, no YaRN mscale in this tiny config

    const float x[] = {0.5f, -0.25f, 0.75f, -0.5f, -1.0f, 0.125f, 0.375f, 0.25f, 0.25f, 0.5f, -0.75f, 1.0f};
    const float cos[] = {0.995004177f, 0.921060979f, 0.764842212f};
    const float sin[] = {0.099833414f, 0.389418334f, 0.644217670f};
    const float qa_w[] = {-0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f};
    const float qa_n[] = {0.8f, 1.1f};
    const float qb_w[] = {-0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f,
                          0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f, 0.2f};
    const float kva_w[] = {0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f,
                           0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f};
    const float kva_n[] = {1.2f, 0.7f};
    const float kvb_w[] = {-0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f,
                           0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f};
    const float o_w[] = {0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f,
                         -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f};
    const float hf_out[] = {-0.144369304f, 0.295030892f, 1.298974752f, 1.738374949f,
                            -0.169483423f, 0.018141642f, 0.709025145f, 0.896650255f,
                            -0.100358807f, -0.195506111f, -0.213072166f, -0.308219492f};

    const long long need = mla_workspace_floats(shape);
    check(need > 0, "a valid MLA shape reports a workspace");
    std::vector<float> ws((size_t) need);
    float out[12];
    const bool ok = mla_attention(x, cos, sin, qa_w, qa_n, qb_w, kva_w, kva_n, kvb_w, o_w, shape, out, ws.data());
    check(ok, "the MLA forward runs");
    bool golden_ok = ok;
    for (int i = 0; i < 12; ++i) golden_ok = golden_ok && close_to(out[i], hf_out[i], 2e-5);
    check(golden_ok, "the output matches the HuggingFace Xing4_0Attention module (3 rows x 4 units)");

    // Causal: token 2's input cannot reach tokens 0 and 1, and does change token 2.
    {
        float x2[12];
        for (int i = 0; i < 12; ++i) x2[i] = x[i];
        x2[8] += 1.0f;
        float out2[12];
        const bool ok2 = mla_attention(x2, cos, sin, qa_w, qa_n, qb_w, kva_w, kva_n, kvb_w, o_w, shape, out2, ws.data());
        bool early = ok2;
        for (int i = 0; i < 8; ++i) early = early && std::fabs(out2[i] - out[i]) < 1e-6;
        bool late = false;
        for (int i = 8; i < 12; ++i) late = late || std::fabs(out2[i] - out[i]) > 1e-5;
        check(early, "changing the last token leaves the earlier rows untouched (causal mask)");
        check(late, "changing the last token does change the last row");
    }

    // An odd rope tail is refused, and the workspace query says 0.
    {
        MlaShape bad = shape;
        bad.qk_rope = 3;
        check(mla_workspace_floats(bad) == 0, "an odd qk_rope width is refused");
        float sink[12];
        check(!mla_attention(x, cos, sin, qa_w, qa_n, qb_w, kva_w, kva_n, kvb_w, o_w, bad, sink, ws.data()),
              "the forward refuses the same bad shape");
    }

    std::printf("xing4 mla: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
