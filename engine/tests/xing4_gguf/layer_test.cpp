// engine/tests/xing4_gguf/layer_test.cpp - Xing4.0's decoder layer on the host: mHC around MLA, then mHC
// around the dense MLP (layer 0) or the standard MoE (layer 2+).  The goldens were generated from the real
// HuggingFace `Xing4_0DecoderLayer` on a tiny config (2026-12-17); the component-level cross-checks live in
// verify_hf_reference.py.
#include "strata/xing4_gguf/layer.hpp"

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
    using strata::xing4_0::layer_forward;
    using strata::xing4_0::layer_router_slots;
    using strata::xing4_0::layer_workspace_floats;
    using strata::xing4_0::LayerShape;
    using strata::xing4_0::LayerWeights;
    using strata::xing4_0::MlaShape;

    LayerShape shape;
    shape.n_tok = 3;
    shape.n_embd = 4;
    shape.hc = 2;
    shape.rms_eps = 1.0e-6f;
    shape.sinkhorn_iters = 3;
    shape.hc_eps = 1.0e-6f;
    shape.n_ff = 3;
    shape.n_expert = 0;
    shape.top_k = 0;
    shape.n_shared_ff = 0;
    shape.routed_scale = 2.0f;
    shape.mla.n_tok = 3;
    shape.mla.n_embd = 4;
    shape.mla.n_head = 2;
    shape.mla.q_lora = 2;
    shape.mla.kv_lora = 2;
    shape.mla.qk_nope = 2;
    shape.mla.qk_rope = 2;
    shape.mla.v_head = 2;
    shape.mla.rms_eps = 1.0e-6f;
    shape.mla.scale = 0.5f;

    const float x[] = {0.5f, -0.25f, 0.75f, -0.5f, -0.2f, 0.4f, -0.6f, 0.1f,
                       -1.0f, 0.125f, 0.375f, 0.25f, 0.3f, -0.5f, 0.2f, 0.6f,
                       0.25f, 0.5f, -0.75f, 1.0f, -0.4f, 0.1f, 0.5f, -0.3f};
    const float cos[] = {0.995004177f, 0.921060979f, 0.764842212f};
    const float sin[] = {0.099833414f, 0.389418334f, 0.644217670f};
    const float aw[] = {-0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f};
    const float an[] = {0.8f, 1.1f};
    const float qbw[] = {-0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f,
                         0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f};
    const float kaw[] = {-0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f,
                         0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f};
    const float kan[] = {1.2f, 0.7f};
    const float kbw[] = {0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f,
                         -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f};
    const float ow[] = {0.6f, 0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f,
                        0.0f, -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f};
    const float afn[] = {0.5f, 0.0f, -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f,
                         -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f, 0.3f, -0.2f,
                         -0.7f, 0.5f, 0.0f, -0.5f, 0.7f, 0.2f, -0.3f, -0.8f,
                         0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f, 0.3f,
                         -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f, 0.2f, -0.3f,
                         -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f,
                         0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f, 0.2f,
                         -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f};
    const float abase[] = {0.4f, 0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f};
    const float ascale[] = {0.7f, 1.3f, 0.9f};
    const float innorm[] = {0.9f, 1.0f, 1.1f, 0.8f};
    const float ffn[] = {0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f,
                         0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f,
                         -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f,
                         0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f,
                         0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f,
                         -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f,
                         0.6f, 0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f,
                         0.0f, -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f};
    const float fbase[] = {-0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f, -0.1f, 0.4f};
    const float fscale[] = {1.1f, 0.6f, 1.2f};
    const float postnorm[] = {1.0f, 0.85f, 1.15f, 0.95f};
    const float mg[] = {-0.6f, 0.6f, 0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f, 0.5f, 0.0f, -0.5f, 0.7f};
    const float mu[] = {-0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f, 0.8f, 0.3f, -0.2f, -0.7f};
    const float md[] = {0.0f, -0.5f, 0.7f, 0.2f, -0.3f, -0.8f, 0.4f, -0.1f, -0.6f, 0.6f, 0.1f, -0.4f};
    const float dense_hf_out[] = {-0.604123950f, 0.500585735f, -0.218476221f, 0.144064307f,
                                  -0.635464668f, 0.307325065f, 0.345884323f, -0.323507190f,
                                  -0.920823574f, 0.007580318f, -0.834914565f, -0.473213911f,
                                  -0.289510190f, -0.353307635f, -1.048702836f, -0.325930685f,
                                  0.072079554f, 0.657722533f, -3.100501776f, -1.657345414f,
                                  -0.290681124f, -0.177266955f, -0.965882242f, -0.762758970f};

    LayerWeights w;
    w.attn_hc_fn = afn;
    w.attn_hc_base = abase;
    w.attn_hc_scale = ascale;
    w.attn_norm = innorm;
    w.q_a_weight = aw;
    w.q_a_norm = an;
    w.q_b_weight = qbw;
    w.kv_a_weight = kaw;
    w.kv_a_norm = kan;
    w.kv_b_weight = kbw;
    w.o_weight = ow;
    w.ffn_hc_fn = ffn;
    w.ffn_hc_base = fbase;
    w.ffn_hc_scale = fscale;
    w.ffn_norm = postnorm;
    w.dense_gate = mg;
    w.dense_up = mu;
    w.dense_down = md;

    std::vector<float> ws((size_t) layer_workspace_floats(shape));
    float out[24];
    const bool ok = layer_forward(x, cos, sin, w, shape, out, ws.data(), nullptr, nullptr);
    check(ok, "the dense decoder layer runs (mHC -> MLA -> mHC -> dense MLP -> mHC)");
    bool dense_ok = ok;
    for (int i = 0; i < 24; ++i) dense_ok = dense_ok && close_to(out[i], dense_hf_out[i], 2e-5);
    if (!dense_ok)
        for (int i = 0; i < 24; ++i) std::printf("    dense[%2d] got %.9f want %.9f\n", i, out[i], dense_hf_out[i]);
    check(dense_ok, "the dense layer output matches the HuggingFace Xing4_0DecoderLayer");

    // Causal: token 2's streams cannot reach the earlier rows.
    {
        float x2[24];
        for (int i = 0; i < 24; ++i) x2[i] = x[i];
        x2[16] += 1.0f;
        float out2[24];
        const bool ok2 = layer_forward(x2, cos, sin, w, shape, out2, ws.data(), nullptr, nullptr);
        bool early = ok2;
        for (int i = 0; i < 16; ++i) early = early && std::fabs(out2[i] - out[i]) < 1e-5;
        bool late = false;
        for (int i = 16; i < 24; ++i) late = late || std::fabs(out2[i] - out[i]) > 1e-4;
        check(early && late, "the layer is causal: only the last token's rows move");
    }

    // ---------------- the MoE layer (layer 2+): same mHC/norm/MLA weights, router + 3 experts (top-2) + shared.
    {
        const float rw[] = {-0.3f, -0.5f, 0.6f, 0.4f, 0.2f, 0.0f, -0.2f, -0.4f, -0.6f, 0.5f, 0.3f, 0.1f};
        const float rb[] = {0.0f, -0.4f, 0.1f};
        const float eg[] = {0.125f, -0.25f, 0.25f, -0.125f, 0.375f, 0.0f, -0.375f, 0.125f,
                            -0.25f, 0.25f, -0.125f, 0.375f, 0.0f, -0.375f, 0.125f, -0.25f,
                            0.25f, -0.125f, 0.375f, 0.0f, -0.375f, 0.125f, -0.25f, 0.25f};
        const float eu[] = {0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f, -0.1f,
                            0.4f, 0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f,
                            -0.1f, 0.4f, 0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f};
        const float ed[] = {-0.4f, -0.6f, 0.5f, 0.3f, 0.1f, -0.1f, -0.3f, -0.5f,
                            0.6f, 0.4f, 0.2f, 0.0f, -0.2f, -0.4f, -0.6f, 0.5f,
                            0.3f, 0.1f, -0.1f, -0.3f, -0.5f, 0.6f, 0.4f, 0.2f};
        const float sg[] = {0.375f, 0.0f, -0.375f, 0.125f, -0.25f, 0.25f, -0.125f, 0.375f};
        const float su[] = {0.0f, -0.4f, 0.1f, -0.3f, 0.2f, -0.2f, 0.3f, -0.1f};
        const float sd[] = {0.1f, -0.1f, -0.3f, -0.5f, 0.6f, 0.4f, 0.2f, 0.0f};
        const float moe_hf_out[] = {-0.165263593f, 0.395588398f, -0.583284378f, -0.135640204f,
                                    0.089431062f, 0.133893773f, -0.256694227f, -0.785514295f,
                                    -1.125365019f, 0.178153068f, -0.926925480f, -0.500337660f,
                                    -0.477913141f, -0.196193188f, -1.133454084f, -0.350914329f,
                                    0.171704397f, 1.388641119f, -2.723458767f, -1.362327099f,
                                    -0.178071588f, 0.648916483f, -0.539696932f, -0.429289162f};

        LayerShape ms = shape;
        ms.n_ff = 2;
        ms.n_expert = 3;
        ms.top_k = 2;
        ms.n_shared_ff = 2;
        LayerWeights mw = w;
        mw.dense_gate = mw.dense_up = mw.dense_down = nullptr;
        mw.router_weight = rw;
        mw.router_bias = rb;
        mw.expert_gate = eg;
        mw.expert_up = eu;
        mw.expert_down = ed;
        mw.shared_gate = sg;
        mw.shared_up = su;
        mw.shared_down = sd;

        const long long slots = layer_router_slots(ms);
        check(slots == 6, "the MoE layer asks for n_tok x top_k router slots");
        std::vector<int32_t> ids((size_t) slots);
        std::vector<float> tw((size_t) slots);
        std::vector<float> mws((size_t) layer_workspace_floats(ms));
        float mout[24];
        const bool mok = layer_forward(x, cos, sin, mw, ms, mout, mws.data(), ids.data(), tw.data());
        check(mok, "the MoE decoder layer runs (mHC -> MLA -> mHC -> MoE -> mHC)");
        bool moe_ok = mok;
        for (int i = 0; i < 24; ++i) moe_ok = moe_ok && close_to(mout[i], moe_hf_out[i], 2e-5);
        if (!moe_ok)
            for (int i = 0; i < 24; ++i) std::printf("    moe[%2d] got %.9f want %.9f\n", i, mout[i], moe_hf_out[i]);
        check(moe_ok, "the MoE layer output matches the HuggingFace Xing4_0DecoderLayer");
    }

    // A mismatched MLA shape is refused.
    {
        LayerShape bad = shape;
        bad.mla.n_tok = 2;
        check(layer_workspace_floats(bad) == 0, "an MLA shape whose n_tok differs from the layer is refused");
    }

    std::printf("xing4 layer: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
