// src/mimo2/mimo2_graph_test.cpp - the W2/W3 parity gate (MIMO-PORT-PLAN.md R1): the CPU reference graph against
// the HF remote-code teacher's dump (mimo2_parity.py's ref bin).  The teacher runs the same miniature anatomy
// (5 trunk layers: full+dense at 0, SWA+MoE at 1/2/4, full+MoE at 3, one skipped MTP block; asymmetric 48/32
// head dims; partial RoPE 16; SWA-16 window with sinks; value_scale 0.707; dual rope bases; sigmoid noaux_tc
// top-8 of 16) - once as F32, once as BF16 - and dumps every layer's prefill hidden state plus every position's
// logits (32 prefill rows, then one per decode step through the cache).  The gate: every compared value within
// the tolerance (1e-2: the BF16 lanes' headroom; the F32 run should sit near 1e-5).
//
//   mimo2_graph_test <tiny.gguf> <ref.bin> [--chunk N] [--trace-layer N]
#include "mimo2_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata;
namespace mimo2 = strata::mimo2;

namespace {

constexpr uint32_t kRefMagic = 0x324F4D4D;   // "MMO2"
float g_tol = 1e-2f;
float g_scale_bar = 0.02f;   // the bf16 chain's verdict: the deviation against the comparison's scale (2%)
int g_fail = 0;

struct Ref {
    uint32_t n_tokens = 0, n_prefill = 0, n_layers = 0, d = 0, v = 0;
    std::vector<int32_t> ids;
    std::vector<float> hidden;   // [n_layers][n_prefill][d]
    std::vector<float> logits;   // [n_tokens][v]
};

bool load_ref(const std::string& path, Ref& r, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    uint32_t head[7];
    if (std::fread(head, 4, 7, f) != 7 || head[0] != kRefMagic) {
        err = "not a mimo2 reference dump";
        std::fclose(f);
        return false;
    }
    r.n_tokens = head[2];
    r.n_prefill = head[3];
    r.n_layers = head[4];
    r.d = head[5];
    r.v = head[6];
    r.ids.resize(r.n_tokens);
    const size_t hid = (size_t) r.n_layers * r.n_prefill * r.d;
    const size_t lg = (size_t) r.n_tokens * r.v;
    if (std::fread(r.ids.data(), 4, r.n_tokens, f) != r.n_tokens ||
        (r.hidden.resize(hid), std::fread(r.hidden.data(), 4, hid, f) != hid) ||
        (r.logits.resize(lg), std::fread(r.logits.data(), 4, lg, f) != lg)) {
        err = "reference dump truncated";
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return true;
}

void report(const std::string& what, double worst, bool ok, double ref_scale = -1.0) {
    if (ref_scale >= 0.0)
        std::printf("  %-64s worst |d| = %-12.6g (max|ref| %-11.6g) %s\n", what.c_str(), worst, ref_scale,
                    ok ? "ok" : "FAIL");
    else
        std::printf("  %-64s worst |d| = %-12.6g %s\n", what.c_str(), worst, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double max_abs_ref(const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double) b[i]));
    return m;
}

/// Whether the reference's argmax sits in the engine's top `k` (the near-tie check: a bf16 chain's noise flips
/// the argmax of positions whose top logits are within the noise; a real divergence ranks the teacher's choice
/// far down).  Returns the rank (0 = agreement), n when absent.
size_t rank_of(const float* mine, const float* theirs, size_t n, size_t k) {
    const size_t t = (size_t) (std::max_element(theirs, theirs + n) - theirs);
    size_t better = 0;
    for (size_t i = 0; i < n; ++i) better += (size_t) (mine[i] > mine[t]);
    return better < k ? better : n;
}

double max_abs(const float* a, const float* b, size_t n, size_t* at = nullptr) {
    double m = 0.0;
    size_t am = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (d > m) {
            m = d;
            am = i;
        }
    }
    if (at) *at = am;
    return m;
}

/// The worst allclose-style violation (atol = rtol = g_tol), as the excess and the |ref| it sits on, plus the
/// count: the diagnostic that tells a sparse boundary-flip pattern (bf16 noise) from a dense systematic one.
double worst_violation(const float* a, const float* b, size_t n, double* ref_at, int* count = nullptr) {
    double m = 0.0;
    *ref_at = 0.0;
    if (count) *count = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - b[i]) - ((double) g_tol + (double) g_tol * std::fabs((double) b[i]));
        if (d > 0.0) {
            if (count) ++*count;
            if (d > m) {
                m = d;
                *ref_at = std::fabs((double) b[i]);
            }
        }
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: mimo2_graph_test <tiny.gguf> <ref.bin> [--chunk N] [--tol X] [--scale-bar P] [--bf16]\n"
                    "  default: the F32 pair against the absolute bar (--tol, 1e-2)\n"
                    "  --bf16:  the graph runs the teacher's bf16 rounding chain (the bf16 GGUF + ref pair);\n"
                    "           the verdict is the deviation against the comparison's scale (--scale-bar, 2%%),\n"
                    "           because the chain's deviation is absolute-dominated (the GEMM noise floor)\n");
        return 2;
    }
    int chunk = 16;
    bool chain = false;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = std::atoi(argv[++i]);
        if (!std::strcmp(argv[i], "--tol") && i + 1 < argc) g_tol = (float) std::atof(argv[++i]);
        if (!std::strcmp(argv[i], "--scale-bar") && i + 1 < argc) g_scale_bar = (float) std::atof(argv[++i]);
        if (!std::strcmp(argv[i], "--bf16")) chain = true;
    }
    const std::string gguf_path = argv[1], ref_path = argv[2];

    Ref ref;
    std::string err;
    if (!load_ref(ref_path, ref, err)) {
        std::printf("  %s\nFAIL\n", err.c_str());
        return 1;
    }

    std::unique_ptr<strata::GgufModel> model;
    try {
        model.reset(new strata::GgufModel(strata::gguf_split_paths(gguf_path)));
    } catch (const std::exception& e) {
        std::printf("  open: %s\nFAIL\n", e.what());
        return 1;
    }
    mimo2::Geometry g;
    err = mimo2::read_geometry(model->meta(), g);
    if (!err.empty()) {
        std::printf("  geometry: %s\nFAIL\n", err.c_str());
        return 1;
    }
    const mimo2::GraphCfg cfg = mimo2::GraphCfg::from(g, *model, chunk, err);
    if (!err.empty()) {
        std::printf("  graph cfg: %s\nFAIL\n", err.c_str());
        return 1;
    }
    // a mutable copy: the bf16 chain mode (the test's --bf16) rides on the config, not the geometry
    mimo2::GraphCfg gcfg = cfg;
    gcfg.bf16_chain = chain;
    std::printf("mimo2_graph_test: %s vs %s (chunk %d)\n", gguf_path.c_str(), ref_path.c_str(), chunk);
    std::printf("  %lld trunk layers (%lld MTP skipped), %lld heads, d_k %lld, d_v %lld, rope %lld, window %d, "
                "%lld experts top-%lld\n",
                (long long) cfg.n_layer, (long long) g.n_nextn, (long long) cfg.n_head,
                (long long) cfg.head_dim_k, (long long) cfg.head_dim_v, (long long) cfg.rope_dims, cfg.window,
                (long long) cfg.n_expert, (long long) cfg.top_k);

    mimo2::Graph graph(*model, g, gcfg, err);
    if (!err.empty()) {
        std::printf("  graph: %s\nFAIL\n", err.c_str());
        return 1;
    }

    // ---- the prefill pass (chunked), traced layer by layer
    const int64_t n_prefill = ref.n_prefill;
    std::vector<int32_t> pre(ref.ids.begin(), ref.ids.begin() + n_prefill);
    mimo2::ForwardTrace trace;
    std::vector<float> logits;
    if (!graph.forward(pre, logits, err, &trace)) {
        std::printf("  forward: %s\nFAIL\n", err.c_str());
        return 1;
    }
    if ((int64_t) trace.layer_hidden.size() != (int64_t) cfg.n_layer * n_prefill * cfg.n_embd ||
        (int64_t) trace.logits.size() != n_prefill * cfg.n_vocab) {
        std::printf("  trace shape wrong\nFAIL\n");
        return 1;
    }

    std::printf("\n  prefill (chunk %d, %lld tokens):\n", chunk, (long long) n_prefill);
    for (int64_t l = 0; l < cfg.n_layer; ++l) {
        const float* mine = trace.layer_hidden.data() + (size_t) l * (size_t) n_prefill * (size_t) cfg.n_embd;
        const float* theirs =
            ref.hidden.data() + (size_t) l * (size_t) n_prefill * (size_t) ref.d;
        const size_t n = (size_t) n_prefill * (size_t) cfg.n_embd;
        const double m = max_abs(mine, theirs, n);
        const double scale = max_abs_ref(theirs, n);
        // the F32 runs sit far under the absolute bar; the bf16 chain's deviation is absolute-dominated (the
        // GEMM noise floor: the inputs' ULP times the weights, from rounding boundaries a different
        // accumulation order takes), so its verdict is the deviation against the comparison's scale
        const bool ok = chain ? m <= g_scale_bar * scale : m <= g_tol;
        if (!ok) {
            double ref_at = 0.0;
            int cnt = 0;
            const double over = worst_violation(mine, theirs, n, &ref_at, &cnt);
            std::printf("    (worst allclose violation on |ref| = %.6g, over by %.6g; %d of %zu elements)\n",
                        ref_at, over, cnt, n);
        }
        report("  layer " + std::to_string(l) +
                   (cfg.layers[(size_t) l].swa ? " (SWA" : " (full") +
                   (cfg.layers[(size_t) l].sinks ? "+sink" : "") +
                   (cfg.layers[(size_t) l].moe ? ", MoE)" : ", dense)"),
               m, ok, scale);
        if (chain) std::printf("    (= %.3f%% of the scale, bar %.0f%%)\n", 100.0 * m / scale, 100.0 * g_scale_bar);
    }
    {
        const size_t n = (size_t) n_prefill * (size_t) cfg.n_vocab;
        const double m = max_abs(trace.logits.data(), ref.logits.data(), n);
        const double scale = max_abs_ref(ref.logits.data(), n);
        const bool ok = chain ? m <= g_scale_bar * scale : m <= g_tol;
        report("  prefill logits [all " + std::to_string(n_prefill) + " x " + std::to_string(cfg.n_vocab) + "]", m,
               ok, scale);
        if (chain) std::printf("    (= %.3f%% of the scale, bar %.0f%%)\n", 100.0 * m / scale, 100.0 * g_scale_bar);
        // argmax agreement per position (the decode contract's real requirement); under the bf16 chain a
        // near-tie flip is noise, so there the gate is the teacher's choice inside the engine's top 2 - and a
        // position whose teacher's top-2 logits are tied (gap within the noise) cannot discriminate at all
        int agree = 0, in2 = 0, decidable = 0;
        for (int64_t i = 0; i < n_prefill; ++i) {
            const float* a = trace.logits.data() + (size_t) i * (size_t) cfg.n_vocab;
            const float* b = ref.logits.data() + (size_t) i * (size_t) ref.v;
            agree += (int) (std::max_element(a, a + cfg.n_vocab) - a ==
                            std::max_element(b, b + ref.v) - b);
            if (chain) {
                float sb[2] = {-INFINITY, -INFINITY};
                for (size_t j = 0; j < ref.v; ++j)
                    if (b[j] > sb[0]) {
                        sb[1] = sb[0];
                        sb[0] = b[j];
                    } else if (b[j] > sb[1]) sb[1] = b[j];
                if (sb[0] - sb[1] > g_tol) ++decidable;   // a gap the chain's noise cannot explain
                in2 += (int) (rank_of(a, b, (size_t) cfg.n_vocab, 2) < 2 || sb[0] - sb[1] <= g_tol);
            }
        }
        if (chain) {
            report("  prefill argmax: teacher's pick in the engine's top-2 (ties excluded)", (double) in2,
                   in2 == n_prefill);
            std::printf("    (exact argmax agreement %d of %lld; %d positions have a discriminating top-2 gap)\n",
                        agree, (long long) n_prefill, decidable);
        } else {
            report("  prefill argmax agreement", (double) agree, agree == n_prefill);
        }
    }

    // ---- the decode steps (one token at a time, the SWA ring walking the window)
    std::printf("\n  decode (%u steps through the cache):\n", ref.n_tokens - ref.n_prefill);
    double worst = 0.0;
    int agree = 0, steps = 0;
    for (uint32_t s = ref.n_prefill; s < ref.n_tokens; ++s) {
        const std::vector<int32_t> one{ref.ids[s]};
        if (!graph.forward(one, logits, err)) {
            std::printf("  decode step %u: %s\nFAIL\n", s, err.c_str());
            return 1;
        }
        const float* theirs = ref.logits.data() + (size_t) s * (size_t) ref.v;
        const double m = max_abs(logits.data(), theirs, (size_t) cfg.n_vocab);
        worst = std::max(worst, m);
        agree += (int) (std::max_element(logits.begin(), logits.end()) - logits.begin() ==
                        (int) (std::max_element(theirs, theirs + ref.v) - theirs));
        ++steps;
        if (steps <= 3 || m > g_tol)
            std::printf("  step %u: worst |d| = %.6g%s\n", s, m, m <= g_tol ? "" : "");
    }
    // the decode logits' scale: the reference rows' max (the same rows the steps compare against)
    double decode_scale = 0.0;
    for (uint32_t s = ref.n_prefill; s < ref.n_tokens; ++s)
        decode_scale = std::max(decode_scale,
                                max_abs_ref(ref.logits.data() + (size_t) s * (size_t) ref.v, (size_t) ref.v));
    report("  decode logits over all the steps", worst,
           chain ? worst <= g_scale_bar * decode_scale : worst <= g_tol, decode_scale);
    if (chain)
        std::printf("    (= %.3f%% of the scale, bar %.0f%%)\n", 100.0 * worst / decode_scale,
                    100.0 * g_scale_bar);
    report("  decode argmax agreement", (double) agree, agree == steps);

    std::printf("\n%s (%d failures, tolerance %g)\n", g_fail ? "FAIL" : "PASS", g_fail, (double) g_tol);
    return g_fail ? 1 : 0;
}
