// tests/ling32/ling32_forward_test.cu - the engine's layers and full forward pass against the float64 NumPy reference (ling32_pyref.py ref).
// Usage: ling32_forward_test FILE.strata REFDIR ID,ID,... [--q8]
//   REFDIR holds embed / x_in_<il> / x_out_<il> / route_* / logits / pred_k*_<il> of the reference run on the SAME token ids.
//   default: float activations (the accuracy reference path of the engine, expect ~1e-5); --q8: the engine's native Q8_1 activation path.
// Checks: every layer type alone from the reference's own inputs (prefill batch), the same token by token (decode: KDA state + MLA cache carry)
// and in batches of 3 (verify), routing identity, the logits, checkpoint / restore, and the lookahead lists.
#include "ling32_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::ling32;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-118s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
template <class T> std::vector<T> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<T> v;
    if (!f) return v;
    f.seekg(0, std::ios::end);
    v.resize(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return v;
}
// max |a - b| / rms(b)
double rel_err(const float* a, const float* b, size_t n) {
    double m = 0, ss = 0;
    for (size_t i = 0; i < n; ++i) { m = std::fmax(m, std::fabs(double(a[i]) - b[i])); ss += double(b[i]) * b[i]; }
    return m / (std::sqrt(ss / n) + 1e-12);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: ling32_forward_test FILE REFDIR IDS [--q8]\n"); return 2; }
    const std::string dir = argv[2];
    std::vector<int> ids;
    {
        std::stringstream ss(argv[3]);
        std::string t;
        while (std::getline(ss, t, ',')) ids.push_back(std::atoi(t.c_str()));
    }
    bool q8 = false, tc = false, graph = false, e2e = false, trunk_only = false, lat16 = false, mla_exp = false;
    int mla_kernel = 0;     // --mla K: the MLA attention kernel (1 simt, 2 tensor cores split, 3 tensor cores fast)
    int n_layers_test = 0;  // --layers K: only the first K layers (with --trunk-only: the real file on a card too small for the experts)
    int kda_seq = 0;        // --kda-seq K: batches of more than K tokens take the chunk-parallel KDA and the expanded MLA (the 12-token fixture prompt is below the default 16)
    for (int i = 4; i < argc; ++i) {
        q8 = q8 || std::string(argv[i]) == "--q8";
        tc = tc || std::string(argv[i]) == "--tc";
        graph = graph || std::string(argv[i]) == "--graph";
        e2e = e2e || std::string(argv[i]) == "--e2e";
        trunk_only = trunk_only || std::string(argv[i]) == "--trunk-only";
        lat16 = lat16 || std::string(argv[i]) == "--lat16";
        mla_exp = mla_exp || std::string(argv[i]) == "--mla-exp";   // the expanded-form MLA prefill (needs the fp32 latent cache; chunks of more than kda_seq_max_n tokens)
        if (std::string(argv[i]) == "--layers" && i + 1 < argc) n_layers_test = std::atoi(argv[i + 1]);
        if (std::string(argv[i]) == "--mla" && i + 1 < argc) mla_kernel = std::atoi(argv[i + 1]);
        if (std::string(argv[i]) == "--kda-seq" && i + 1 < argc) kda_seq = std::atoi(argv[i + 1]);
    }  // --e2e: long prompt, chunked, logits only
    const int T = static_cast<int>(ids.size());
    Ling32File f;
    std::string err;
    if (!f.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 2; }
    GpuModel m;
    LoadOptions lo;
    lo.load_lookahead = !trunk_only;
    lo.load_experts = !trunk_only;
    lo.verify_upload = false;
    if (!m.load(f, lo, err)) { std::printf("load: %s\n", err.c_str()); return 2; }
    const Cfg& c = f.cfg();
    Ling32Engine E;
    EngineOptions eo;
    eo.act_q8 = q8;
    eo.cuda_graph = graph;
    eo.tc_min_n = tc ? 16 : 0;
    eo.tc_moe_min_n = tc ? 16 : 0;   // --tc: fp16 tensor-core projections (rounding of the activations to fp16: informational like Q8 on this near-tie fixture)
    eo.head_q8 = false;
    eo.max_ctx = 1024;
    eo.latent = lat16 ? strata::ling32::LatentFmt::F16 : strata::ling32::LatentFmt::F32;   // --lat16: the fp16 latent cache (looser tolerances)
    eo.max_tokens = 64;
    eo.mla_kernel = mla_kernel;
    if (kda_seq > 0) { eo.kda_seq_max_n = kda_seq; eo.graph_max_n = kda_seq; }   // the expanded MLA needs N above both
    if (mla_exp) { eo.mla_expanded = true; eo.mla_prefill_kernel = 2; eo.mla_exp_slab = 64; if (eo.mla_kernel == 0) eo.mla_kernel = 2; }
    eo.lookahead = !trunk_only;
    eo.capture = true;
    if (!E.init(m, eo, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
    std::printf("activations: %s\n", q8 ? "Q8_1 (native)" : tc ? "float32 + tensor-core projections" : "float32 (accuracy reference)");
    // float: the MLA latent cache is fp16 (relative 5e-4 per element), so the MLA layers sit at 3e-4 (4e-4..9e-4 with the 512-wide latent); the rest at 1e-6.  Q8 is INFORMATIONAL here:
    // the fixture is a random model, which amplifies the ~0.5% error of 8-bit activations; the real gate is the real file against the golden set.
    const double tol_layer = (q8 || tc) ? 1.0 : (lat16 ? 1e-3 : 2e-4), tol_logit = (q8 || tc) ? 6.0 : (lat16 ? 5e-3 : 2e-4);
    const int D = c.D;
    auto ref = [&](const std::string& n) { return load<float>(dir + "/" + n + ".f32"); };

    if (!e2e) std::printf("[each layer alone, fed the reference's own input: prefill batch, token by token (decode), batches of 3 (verify)]\n");
    double worst_layer = 0;
    for (int il = 0; !e2e && il < (n_layers_test ? n_layers_test : c.n_layers); ++il) {
        const auto xin = ref("x_in_" + std::to_string(il)), xout = ref("x_out_" + std::to_string(il));
        if (xin.size() != size_t(T) * D || xout.size() != size_t(T) * D) { check(false, "reference files for layer " + std::to_string(il)); continue; }
        std::vector<float> out;
        E.reset();
        bool ok = E.run_layer(il, xin.data(), T, out, err, 0);
        const double e_pre = ok ? rel_err(out.data(), xout.data(), out.size()) : 1e9;
        const auto cap_route = E.captures()[il];
        // decode: one token at a time
        E.reset();
        std::vector<float> dec(size_t(T) * D), one;
        for (int t = 0; ok && t < T; ++t) {
            ok = E.run_layer(il, xin.data() + size_t(t) * D, 1, one, err, t);
            std::copy(one.begin(), one.end(), dec.begin() + size_t(t) * D);
        }
        const double e_dec = ok ? rel_err(dec.data(), xout.data(), dec.size()) : 1e9;
        // verify: batches of 3
        E.reset();
        std::vector<float> ver(size_t(T) * D), part;
        for (int t0 = 0; ok && t0 < T; t0 += 3) {
            const int n = std::min(3, T - t0);
            ok = E.run_layer(il, xin.data() + size_t(t0) * D, n, part, err, t0);
            std::copy(part.begin(), part.end(), ver.begin() + size_t(t0) * D);
        }
        const double e_ver = ok ? rel_err(ver.data(), xout.data(), ver.size()) : 1e9;
        worst_layer = std::fmax(worst_layer, std::fmax(e_pre, std::fmax(e_dec, e_ver)));
        char b[200];
        std::snprintf(b, sizeof b, "layer %d (%s + %s): prefill %.2e, decode %.2e, verify %.2e%s", il, c.is_mla(il) ? "MLA" : "KDA", c.is_moe(il) ? "MoE" : "dense", e_pre, e_dec, e_ver, ok ? "" : (" " + err).c_str());
        check(e_pre < tol_layer && e_dec < tol_layer && e_ver < tol_layer, b);
        if (c.is_moe(il)) {
            const auto ri = load<int>(dir + "/route_idx_" + std::to_string(il) + ".i32");
            const auto rw = ref("route_w_" + std::to_string(il));
            size_t same = 0;
            double dw = 0;
            for (int t = 0; t < T; ++t) {
                std::vector<int> a(cap_route.route_idx.begin() + t * c.top_k, cap_route.route_idx.begin() + (t + 1) * c.top_k), b2(ri.begin() + t * c.top_k, ri.begin() + (t + 1) * c.top_k);
                std::sort(a.begin(), a.end());
                std::sort(b2.begin(), b2.end());
                same += a == b2;
            }
            for (size_t i = 0; i < rw.size() && i < cap_route.route_w.size(); ++i) dw = std::fmax(dw, std::fabs(cap_route.route_w[i] - rw[i]));
            std::snprintf(b, sizeof b, "layer %d router: %zu / %d tokens pick the reference's 8 experts (this layer fed the reference input), weights differ by up to %.1e", il, same, T, dw);
            check(q8 ? same + 3 >= size_t(T) : (same == size_t(T) && dw < 1e-3), b);   // Q8: informational (a few near-tie flips are expected)
        }
    }

    if (n_layers_test) { std::printf("worst layer error %.2e\n%s (%d failed)\n", worst_layer, g_fail ? "FAIL" : "PASS", g_fail); return g_fail ? 1 : 0; }
    std::printf("[full forward: embedding .. 42 layers .. lm_head]\n");
    {
        const auto rl = ref("logits");
        E.reset();
        std::vector<float> lg, part;
        bool ok = true;
        const int chunk = eo.max_tokens;          // prefill in chunks: the KDA state, conv history and MLA cache carry across the chunk boundaries
        for (int t0 = 0; ok && t0 < T; t0 += chunk) {
            const int n = std::min(chunk, T - t0);
            ok = E.forward(ids.data() + t0, n, n, &part, err);
            lg.insert(lg.end(), part.begin(), part.end());
        }
        check(ok && lg.size() == rl.size(), "forward(prompt) in chunks of " + std::to_string(chunk) + " returns [T, V] logits: " + err);
        if (ok && lg.size() == rl.size()) {
            const int V = c.V;
            int top1 = 0;
            double kl = 0, maxd = 0;
            bool nan = false;
            for (int t = 0; t < T; ++t) {
                const float* a = lg.data() + size_t(t) * V;
                const float* b = rl.data() + size_t(t) * V;
                int ia = 0, ib = 0;
                double ma = -1e30, mb = -1e30;
                for (int v = 0; v < V; ++v) {
                    nan = nan || !std::isfinite(a[v]);
                    if (a[v] > a[ia]) ia = v;
                    if (b[v] > b[ib]) ib = v;
                    ma = std::fmax(ma, a[v]);
                    mb = std::fmax(mb, b[v]);
                    maxd = std::fmax(maxd, std::fabs(a[v] - b[v]));
                }
                double za = 0, zb = 0;
                for (int v = 0; v < V; ++v) { za += std::exp(a[v] - ma); zb += std::exp(b[v] - mb); }
                for (int v = 0; v < V; ++v) {
                    const double pb = std::exp(b[v] - mb) / zb, pa = std::exp(a[v] - ma) / za;
                    kl += pb * (std::log(pb + 1e-300) - std::log(pa + 1e-300));
                }
                top1 += ia == ib;
            }
            kl /= T;
            char b[200];
            std::snprintf(b, sizeof b, "logits vs the reference: top-1 %d / %d, mean KL %.2e, max |dlogit| %.2e, NaN/Inf: %s", top1, T, kl, maxd, nan ? "YES" : "none");
            check(!nan && (q8 || tc || (top1 == T && kl < 5e-5)), b);
        }
        // teacher-forced token by token == prompt batch
        if (e2e) { std::printf("%s (%d failed)\n", g_fail ? "FAIL" : "PASS", g_fail); return g_fail ? 1 : 0; }
        E.reset();
        std::vector<float> step, all;
        bool ok2 = true;
        for (int t = 0; ok2 && t < T; ++t) {
            ok2 = E.forward(ids.data() + t, 1, 1, &step, err);
            all.insert(all.end(), step.begin(), step.end());
        }
        const double e_td = ok2 && all.size() == rl.size() ? rel_err(all.data(), rl.data(), all.size()) : 1e9;
        char b[200];
        std::snprintf(b, sizeof b, "token-by-token decode logits vs the reference: max error / rms %.2e", e_td);
        check(e_td < tol_logit, b);
    }

    std::printf("[checkpoint / restore]\n");
    {
        E.reset();
        std::vector<float> l1, l2, tmp;
        const int h = std::min(T / 2, 4);
        E.forward(ids.data(), h, 0, nullptr, err);
        E.checkpoint();
        E.forward(ids.data() + h, T - h, 1, &l1, err);
        E.restore();
        const bool pos_ok = E.pos() == h;
        E.forward(ids.data() + h, T - h, 1, &l2, err);
        check(pos_ok && !l1.empty() && l1 == l2, "restore() returns to the checkpoint: the re-run gives bit-identical logits and the same position");
    }

    std::printf("[lookahead: Section 2 predictions against the reference's, and against the true routing]\n");
    {
        E.reset();
        std::vector<float> lg;
        E.forward(ids.data(), T, 0, nullptr, err);
        bool all_same = true;
        size_t cmp = 0, diff = 0;
        for (int il = c.first_k_dense; il < c.n_layers; ++il)
            for (int ki = 0; ki < 2; ++ki) {
                const auto rp = load<int>(dir + "/pred_k" + std::to_string(ki ? 4 : 2) + "_" + std::to_string(il) + ".i32");
                const auto& ep = E.captures()[il].pred[ki];
                if (rp.size() != size_t(T) * 32 || ep.size() != rp.size()) { all_same = false; continue; }
                for (size_t i = 0; i < rp.size(); ++i) { ++cmp; diff += rp[i] != ep[i]; }
            }
        char b[200];
        std::snprintf(b, sizeof b, "ranked lists (top 32, k = 2 and 4, every MoE layer): %zu of %zu entries differ from the reference", diff, cmp);
        check(all_same && diff <= (q8 ? cmp / 4 : cmp / 100), b);
        const LookaheadStats& st = E.lookahead_stats();
        std::printf("  coverage on this prompt (fixture routers are random, so low): layer 5, k=2: top-8 hit %.2f, mass@8 %.2f; top-24 hit %.2f\n", st.cell[10].tokens ? st.cell[10].hit[0] / st.cell[10].tokens : 0.0,
                    st.cell[10].tokens ? st.cell[10].mass[0] / st.cell[10].tokens : 0.0, st.cell[10].tokens ? st.cell[10].hit[3] / st.cell[10].tokens : 0.0);
    }
    std::printf("worst layer error %.2e\n%s (%d failed)\n", worst_layer, g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
