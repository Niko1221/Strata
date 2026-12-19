// tests/core/nemochonk_forward_test.cpp - NemoChonk's CPU forward on synthetic tensors: no model, no GPU.
//
// The geometry is read from the same synthetic metadata as model_family_test's (nemochonk_fixture.hpp),
// a tiny five-block model with all four layer kinds (attention + MoE, GDP + MoE, two GDP + dense FFN,
// GDP alone), and the weights are generated from the layout table (family_layout.hpp) - so the forward
// is checked against exactly the tensor set a real file carries, at dimensions small enough to compute
// by hand.
//
// Checked:
//   * the whole stack runs, its logits are finite, deterministic, and causal (a later token does not
//     change an earlier one's logits);
//   * a missing tensor is refused, naming it;
//   * the wide residual's read / mix / write algebra against a hand-computed residual;
//   * the dense FFN, the latent shortcut MoE (router + shared expert), and GDP (conv, three
//     Householder steps, gate, norm) against hand-computed values;
//   * the indexer's top-k mask: a context longer than top_k attends only to the selected key.
#include "nemochonk_fixture.hpp"

#include "strata/nemochonk/engine.hpp"
#include "strata/nemochonk/placement.hpp"

#include "strata/quant/dequant.hpp"

#ifdef STRATA_HAVE_NEMOCHONK_CUDA
#include "strata/nemochonk/cuda.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::nemochonk::Config;
using strata::nemochonk::Mat;
using strata::nemochonk::Model;
using strata::nemochonk::WeightSource;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool near_vec(const std::vector<float>& a, const std::vector<float>& b, float tol = 2e-5f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const float m = std::max(1.0f, std::max(std::fabs(a[i]), std::fabs(b[i])));
        if (std::fabs(a[i] - b[i]) > tol * m) return false;
    }
    return true;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-nemochonk-forward-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- a tiny model's tensors in memory ----------------------------------------------------------
struct Tensor {
    int64_t rows = 0, cols = 0;
    std::vector<float> v;   // row-major [rows][cols]
};

struct Rng {
    uint32_t s;
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float) ((s >> 8) & 0xffff) / 32768.0f - 1.0f;   // [-1, 1)
    }
};

class MapWeights final : public WeightSource {
public:
    std::map<std::string, Tensor> mats;
    std::map<std::string, std::vector<float>> vecs;

    Mat mat(const std::string& name) const override {
        const auto it = mats.find(name);
        if (it == mats.end()) return {};
        Mat m;
        m.rows = it->second.rows;
        m.cols = it->second.cols;
        const float* p = it->second.v.data();
        const int64_t cols = m.cols;
        m.row = [p, cols](int64_t r) { return p + r * cols; };
        return m;
    }
    const float* vec(const std::string& name, int64_t n) const override {
        const auto it = vecs.find(name);
        if (it == vecs.end() || (int64_t) it->second.size() != n) return nullptr;
        return it->second.data();
    }

    /// Adds the tensor a layout entry names: a 1-D entry (a norm, a bias) is a vector, the rest a matrix.
    void add(const std::string& name, const std::vector<int64_t>& shape, uint32_t seed) {
        Rng r{seed * 2654435761u + 1u};
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<float> v((size_t) n);
        for (float& f : v) f = 0.25f * r.next();
        if (shape.size() == 1) {
            vecs[name] = std::move(v);
        } else {
            Tensor t;
            t.cols = shape[0];
            t.rows = n / t.cols;
            t.v = std::move(v);
            mats[name] = std::move(t);
        }
    }
    void set(const std::string& name, int64_t rows, int64_t cols, const std::vector<float>& v) {
        Tensor t;
        t.rows = rows;
        t.cols = cols;
        t.v = v;
        mats[name] = std::move(t);
    }
    void setvec(const std::string& name, const std::vector<float>& v) { vecs[name] = v; }
};

/// Every tensor of the geometry's layout table, with deterministic values.
void fill_from_layout(MapWeights& W, const strata::core::ModelGeometry& g) {
    uint32_t seed = 1;
    for (const strata::core::TensorWant& w : strata::core::global_tensors(g)) W.add(w.name, w.shape, seed++);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const strata::core::TensorWant& w : strata::core::layer_tensors(g, l))
            W.add("blk." + std::to_string(l) + "." + w.name, w.shape, seed++);
    // interpretive values the random fill must not get wrong: the decay is negative, the step small
    for (int64_t l = 0; l < g.n_layers; ++l) {
        W.setvec("blk." + std::to_string(l) + ".ssm_a.weight", {-0.5f});
        W.setvec("blk." + std::to_string(l) + ".ssm_dt.bias", {0.1f});
    }
}

std::string tn(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

void set_identity(MapWeights& W, const std::string& name, int64_t n) {
    std::vector<float> v((size_t) (n * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) v[(size_t) (i * n + i)] = 1.0f;
    W.set(name, n, n, v);
}

/// Every tensor zero, every norm weight one, and the wide residual reduced to one carried stream:
/// mix = I, read = write = e0, the head on stream 0.  A test then sets only what it computes.
void zero_all(MapWeights& W, const Config& cfg) {
    const auto& g = cfg.g;
    for (auto& kv : W.mats) std::fill(kv.second.v.begin(), kv.second.v.end(), 0.0f);
    for (auto& kv : W.vecs) {
        const bool bias = kv.first.size() > 5 && kv.first.compare(kv.first.size() - 5, 5, ".bias") == 0;
        std::fill(kv.second.begin(), kv.second.end(), bias ? 0.0f : 1.0f);
    }
    for (int64_t l = 0; l < g.n_layers; ++l) {
        for (const char* site : {"attn", "ffn"}) {
            set_identity(W, tn(l, (std::string("hc_") + site + "_mix.weight").c_str()), g.hc);
            W.setvec(tn(l, (std::string("hc_") + site + "_read.weight").c_str()), std::vector<float>{1.0f, 0.0f});
            W.setvec(tn(l, (std::string("hc_") + site + "_write.weight").c_str()), std::vector<float>{1.0f, 0.0f});
        }
        W.setvec(tn(l, "hc_moe_read.weight"), std::vector<float>{1.0f, 0.0f});
        W.setvec(tn(l, "ssm_a.weight"), {-0.5f});
    }
    W.setvec("hc_head_read.weight", {1.0f, 0.0f});
    set_identity(W, "output.weight", g.n_embd);
}

/// token_embd: token t is a distinct small vector.
void set_embedding(MapWeights& W, int64_t vocab, int64_t n) {
    std::vector<float> v((size_t) (vocab * n));
    for (int64_t t = 0; t < vocab; ++t)
        for (int64_t i = 0; i < n; ++i) v[(size_t) (t * n + i)] = 0.05f + 0.1f * (float) t + 0.03f * (float) i;
    W.set("token_embd.weight", vocab, n, v);
}

std::vector<float> embedding_row(const MapWeights& W, int64_t token, int64_t n) {
    const Tensor& emb = W.mats.at("token_embd.weight");
    return std::vector<float>(emb.v.begin() + (ptrdiff_t) (token * n), emb.v.begin() + (ptrdiff_t) ((token + 1) * n));
}

constexpr uint64_t kN = 8;   // hidden: one GDP group of 8

// The tiny model: 5 blocks - attention + MoE, GDP + MoE, GDP + dense FFN, GDP + dense FFN, GDP
// alone - over 2 streams of 8.
const nemofixture::NemoDims kTiny = {5, kN, 2, 2, 1, 1, 4, 4, 8, 1, 1, 4, 2, 1, 4, 4};
const uint64_t kVocab = 8;

Config tiny_config(const fs::path& dir, uint64_t idx_top_k = 2);
std::vector<fixture::Kv> tiny_metadata(uint64_t idx_top_k = 2) {
    std::vector<uint64_t> hkv(5, 0), ffn(5, 0), eff(5, 0);
    hkv[0] = 1;
    ffn[2] = ffn[3] = 8;
    eff[0] = eff[1] = 4;
    return nemofixture::nemochonk_metadata(kTiny, hkv, ffn, eff, kVocab, /*key_len*/ 4, idx_top_k);
}
Config tiny_config(const fs::path& dir, uint64_t idx_top_k) {
    const fs::path p = dir / "nemochonk-tiny.gguf";
    fixture::write(p, tiny_metadata(idx_top_k), {});
    const strata::GgufFile f(p.string());
    Config cfg;
    std::string err;
    if (!strata::nemochonk::config_from_gguf(f, cfg, err)) throw std::runtime_error("config: " + err);
    return cfg;
}

// ---- plain loops the tests compute their expectations with --------------------------------------
float dot(const float* a, const float* b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
void rms_inplace(std::vector<float>& x, const std::vector<float>& w, float eps = 1e-5f) {
    double s = 0.0;
    for (float v : x) s += (double) v * v;
    const float r = 1.0f / std::sqrt((float) (s / (double) x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * r * w[i];
}
float act(float x) {
    const float t = 16.0f * std::tanh(std::max(x, 0.0f) / 16.0f);
    return t * t;
}
float silu(float x) { return x / (1.0f + std::exp(-x)); }
std::vector<float> mv(const MapWeights& W, const std::string& name, const std::vector<float>& x, int64_t row0 = 0,
                      int64_t nrows = -1) {
    const Tensor& t = W.mats.at(name);
    if (nrows < 0) nrows = t.rows - row0;
    std::vector<float> y((size_t) nrows);
    for (int64_t r = 0; r < nrows; ++r) y[(size_t) r] = dot(t.v.data() + (row0 + r) * t.cols, x.data(), t.cols);
    return y;
}
void l2(std::vector<float>& x, float eps = 1e-6f) {
    double s = 0.0;
    for (float f : x) s += (double) f * f;
    const float r = 1.0f / std::sqrt((float) s + eps);
    for (float& f : x) f *= r;
}

bool run_tokens(strata::nemochonk::Runner& m, const std::vector<int64_t>& toks, std::vector<float>& last,
                std::string& err) {
    for (int64_t t : toks)
        if (!m.step(t, last, err)) return false;
    return true;
}

/// One row of a GSQ-RCO-style quant type (IQ2_XS, a type those packs use) through the same on-demand
/// dequant path the runner's GgufWeights::mat uses: a block with d = 1.0 and deterministic codes
/// decodes to finite, non-zero values.
bool gsq_rco_row_decodes() {
    using strata::quant::Type;
    if (!strata::quant::can_dequant(Type::IQ2_XS)) return false;
    const strata::quant::TypeInfo* ti = strata::quant::type_info(Type::IQ2_XS);
    if (ti == nullptr) return false;
    std::vector<uint8_t> block(ti->bytes);
    uint32_t s = 12345;
    for (uint8_t& b : block) {
        s = s * 1664525u + 1013904223u;
        b = (uint8_t) (s >> 24);
    }
    const uint16_t one = 0x3C00;   // fp16 1.0: the block's d
    std::memcpy(block.data(), &one, 2);
    std::vector<float> out((size_t) ti->blck);
    if (!strata::quant::dequant_row(Type::IQ2_XS, block.data(), out.data(), ti->blck)) return false;
    bool finite = true, nonzero = false;
    for (float v : out) {
        finite = finite && std::isfinite(v);
        nonzero = nonzero || v != 0.0f;
    }
    return finite && nonzero;
}

/// The weights as GGUF tensors of F32 payloads (for --emit-model: a tiny file the runner can load).
std::vector<fixture::Tensor> fixture_tensors(const MapWeights& W) {
    std::vector<fixture::Tensor> ts;
    auto put = [](fixture::Tensor& f, const std::vector<float>& v) {
        f.type = 0;
        f.payload.resize(v.size() * sizeof(float));
        std::memcpy(f.payload.data(), v.data(), f.payload.size());
    };
    for (const auto& kv : W.mats) {
        fixture::Tensor f;
        f.name = kv.first;
        f.shape = {(uint64_t) kv.second.cols, (uint64_t) kv.second.rows};
        put(f, kv.second.v);
        ts.push_back(std::move(f));
    }
    for (const auto& kv : W.vecs) {
        fixture::Tensor f;
        f.name = kv.first;
        f.shape = {(uint64_t) kv.second.size()};
        put(f, kv.second);
        ts.push_back(std::move(f));
    }
    return ts;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--emit-model") {
        // a tiny nemochonk GGUF of real F32 values, for the runner (strata-nemochonk --model FILE ...)
        TempDir tmp;
        const Config cfg = tiny_config(tmp.path);
        MapWeights W;
        fill_from_layout(W, cfg.g);
        fixture::write(argv[2], tiny_metadata(), fixture_tensors(W));
        std::printf("wrote %s\n", argv[2]);
        return 0;
    }
    std::printf("nemochonk_forward_test\n");
    TempDir tmp;
    const Config cfg = tiny_config(tmp.path);
    const auto& g = cfg.g;
    {
        // ---- the whole stack: every layer kind, finite logits, deterministic, causal --------------
        MapWeights W;
        fill_from_layout(W, g);
        Model m0(cfg, W);
        std::vector<float> a, b, err_prefix, err_prefix2;
        std::string err;
        const bool ran = run_tokens(m0, {3, 1, 4, 2}, a, err);
        check(ran, "the full stack runs (attention, GDP, MoE, dense FFN)" + (ran ? std::string() : ": " + err));
        bool finite = !a.empty();
        for (float v : a) finite = finite && std::isfinite(v);
        check(finite, "every logit is finite");
        Model m1(cfg, W), m2(cfg, W), m3(cfg, W);
        run_tokens(m1, {3, 1, 4, 2}, b, err);
        check(a == b, "the same tokens give the same logits (deterministic)");
        // causality: after the shared prefix 3,1,4 the logits are equal; the next token may differ
        run_tokens(m2, {3, 1, 4}, err_prefix, err);
        run_tokens(m3, {3, 1, 4}, err_prefix2, err);
        const bool same_prefix = err_prefix == err_prefix2;
        m2.step(2, a, err);
        m3.step(5, b, err);
        check(same_prefix && a != b, "a later token does not change an earlier token's logits");
    }
    {
        // ---- a missing tensor is refused, naming it ----------------------------------------------
        MapWeights W;
        fill_from_layout(W, g);
        W.mats.erase(tn(1, "ffn_gate_inp.weight"));
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(1, logits, err);
        check(!ok && err.find("blk.1.ffn_gate_inp.weight") != std::string::npos,
              "a missing tensor is refused, naming it: " + err);
    }
    {
        // ---- the wide residual: read, mix and write, by hand --------------------------------------
        MapWeights W;
        fill_from_layout(W, g);
        zero_all(W, cfg);
        set_embedding(W, (int64_t) kVocab, g.n_embd);
        const std::vector<float> one((size_t) g.n_embd, 1.0f);
        // layer 2: dense FFN = act(I . h); write puts it in stream 0 only
        W.setvec(tn(2, "hc_attn_write.weight"), {1.0f, 0.0f});
        W.setvec(tn(2, "hc_ffn_write.weight"), {1.0f, 0.0f});
        for (int64_t l : {2, 3}) {
            set_identity(W, tn(l, "ffn_up.weight"), g.n_embd);
            set_identity(W, tn(l, "ffn_down.weight"), g.n_embd);
        }
        // layer 3: reads half of each stream, mix = [[0.5,0.25],[0.1,0.9]], writes to stream 1
        W.setvec(tn(3, "hc_ffn_read.weight"), {0.5f, 0.5f});
        W.setvec(tn(3, "hc_ffn_write.weight"), {0.0f, 1.0f});
        W.set(tn(3, "hc_ffn_mix.weight"), 2, 2, {0.5f, 0.25f, 0.1f, 0.9f});
        W.setvec("hc_head_read.weight", {0.0f, 1.0f});
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(1, logits, err);
        // by hand
        const std::vector<float> e = embedding_row(W, 1, g.n_embd);
        std::vector<float> h = e;
        rms_inplace(h, one);
        std::vector<float> u0((size_t) g.n_embd);
        for (size_t i = 0; i < u0.size(); ++i) u0[i] = act(h[i]);
        std::vector<float> x0((size_t) g.n_embd), x1((size_t) g.n_embd);
        for (int64_t i = 0; i < g.n_embd; ++i) {
            x0[(size_t) i] = e[(size_t) i] + u0[(size_t) i];   // stream 0 after layer 2
            x1[(size_t) i] = e[(size_t) i];                    // stream 1, never written
        }
        std::vector<float> h1((size_t) g.n_embd);
        for (int64_t i = 0; i < g.n_embd; ++i) h1[(size_t) i] = 0.5f * x0[(size_t) i] + 0.5f * x1[(size_t) i];
        rms_inplace(h1, one);
        std::vector<float> u1((size_t) g.n_embd);
        for (size_t i = 0; i < u1.size(); ++i) u1[i] = act(h1[i]);
        std::vector<float> y1((size_t) g.n_embd);
        for (int64_t i = 0; i < g.n_embd; ++i)
            y1[(size_t) i] = 0.1f * x0[(size_t) i] + 0.9f * x1[(size_t) i] + u1[(size_t) i];
        rms_inplace(y1, one);
        check(ok && near_vec(logits, y1), "the wide residual's read / mix / write matches the hand computation" +
                                             (ok ? std::string() : ": " + err));
    }
    {
        // ---- dense FFN ------------------------------------------------------------------------
        MapWeights W;
        fill_from_layout(W, g);
        zero_all(W, cfg);
        set_embedding(W, (int64_t) kVocab, g.n_embd);
        std::vector<float> uv((size_t) (g.n_ff_dense * g.n_embd)), dv((size_t) (g.n_embd * g.n_ff_dense));
        Rng r{7};
        for (float& f : uv) f = 0.3f * r.next();
        for (float& f : dv) f = 0.3f * r.next();
        W.set(tn(2, "ffn_up.weight"), g.n_ff_dense, g.n_embd, uv);
        W.set(tn(2, "ffn_down.weight"), g.n_embd, g.n_ff_dense, dv);
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(2, logits, err);
        const std::vector<float> one((size_t) g.n_embd, 1.0f);
        std::vector<float> e = embedding_row(W, 2, g.n_embd);
        std::vector<float> h = e;
        rms_inplace(h, one);
        std::vector<float> u = mv(W, tn(2, "ffn_up.weight"), h);
        for (float& f : u) f = act(f);
        std::vector<float> y = mv(W, tn(2, "ffn_down.weight"), u);
        for (size_t i = 0; i < y.size(); ++i) y[i] += e[i];
        rms_inplace(y, one);
        check(ok && near_vec(logits, y), "the dense FFN matches the hand computation" + (ok ? std::string() : ": " + err));
    }
    {
        // ---- MoE: the router's bias selects the expert, the latent path and the shared expert ----
        MapWeights W;
        fill_from_layout(W, g);
        zero_all(W, cfg);
        set_embedding(W, (int64_t) kVocab, g.n_embd);
        Rng r{11};
        std::vector<float> gi((size_t) (g.n_expert * g.n_embd));
        for (float& f : gi) f = 0.2f * r.next();
        W.set(tn(0, "ffn_gate_inp.weight"), g.n_expert, g.n_embd, gi);
        W.setvec(tn(0, "exp_probs_b.bias"), {100.0f, -100.0f});   // expert 0 is always selected
        std::vector<float> ld((size_t) (g.n_ff_latent * g.n_embd)), lu((size_t) (g.n_embd * g.n_ff_latent));
        for (float& f : ld) f = 0.2f * r.next();
        for (float& f : lu) f = 0.2f * r.next();
        W.set(tn(0, "ffn_latent_down.weight"), g.n_ff_latent, g.n_embd, ld);
        W.set(tn(0, "ffn_latent_up.weight"), g.n_embd, g.n_ff_latent, lu);
        std::vector<float> ue((size_t) (g.n_expert * g.n_ff * g.n_ff_latent));
        std::vector<float> de((size_t) (g.n_expert * g.n_ff_latent * g.n_ff));
        for (int64_t e = 0; e < g.n_expert; ++e)
            for (int64_t o = 0; o < g.n_ff; ++o)
                for (int64_t i = 0; i < g.n_ff_latent; ++i) {
                    ue[(size_t) ((e * g.n_ff + o) * g.n_ff_latent + i)] = 0.1f * (float) (e + 1) + 0.01f * (float) (o + i);
                    de[(size_t) ((e * g.n_ff_latent + o) * g.n_ff + i)] = 0.05f * (float) (e + 1) + 0.01f * (float) (o + i);
                }
        W.set(tn(0, "ffn_up_exps.weight"), g.n_ff * g.n_expert, g.n_ff_latent, ue);
        W.set(tn(0, "ffn_down_exps.weight"), g.n_ff_latent * g.n_expert, g.n_ff, de);
        std::vector<float> su((size_t) (g.n_ff_shexp * g.n_embd)), sd((size_t) (g.n_embd * g.n_ff_shexp));
        for (float& f : su) f = 0.2f * r.next();
        for (float& f : sd) f = 0.2f * r.next();
        W.set(tn(0, "ffn_up_shexp.weight"), g.n_ff_shexp, g.n_embd, su);
        W.set(tn(0, "ffn_down_shexp.weight"), g.n_embd, g.n_ff_shexp, sd);
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(3, logits, err);
        const std::vector<float> one((size_t) g.n_embd, 1.0f);
        std::vector<float> e = embedding_row(W, 3, g.n_embd);
        std::vector<float> h = e;
        rms_inplace(h, one);
        std::vector<float> z = mv(W, tn(0, "ffn_latent_down.weight"), h);
        std::vector<float> u = mv(W, tn(0, "ffn_up_exps.weight"), z, 0, g.n_ff);
        for (float& f : u) f = act(f);
        std::vector<float> acc = mv(W, tn(0, "ffn_down_exps.weight"), u, 0, g.n_ff_latent);
        rms_inplace(acc, std::vector<float>((size_t) g.n_ff_latent, 1.0f));
        std::vector<float> y = mv(W, tn(0, "ffn_latent_up.weight"), acc);
        std::vector<float> sh = mv(W, tn(0, "ffn_up_shexp.weight"), h);
        for (float& f : sh) f = act(f);
        std::vector<float> sv = mv(W, tn(0, "ffn_down_shexp.weight"), sh);
        for (int64_t i = 0; i < g.n_embd; ++i) y[(size_t) i] += sv[(size_t) i] + e[(size_t) i];
        rms_inplace(y, one);
        check(ok && near_vec(logits, y), "the latent shortcut MoE (router, routed expert, shared expert) matches" +
                                            (ok ? std::string() : ": " + err));
    }
    {
        // ---- GDP: conv, three Householder steps, gate, per-head norm ------------------------------
        MapWeights W;
        fill_from_layout(W, g);
        zero_all(W, cfg);
        set_embedding(W, (int64_t) kVocab, g.n_embd);
        Rng r{23};
        const int64_t h = g.ssm_k_heads, d = g.ssm_state_size, v = g.ssm_value_dim / h, R = cfg.householder;
        const int64_t qw = h * d, kw = R * h * d, vw = R * h * v;
        auto fill = [&](const char* name, int64_t rows, int64_t cols) {
            std::vector<float> x((size_t) (rows * cols));
            for (float& f : x) f = 0.3f * r.next();
            W.set(tn(1, name), rows, cols, x);
        };
        fill("attn_q.weight", qw, g.n_embd);
        fill("attn_k.weight", kw, g.n_embd);
        fill("attn_v.weight", vw, g.n_embd);
        fill("attn_gate.weight", h * v, g.n_embd);
        fill("attn_output.weight", g.n_embd, h * v);
        fill("ssm_alpha.weight", h, g.n_embd);
        fill("ssm_beta.weight", h * R, g.n_embd);
        fill("ssm_conv1d.weight", g.ssm_conv_channels, g.ssm_d_conv);
        std::vector<float> sn((size_t) v);
        for (float& f : sn) f = 1.0f + 0.1f * r.next();
        W.setvec(tn(1, "ssm_norm.weight"), sn);
        W.setvec(tn(1, "ssm_a.weight"), {-0.5f});
        W.setvec(tn(1, "ssm_dt.bias"), {0.05f});
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(4, logits, err);
        // by hand: one group (h == 1), the state starts at zero
        const std::vector<float> e = embedding_row(W, 4, g.n_embd);
        const std::vector<float> one((size_t) g.n_embd, 1.0f);
        std::vector<float> hh = e;
        rms_inplace(hh, one);
        std::vector<float> q = mv(W, tn(1, "attn_q.weight"), hh);
        std::vector<float> k = mv(W, tn(1, "attn_k.weight"), hh);
        std::vector<float> vv = mv(W, tn(1, "attn_v.weight"), hh);
        std::vector<float> z = mv(W, tn(1, "attn_gate.weight"), hh);
        std::vector<float> be = mv(W, tn(1, "ssm_beta.weight"), hh);
        const int64_t ch = qw + kw + vw;
        std::vector<float> qkv((size_t) ch), mixed((size_t) ch);
        std::copy(q.begin(), q.end(), qkv.begin());
        std::copy(k.begin(), k.end(), qkv.begin() + qw);
        std::copy(vv.begin(), vv.end(), qkv.begin() + qw + kw);
        const Tensor& cw = W.mats.at(tn(1, "ssm_conv1d.weight"));
        for (int64_t c = 0; c < ch; ++c) {
            const float acc = qkv[(size_t) c] * cw.v[(size_t) (c * g.ssm_d_conv + g.ssm_d_conv - 1)];   // state 0
            mixed[(size_t) c] = silu(acc);
        }
        std::vector<float> S((size_t) (d * d), 0.0f);
        for (int64_t j = 0; j < R; ++j) {
            std::vector<float> kb(mixed.begin() + (ptrdiff_t) (qw + j * h * d),
                                  mixed.begin() + (ptrdiff_t) (qw + (j + 1) * h * d));
            l2(kb);
            std::vector<float> vb((size_t) d, 0.0f);
            for (int64_t i = 0; i < v; ++i) vb[(size_t) i] = mixed[(size_t) (qw + kw + j * h * v + i)];
            const float b = 1.0f / (1.0f + std::exp(-be[(size_t) j]));
            for (int64_t i = 0; i < d; ++i) {
                float kv = 0.0f;
                for (int64_t c = 0; c < d; ++c) kv += S[(size_t) (i * d + c)] * kb[(size_t) c];
                const float delta = (vb[(size_t) i] - kv) * b;
                for (int64_t c = 0; c < d; ++c) S[(size_t) (i * d + c)] += delta * kb[(size_t) c];
            }
        }
        std::vector<float> o((size_t) (h * v));
        std::vector<float> qb(mixed.begin(), mixed.begin() + (ptrdiff_t) qw);
        l2(qb);
        for (float& f : qb) f /= std::sqrt((float) d);
        for (int64_t i = 0; i < v; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < d; ++c) acc += S[(size_t) (i * d + c)] * qb[(size_t) c];
            o[(size_t) i] = acc;
        }
        for (int64_t i = 0; i < h * v; ++i) o[(size_t) i] *= silu(z[(size_t) i]);
        for (int64_t hh2 = 0; hh2 < h; ++hh2) {
            std::vector<float> head(o.begin() + (ptrdiff_t) (hh2 * v), o.begin() + (ptrdiff_t) ((hh2 + 1) * v));
            rms_inplace(head, sn);
            std::copy(head.begin(), head.end(), o.begin() + (ptrdiff_t) (hh2 * v));
        }
        std::vector<float> y = mv(W, tn(1, "attn_output.weight"), o);
        for (int64_t i = 0; i < g.n_embd; ++i) y[(size_t) i] += e[(size_t) i];
        rms_inplace(y, one);
        check(ok && near_vec(logits, y), "GDP (conv, 3 Householder steps, gate, per-head norm) matches" +
                                            (ok ? std::string() : ": " + err));
    }
    {
        // ---- the indexer's top-k mask: with top_k 1, token 2 attends only to the key it scores highest
        const Config c1 = tiny_config(tmp.path, /*idx_top_k*/ 1);
        const auto& g1 = c1.g;
        MapWeights W;
        fill_from_layout(W, g1);
        zero_all(W, c1);
        // a position-dependent embedding, so the indexer keys are not all the same direction
        {
            std::vector<float> v((size_t) (kVocab * g1.n_embd));
            for (int64_t t = 0; t < (int64_t) kVocab; ++t)
                for (int64_t i = 0; i < g1.n_embd; ++i)
                    v[(size_t) (t * g1.n_embd + i)] = i == 0 ? 1.0f : 0.1f * (float) (t + 1) * (float) (i + 1) / 10.0f;
            W.set("token_embd.weight", (int64_t) kVocab, g1.n_embd, v);
        }
        // v = the identity on the first head_dim inputs; Wo spreads each head's output to its own slice
        {
            std::vector<float> vw((size_t) (g1.n_head_kv * g1.head_dim * g1.n_embd), 0.0f);
            for (int64_t i = 0; i < g1.head_dim; ++i) vw[(size_t) (i * g1.n_embd + i)] = 1.0f;
            W.set(tn(0, "attn_v.weight"), g1.head_dim, g1.n_embd, vw);
            std::vector<float> ow((size_t) (g1.n_embd * g1.n_head * g1.head_dim), 0.0f);
            for (int64_t hh = 0; hh < g1.n_head; ++hh)
                for (int64_t i = 0; i < g1.head_dim; ++i)
                    ow[(size_t) ((hh * g1.head_dim + i) * g1.n_embd + hh * g1.head_dim + i)] = 1.0f;
            W.set(tn(0, "attn_output.weight"), g1.n_embd, g1.n_head * g1.head_dim, ow);
            // the indexer: key = first idx_key_dim inputs, query the same, one head of weight 1
            std::vector<float> ik((size_t) (g1.idx_key_dim * g1.n_embd), 0.0f);
            for (int64_t i = 0; i < g1.idx_key_dim; ++i) ik[(size_t) (i * g1.n_embd + i)] = 1.0f;
            W.set(tn(0, "indexer.attn_k.weight"), g1.idx_key_dim, g1.n_embd, ik);
            std::vector<float> iq((size_t) (g1.idx_q_heads * g1.idx_key_dim * g1.n_embd), 0.0f);
            for (int64_t i = 0; i < g1.idx_key_dim; ++i) iq[(size_t) (i * g1.n_embd + i)] = 1.0f;
            W.set(tn(0, "indexer.attn_q_b.weight"), g1.idx_q_heads * g1.idx_key_dim, g1.n_embd, iq);
            std::vector<float> ip((size_t) (g1.idx_q_heads * g1.n_embd), 0.0f);
            for (int64_t i = 0; i < g1.n_embd; ++i) ip[(size_t) i] = 1.0f;
            W.set(tn(0, "indexer.proj.weight"), g1.idx_q_heads, g1.n_embd, ip);
        }
        Model m(c1, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(1, logits, err) && m.step(2, logits, err);
        // the indexer's scores for token 2, computed plainly: at position p the key is
        // LayerNorm(W_ik . rms(e)), the query LayerNorm(rms(e_2)), the score sum_h relu(q_h . k_p);
        // the kept position is the larger score (ties: the lower index).
        auto ln = [](std::vector<float> x) {
            float mean = 0.0f;
            for (float f : x) mean += f;
            mean /= (float) x.size();
            float var = 0.0f;
            for (float f : x) var += (f - mean) * (f - mean);
            var /= (float) x.size();
            const float rr = 1.0f / std::sqrt(var + 1e-6f);
            for (float& f : x) f = (f - mean) * rr;
            return x;
        };
        const std::vector<float> ones1((size_t) g1.n_embd, 1.0f);
        auto at_position = [](int64_t p) { return p + 1; };   // the tokens run: 1 at position 0, 2 at position 1
        int64_t kept = 0;
        {
            std::vector<float> x2 = embedding_row(W, at_position(1), g1.n_embd);
            rms_inplace(x2, ones1);
            const std::vector<float> qfull = ln(x2);
            std::vector<float> q(qfull.begin(), qfull.begin() + g1.idx_key_dim);
            float best = -1.0f;
            for (int64_t p = 0; p <= 1; ++p) {
                std::vector<float> ep = embedding_row(W, at_position(p), g1.n_embd);
                rms_inplace(ep, ones1);
                std::vector<float> kp = ln(std::vector<float>(ep.begin(), ep.begin() + g1.idx_key_dim));
                float s = 0.0f;
                for (int64_t i = 0; i < g1.idx_key_dim; ++i) s += std::max(q[(size_t) i] * kp[(size_t) i], 0.0f);
                if (s > best) {
                    best = s;
                    kept = p;
                }
            }
        }
        std::vector<float> ekept = embedding_row(W, at_position(kept), g1.n_embd);
        std::vector<float> hk = ekept;
        rms_inplace(hk, ones1);
        std::vector<float> expect = ekept;
        for (int64_t hh = 0; hh < g1.n_head; ++hh)
            for (int64_t i = 0; i < g1.head_dim; ++i)
                expect[(size_t) (hh * g1.head_dim + i)] += hk[(size_t) i];   // Wo: head hh -> its own slice
        rms_inplace(expect, ones1);
        if (!(ok && near_vec(logits, expect))) { std::printf("    got: "); for (float f : logits) std::printf("%.6f ", f); std::printf("\n    want:"); for (float f : expect) std::printf(" %.6f", f); std::printf("\n"); }
        check(ok && near_vec(logits, expect),
              "with indexer top_k 1 the attention keeps the selected key only (kept position " + std::to_string(kept) +
                  ")" + (ok ? std::string() : ": " + err));
    }
    {
        // ---- GSQ-RCO compatibility: a type those packs carry decodes through the on-demand row path --
        check(gsq_rco_row_decodes(), "a GSQ-RCO pack type (IQ2_XS) decodes through the on-demand row path");
    }
    {
        // ---- the MoE placement planner: tiers fill hottest first, offsets are packed ---------------
        using namespace strata::nemochonk;
        constexpr int64_t MiB = 1024 * 1024;
        std::vector<ExpertFootprint> feet;
        for (int64_t l = 0; l < 2; ++l)
            for (int64_t e = 0; e < 4; ++e)
                feet.push_back({l, e, 100 * MiB, (double) (l * 4 + e)});   // (1,3) is the hottest
        PlacementBudgets b;
        b.vram_bytes = {250 * MiB, 150 * MiB};
        b.ram_pinned_bytes = 150 * MiB;
        b.ram_bytes = 100 * MiB;
        b.nvme_bytes = {250 * MiB};
        b.vram_experts = 3;   // only the three hottest are kept in VRAM
        const PlacementPlan p = plan_expert_placement(feet, b);
        const bool counts = p.tier_count[0] == 3 && p.tier_count[1] == 1 && p.tier_count[2] == 1 &&
                            p.tier_count[3] == 2 && p.tier_count[4] == 1;
        check(counts, "placement: VRAM (capped at 3), then pinned RAM, RAM, NVMe, CPU lane");
        bool packed = true;
        int64_t dev_used[2] = {0, 0}, nvme_used = 0;
        for (const PlacedExpert& e : p.experts) {
            if (e.tier == ExpertTier::kVram) {
                packed = packed && e.offset == dev_used[e.tier_slot];
                dev_used[e.tier_slot] += e.bytes;
            } else if (e.tier == ExpertTier::kNvme) {
                packed = packed && e.offset == nvme_used;
                nvme_used += e.bytes;
            }
        }
        check(packed && dev_used[0] == 200 * MiB && dev_used[1] == 100 * MiB && nvme_used == 200 * MiB,
              "placement: the tier offsets are packed and the devices split 200 / 100 MiB");
        bool hottest_first = false;
        for (const PlacedExpert& e : p.experts) {
            if (e.layer == 1 && e.expert == 3)
                hottest_first = e.tier == ExpertTier::kVram && e.tier_slot == 0 && e.offset == 0;
        }
        check(hottest_first && !p.all_resident, "placement: the hottest expert is first; the CPU lane is not resident");
        const std::string table = placement_table(p);
        check(table.find("CPU lane") != std::string::npos && table.find("dev0") != std::string::npos,
              "placement: the decision table names the tiers and devices");
        PlacementBudgets big;
        big.vram_bytes = {800 * MiB};
        const PlacementPlan all = plan_expert_placement(feet, big);
        check(all.tier_count[0] == 8 && all.all_resident, "placement: everything is VRAM-resident when it fits");
    }
    {
        // ---- the placement cost model: the CPU lane is priced as shared with the copies ------------
        using namespace strata::nemochonk;
        const PlacementCostModel cm;
        const double vram = tier_miss_ms(cm, ExpertTier::kVram, 1 << 30);
        const double ram = tier_miss_ms(cm, ExpertTier::kRamPinned, 1 << 30);
        const double nvme = tier_miss_ms(cm, ExpertTier::kNvme, 1 << 30);
        const double cpu = tier_miss_ms(cm, ExpertTier::kCpuLane, 1 << 30);
        check(vram == 0.0 && ram < nvme && nvme < cpu,
              "cost model: resident < RAM < NVMe spill < the shared CPU lane");
        check(cpu > 1000.0 / cm.cpu_alone_gbps,
              "cost model: the CPU lane is priced above its solo bandwidth (it is shared)");
        PlacementCostModel pf;
        pf.cross_layer_prefetch = true;
        check(tier_miss_ms(pf, ExpertTier::kNvme, 1 << 30) > nvme,
              "cost model: speculative prefetch adds its bandwidth share to the NVMe cost");
    }
#ifdef STRATA_HAVE_NEMOCHONK_CUDA
    {
        // ---- the CUDA forward agrees with the CPU reference on the same weights --------------------
        if (!strata::nemochonk::cuda_available()) {
            std::printf("  %-90s skipped (no CUDA device)\n", "the CUDA forward agrees with the CPU reference");
        } else {
            MapWeights W;
            fill_from_layout(W, g);
            Model cpu(cfg, W);
            std::string err;
            auto gpu = strata::nemochonk::make_cuda_model(cfg, W, 16, err);
            std::vector<float> a, b;
            const bool ok =
                gpu != nullptr && run_tokens(cpu, {3, 1, 4, 2}, a, err) && run_tokens(*gpu, {3, 1, 4, 2}, b, err);
            float worst = 0.0f;
            if (ok)
                for (size_t i = 0; i < a.size(); ++i)
                    worst = std::max(worst, std::fabs(a[i] - b[i]) /
                                               std::max(1.0f, std::max(std::fabs(a[i]), std::fabs(b[i]))));
            std::printf("  CUDA/CPU worst relative logit difference: %.3g\n", (double) worst);
            check(ok && near_vec(a, b, 2e-4f),
                  "the CUDA forward agrees with the CPU reference" + (ok ? std::string() : ": " + err));
        }
    }

    {
        // ---- a placement plan (VRAM, RAM staging, NVMe spill, CPU lane) gives the same logits -----
        if (strata::nemochonk::cuda_available()) {
            using namespace strata::nemochonk;
            MapWeights W;
            fill_from_layout(W, g);
            Model cpu(cfg, W);
            std::vector<ExpertFootprint> feet;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (((g.moe_layer_mask >> l) & 1ull) == 0) continue;
                for (int64_t e = 0; e < g.n_expert; ++e) feet.push_back({l, e, 64 * 1024, 0.0});
            }
            fs::create_directories(tmp.path / "spill");
            PlacementBudgets pb;
            pb.vram_bytes = {64 * 1024};        // one expert: the rest is evicted
            pb.ram_pinned_bytes = 64 * 1024;    // staged...
            pb.nvme_bytes = {64 * 1024};        // ...then spilled
            pb.nvme_dirs = {(tmp.path / "spill").string()};
            const PlacementPlan plan = plan_expert_placement(feet, pb);
            std::string err;
            auto gpu = make_cuda_model(cfg, W, 16, err, &plan);
            std::vector<float> a, b;
            const bool ok = gpu != nullptr && run_tokens(cpu, {3, 1, 4, 2}, a, err) &&
                            run_tokens(*gpu, {3, 1, 4, 2}, b, err);
            check(ok && near_vec(a, b, 2e-4f),
                  "a placement plan (VRAM/RAM/NVMe/CPU lane) gives the same logits" +
                      (ok ? std::string() : ": " + err));
            PlacementPlan plan2 = plan;
            plan2.adaptive_cache = true;
            plan2.cross_layer_prefetch = true;
            auto gpu2 = make_cuda_model(cfg, W, 16, err, &plan2);
            std::vector<float> c;
            const bool ok2 = gpu2 != nullptr && run_tokens(*gpu2, {3, 1, 4, 2}, c, err);
            check(ok2 && near_vec(a, c, 2e-4f),
                  "the adaptive cache policy and prefetch keep the same logits" +
                      (ok2 ? std::string() : ": " + err));
        }
    }
#endif
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
