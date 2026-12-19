// tests/muse_glimmer/muse_glimmer_test.cpp - Muse-Glimmer 1.5 30B's reader and CPU forward on synthetic
// GGUFs: no model, no GPU.
//
// Checked:
//   * the architecture guard accepts the published header's metadata and refuses a missing key and a
//     sliding-window pattern that is not 3 sliding : 1 full;
//   * geometry_from_gguf reads the published values (52 layers, hidden 6656, 32 Q / 2 KV x 128, FFN
//     19968, window 2048 -> qsa_interval 4, rms eps 1e-5, vocab 202048) and the layer split is
//     [sliding, sliding, sliding, full] x 13;
//   * the layout table names exactly the published file's 731 tensors (14 a layer + 3 global); when the
//     real header fixture is available (MUSE_GLIMMER_GGUF_HEAD=path) every name and shape is compared
//     with it; a 4-D padded shape passes, a wrong shape / a missing tensor / an unnamed tensor is refused;
//   * the forward on a tiny model: finite, deterministic, causal logits; the sliding-window mask
//     (attends); the window and the rope base really change the answer; the head's softcap and scale
//     against a hand computation; a missing tensor is refused, naming it.
#include "forward.hpp"
#include "muse_glimmer_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::muse_glimmer::Config;
using strata::muse_glimmer::Mat;
using strata::muse_glimmer::Model;
using strata::muse_glimmer::WeightSource;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
               ("strata-muse-glimmer-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- a synthetic GGUF writer (F32 tensors; integer, boolean and string metadata arrays) --------------
struct Kv {
    std::string key;
    uint32_t type = 8;   // GGUF value type: 8 string, 4 u32, 6 f32, 9 array
    std::string s;
    uint64_t u = 0;
    float f = 0;
    uint32_t elem = 4;   // arrays: 4 u32, 7 bool, 8 string
    std::vector<uint64_t> arr;
    std::vector<std::string> sarr;
};
Kv str(const std::string& k, const std::string& v) { Kv r; r.key = k; r.s = v; return r; }
Kv u32(const std::string& k, uint64_t v) { Kv r; r.key = k; r.type = 4; r.u = v; return r; }
Kv f32(const std::string& k, float v) { Kv r; r.key = k; r.type = 6; r.f = v; return r; }
Kv u32s(const std::string& k, std::vector<uint64_t> v) { Kv r; r.key = k; r.type = 9; r.elem = 4; r.arr = std::move(v); return r; }
Kv bools(const std::string& k, std::vector<uint64_t> v) { Kv r; r.key = k; r.type = 9; r.elem = 7; r.arr = std::move(v); return r; }
Kv strs(const std::string& k, std::vector<std::string> v) { Kv r; r.key = k; r.type = 9; r.elem = 8; r.sarr = std::move(v); return r; }

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> values;
};

void write_gguf(const fs::path& path, const std::vector<Kv>& kv, const std::vector<Tensor>& ts) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(0x46554747u);
    put32(3);
    put64(ts.size());
    put64(kv.size());
    for (const auto& k : kv) {
        puts(k.key);
        put32(k.type);
        if (k.type == 8) {
            puts(k.s);
        } else if (k.type == 4) {
            const uint32_t v = (uint32_t) k.u;
            put(&v, 4);
        } else if (k.type == 6) {
            put(&k.f, 4);
        } else if (k.type == 9 && k.elem == 4) {
            put32(4);
            put64(k.arr.size());
            for (uint64_t x : k.arr) put32((uint32_t) x);
        } else if (k.type == 9 && k.elem == 7) {
            put32(7);
            put64(k.arr.size());
            for (uint64_t x : k.arr) {
                const uint8_t v = x != 0 ? 1 : 0;
                put(&v, 1);
            }
        } else if (k.type == 9 && k.elem == 8) {
            put32(8);
            put64(k.sarr.size());
            for (const auto& x : k.sarr) puts(x);
        } else {
            throw std::runtime_error("test fixture: unsupported metadata type");
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t at = 0;
    for (const auto& t : ts) {
        uint64_t n = 1;
        for (uint64_t d : t.shape) n *= d;
        if (n != t.values.size()) throw std::runtime_error("test fixture: " + t.name + "'s values are not its shape");
        const uint64_t bytes = n * 4;
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(0);   // F32
        put64(at);
        offsets.push_back(at);
        at = (at + bytes + 31) / 32 * 32;
    }
    const uint64_t data_start = (b.size() + 31) / 32 * 32;
    b.resize((size_t) data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.resize((size_t) (data_start + offsets[i]), 0);
        put(ts[i].values.data(), ts[i].values.size() * sizeof(float));
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("test fixture: cannot write " + path.string());
}

// ---- Muse-Glimmer metadata: the published values, or a tiny model's ---------------------------------
struct Dims {
    uint64_t blocks, embd, heads, kv, head_dim, ff, window;
};
const Dims kReal = {52, 6656, 32, 2, 128, 19968, 2048};
const uint64_t kRealVocab = 202048;
const Dims kTiny = {8, 8, 2, 1, 4, 16, 2};
const uint64_t kTinyVocab = 8;

std::vector<Kv> metadata(const Dims& d, uint64_t vocab, bool with_pattern = true, bool pattern_ok = true) {
    const std::string p = "muse-glimmer.";
    std::vector<Kv> kv = {str("general.architecture", "muse-glimmer"),
                          u32(p + "block_count", d.blocks),
                          u32(p + "context_length", 1048576),
                          u32(p + "embedding_length", d.embd),
                          u32(p + "feed_forward_length", d.ff),
                          u32(p + "attention.head_count", d.heads),
                          u32(p + "attention.head_count_kv", d.kv),
                          u32(p + "attention.key_length", d.head_dim),
                          u32(p + "attention.value_length", d.head_dim),
                          u32(p + "attention.sliding_window", d.window),
                          f32(p + "rope.freq_base", 500000.0f),
                          f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
                          f32(p + "final_logit_softcapping", 20.0f),
                          f32(p + "logit_scale", 0.1961161345243454f)};
    if (with_pattern) {
        std::vector<uint64_t> pat(d.blocks);
        for (uint64_t l = 0; l < d.blocks; ++l) pat[l] = pattern_ok ? (l % 4 != 3) : (l % 4 != 1);
        kv.push_back(bools(p + "attention.sliding_window_pattern", pat));
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(strs("tokenizer.ggml.tokens", tokens));
    return kv;
}

strata::core::ModelGeometry geometry_of(const fs::path& p) {
    const strata::GgufFile f(p.string());
    strata::core::ModelGeometry g;
    int64_t k = 0;
    std::string err;
    if (!strata::core::geometry_from_gguf(f, g, k, err)) throw std::runtime_error("geometry: " + err);
    return g;
}

/// The tensors the layout table of `g` names, as F32 fixtures with deterministic values.
std::vector<Tensor> tensors_of(const strata::core::ModelGeometry& g) {
    std::vector<Tensor> ts;
    uint32_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        Tensor t;
        t.name = name;
        uint64_t n = 1;
        for (int64_t d : shape) {
            t.shape.push_back((uint64_t) d);
            n *= (uint64_t) d;
        }
        uint32_t s = seed++ * 2654435761u + 1u;
        t.values.resize((size_t) n);
        for (float& v : t.values) {
            s = s * 1664525u + 1013904223u;
            v = (float) ((s >> 8) & 0xffff) / 32768.0f - 1.0f;
        }
        ts.push_back(std::move(t));
    };
    for (const auto& w : strata::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

// ---- the tensor directory of a GGUF header, without its payloads ----------------------------------
// (GgufFile refuses a file whose tensor payloads are not all inside it; the real header fixture is a
// 32 MB head of a 21 GB file, so the test reads its directory the way the Python header dump does.)
struct HeaderTensor {
    std::string name;
    std::vector<uint64_t> shape;
};
std::vector<HeaderTensor> read_directory(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    auto u32 = [&] { uint32_t v = 0; f.read((char*) &v, 4); return v; };
    auto u64 = [&] { uint64_t v = 0; f.read((char*) &v, 8); return v; };
    auto skip_str = [&] { const uint64_t n = u64(); f.seekg((std::streamoff) n, std::ios::cur); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
        static const int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (t < 13) {
            if (t == 8) skip_str();
            else if (t == 9) {
                const uint32_t elem = u32();
                const uint64_t n = u64();
                for (uint64_t i = 0; i < n; ++i) skip_val(elem);
            } else {
                f.seekg(sizes[t], std::ios::cur);
            }
        } else {
            throw std::runtime_error("gguf header: unknown metadata type " + std::to_string(t));
        }
    };
    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
    (void) u32();
    const uint64_t nt = u64(), nkv = u64();
    for (uint64_t i = 0; i < nkv; ++i) {
        skip_str();
        skip_val(u32());
    }
    std::vector<HeaderTensor> out;
    for (uint64_t i = 0; i < nt; ++i) {
        HeaderTensor t;
        const uint64_t n = u64();
        t.name.resize((size_t) n);
        f.read(t.name.data(), (std::streamsize) n);
        const uint32_t nd = u32();
        for (uint32_t j = 0; j < nd; ++j) t.shape.push_back(u64());
        (void) u32();
        (void) u64();
        out.push_back(std::move(t));
    }
    return out;
}

// ---- an in-memory WeightSource over the layout table ------------------------------------------------
class MapWeights final : public WeightSource {
public:
    std::map<std::string, Tensor> mats;
    std::map<std::string, std::vector<float>> vecs;

    Mat mat(const std::string& name) const override {
        const auto it = mats.find(name);
        if (it == mats.end()) return {};
        Mat m;
        m.rows = (int64_t) it->second.shape[1];
        m.cols = (int64_t) it->second.shape[0];
        const float* p = it->second.values.data();
        const int64_t cols = m.cols;
        m.row = [p, cols](int64_t r) { return p + r * cols; };
        return m;
    }
    const float* vec(const std::string& name, int64_t n) const override {
        const auto it = vecs.find(name);
        if (it == vecs.end() || (int64_t) it->second.size() != n) return nullptr;
        return it->second.data();
    }

    /// Adds the tensor a layout entry names: a 1-D entry (a norm) is a vector, the rest a matrix.
    void add(const std::string& name, const std::vector<int64_t>& shape, uint32_t seed) {
        uint32_t s = seed * 2654435761u + 1u;
        auto next = [&s] {
            s = s * 1664525u + 1013904223u;
            return (float) ((s >> 8) & 0xffff) / 32768.0f - 1.0f;
        };
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<float> v((size_t) n);
        for (float& f : v) f = 0.25f * next();
        if (shape.size() == 1) {
            vecs[name] = std::move(v);
        } else {
            Tensor t;
            t.shape = {(uint64_t) shape[0], (uint64_t) (n / shape[0])};
            t.values = std::move(v);
            mats[name] = std::move(t);
        }
    }
    void set(const std::string& name, int64_t rows, int64_t cols, const std::vector<float>& v) {
        Tensor t;
        t.shape = {(uint64_t) cols, (uint64_t) rows};
        t.values = v;
        mats[name] = std::move(t);
    }
    void setvec(const std::string& name, const std::vector<float>& v) { vecs[name] = v; }
};

void fill_from_layout(MapWeights& W, const strata::core::ModelGeometry& g) {
    uint32_t seed = 1;
    for (const auto& w : strata::core::global_tensors(g)) W.add(w.name, w.shape, seed++);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) W.add("blk." + std::to_string(l) + "." + w.name, w.shape, seed++);
}

Config tiny_config(const fs::path& dir) {
    const fs::path p = dir / "muse-glimmer-tiny-meta.gguf";
    write_gguf(p, metadata(kTiny, kTinyVocab), {});
    const strata::GgufFile f(p.string());
    Config cfg;
    std::string err;
    if (!strata::muse_glimmer::config_from_gguf(f, cfg, err)) throw std::runtime_error("config: " + err);
    return cfg;
}

std::string tn(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

void set_identity(MapWeights& W, const std::string& name, int64_t n) {
    std::vector<float> v((size_t) (n * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) v[(size_t) (i * n + i)] = 1.0f;
    W.set(name, n, n, v);
}

/// Every matrix zero, every norm weight one: a test then sets only what it computes.
void zero_all(MapWeights& W) {
    for (auto& kv : W.mats) std::fill(kv.second.values.begin(), kv.second.values.end(), 0.0f);
    for (auto& kv : W.vecs) std::fill(kv.second.begin(), kv.second.end(), 1.0f);
}

void rms_inplace(std::vector<float>& x, const std::vector<float>& w, float eps) {
    double s = 0.0;
    for (float v : x) s += (double) v * v;
    const float r = 1.0f / std::sqrt((float) (s / (double) x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * r * w[i];
}

/// The weights as GGUF tensors of F32 payloads (for --emit-model: a tiny file the runner can load).
std::vector<Tensor> fixture_tensors(const MapWeights& W) {
    std::vector<Tensor> ts;
    for (const auto& kv : W.mats) ts.push_back({kv.first, kv.second.shape, kv.second.values});
    for (const auto& kv : W.vecs) ts.push_back({kv.first, {(uint64_t) kv.second.size()}, kv.second});
    return ts;
}

bool run_tokens(strata::muse_glimmer::Runner& m, const std::vector<int64_t>& toks, std::vector<float>& last,
                std::string& err) {
    for (int64_t t : toks)
        if (!m.step(t, last, err)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 3 && std::string(argv[1]) == "--emit-model") {
        // a tiny muse-glimmer GGUF of real F32 values, for the runner (strata-muse-glimmer --model FILE ...)
        TempDir tmp;
        const Config cfg = tiny_config(tmp.path);
        MapWeights W;
        fill_from_layout(W, cfg.g);
        write_gguf(argv[2], metadata(kTiny, kTinyVocab), fixture_tensors(W));
        std::printf("wrote %s\n", argv[2]);
        return 0;
    }
    std::printf("muse_glimmer_test\n");
    try {
    TempDir d;
    const fs::path real_meta = d.path / "real-meta.gguf";
    write_gguf(real_meta, metadata(kReal, kRealVocab), {});

    // ---- the guard and the geometry of the published metadata --------------------------------------
    strata::core::ModelGeometry g;
    {
        const strata::GgufFile f(real_meta.string());
        check(strata::model_family(f) == strata::ModelFamily::MuseGlimmer &&
                  strata::model_family_from_arch("muse-glimmer") == strata::ModelFamily::MuseGlimmer,
              "model_family: muse-glimmer");
        check(strata::check_architecture(f).empty(), "the architecture guard accepts the published metadata");
        const std::string why = strata::check_engine_architecture(f);
        check(why.find("strata-muse-glimmer") != std::string::npos,
              "the engine guard names the family's own module instead of Flash-Next's path: " + why);
        g = geometry_of(real_meta);
    }
    check(g.family == strata::ModelFamily::MuseGlimmer && g.n_layers == 52 && g.n_embd == 6656 &&
              g.n_head == 32 && g.n_head_kv == 2 && g.head_dim == 128 && g.n_ff == 19968 &&
              g.qsa_interval == 4 && g.n_vocab == 202048,
          "geometry: 52 layers, hidden 6656, 32 Q / 2 KV x 128, FFN 19968, interval 4, vocab 202048");
    check(std::fabs(g.rms_eps - 1e-5) < 1e-12, "geometry: rms epsilon 1e-5");
    check(g.n_qsa_layers() == 13 && !strata::core::is_qsa_layer(g, 2) && strata::core::is_qsa_layer(g, 3) &&
              !strata::core::is_qsa_layer(g, 4) && strata::core::is_qsa_layer(g, 7) &&
              !strata::core::is_qsa_layer(g, 50) && strata::core::is_qsa_layer(g, 51),
          "the split is [sliding, sliding, sliding, full] x 13: 13 full layers, the last layer full");

    // ---- the tensor inventory: the published 731 tensors ------------------------------------------
    {
        static const char* const kLayer[] = {
            "attn_gate.weight", "attn_k.weight", "attn_k_norm.weight", "attn_norm.weight", "attn_output.weight",
            "attn_q.weight", "attn_q_norm.weight", "attn_v.weight", "ffn_down.weight", "ffn_gate.weight",
            "ffn_norm.weight", "ffn_up.weight", "post_attention_norm.weight", "post_ffw_norm.weight"};
        static const char* const kGlobal[] = {"output.weight", "output_norm.weight", "token_embd.weight"};
        std::set<std::string> want_global(kGlobal, kGlobal + 3), got_global;
        for (const auto& w : strata::core::global_tensors(g)) got_global.insert(w.name);
        check(got_global == want_global, "the global tensors are the published three (token_embd, output, output_norm)");
        std::set<std::string> want_layer(kLayer, kLayer + 14);
        bool every_layer = true;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            std::set<std::string> got;
            for (const auto& w : strata::core::layer_tensors(g, l)) got.insert(w.name);
            every_layer = every_layer && got == want_layer;
        }
        check(every_layer, "each of the 52 layers carries exactly the published fourteen tensors");
        // the real header, when the caller has it: every name and shape of the file against the table
        const char* env = std::getenv("MUSE_GLIMMER_GGUF_HEAD");
        if (env != nullptr && *env != '\0') {
            std::map<std::string, std::vector<uint64_t>> from_file, from_table;
            for (const HeaderTensor& t : read_directory(env)) {
                std::vector<uint64_t> s = t.shape;
                while (s.size() > 1 && s.back() == 1) s.pop_back();
                from_file[t.name] = s;
            }
            auto want = [&](const std::string& name, const std::vector<int64_t>& shape) {
                from_table[name] = std::vector<uint64_t>(shape.begin(), shape.end());
            };
            for (const auto& w : strata::core::global_tensors(g)) want(w.name, w.shape);
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (const auto& w : strata::core::layer_tensors(g, l)) want("blk." + std::to_string(l) + "." + w.name, w.shape);
            check(from_file == from_table,
                  "the real header's " + std::to_string(from_file.size()) + " tensors match the table by name and shape");
        } else {
            std::printf("  (the real header fixture is not set: MUSE_GLIMMER_GGUF_HEAD; skipped)\n");
        }
    }

    // ---- the layout check on a tiny file, and its refusals -----------------------------------------
    {
        Config cfg = tiny_config(d.path);
        const auto& gt = cfg.g;
        const std::vector<Tensor> base = tensors_of(gt);
        auto layout_err = [&](void (*mutate)(std::vector<Tensor>&)) -> std::string {
            std::vector<Tensor> ts = base;
            if (mutate) mutate(ts);
            const fs::path model = d.path / "muse-glimmer-tiny.gguf";
            write_gguf(model, metadata(kTiny, kTinyVocab), ts);
            const strata::GgufModel m({model.string()});
            std::string err;
            size_t n = 0;
            if (!strata::core::check_gguf_layout(m, gt, err, &n)) return err;
            return {};
        };
        const std::string ok = layout_err(nullptr);
        check(ok.empty(), "a complete tiny muse-glimmer file passes its layout" + (ok.empty() ? std::string() : ": " + ok));
        const std::string padded = layout_err([](std::vector<Tensor>& ts) {
            for (auto& t : ts) t.shape.push_back(1);   // AtomicChat's converter writes four dimensions
        });
        check(padded.empty(), "trailing 1 dimensions (the converter's 4-D shapes) are accepted" +
                                  (padded.empty() ? std::string() : ": " + padded));
        std::string e = layout_err([](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.1.ffn_up.weight") {
                    t.shape[1] += 1;   // one more output row
                    t.values.resize(t.values.size() + t.shape[0]);
                }
        });
        check(e.find("blk.1.ffn_up.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        e = layout_err([](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.2.attn_k_norm.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.2.attn_k_norm.weight", "a missing tensor is refused");
        e = layout_err([](std::vector<Tensor>& ts) { ts.push_back({"blk.0.unknown.weight", {4}, {0.f, 0.f, 0.f, 0.f}}); });
        check(e.find("blk.0.unknown.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the table does not name is refused (the table is complete)");
    }

    // ---- the guard's refusals ---------------------------------------------------------------------
    {
        write_gguf(d.path / "no-pattern.gguf", metadata(kReal, 8, /*with_pattern*/ false), {});
        const strata::GgufFile f((d.path / "no-pattern.gguf").string());
        check(strata::check_architecture(f).find("sliding_window_pattern") != std::string::npos,
              "a file without the sliding-window pattern is refused, naming the key");
        write_gguf(d.path / "bad-pattern.gguf", metadata(kReal, 8, true, /*pattern_ok*/ false), {});
        const strata::GgufFile b((d.path / "bad-pattern.gguf").string());
        check(strata::check_architecture(b).find("sliding_window_pattern[1]") != std::string::npos,
              "a pattern that is not 3 sliding : 1 full is refused, naming the layer");
    }

    // ---- the sliding-window mask ------------------------------------------------------------------
    {
        check(strata::muse_glimmer::attends(g, 0, 5000, 2953, 2048) && !strata::muse_glimmer::attends(g, 0, 5000, 2952, 2048),
              "a sliding layer sees the last 2048 keys: 2953..5000, not 2952");
        check(strata::muse_glimmer::attends(g, 3, 5000, 0, 2048),
              "a full-attention layer sees every earlier key");
        check(!strata::muse_glimmer::attends(g, 3, 5000, 5001, 2048),
              "no layer sees the future");
    }

    // ---- the forward on a tiny model ---------------------------------------------------------------
    {
        Config cfg = tiny_config(d.path);
        const auto& gt = cfg.g;
        MapWeights W;
        fill_from_layout(W, gt);
        Model m0(cfg, W);
        std::vector<float> a, b;
        std::string err;
        const bool ran = run_tokens(m0, {3, 1, 4, 2, 5}, a, err);
        check(ran, "the full stack runs" + (ran ? std::string() : ": " + err));
        bool finite = !a.empty();
        for (float v : a) finite = finite && std::isfinite(v);
        check(finite, "every logit is finite");
        Model m1(cfg, W);
        run_tokens(m1, {3, 1, 4, 2, 5}, b, err);
        check(a == b, "the same tokens give the same logits (deterministic)");
        Model m2(cfg, W), m3(cfg, W);
        std::vector<float> e1, e2;
        run_tokens(m2, {3, 1, 4}, e1, err);
        run_tokens(m3, {3, 1, 4}, e2, err);
        const bool same_prefix = e1 == e2;
        m2.step(2, a, err);
        m3.step(5, b, err);
        check(same_prefix && a != b, "a later token does not change an earlier token's logits");
    }
    {
        // the sliding window really bounds the attention: the same weights, a window of 2 against one
        // wider than the sequence, give different logits after five tokens
        Config narrow = tiny_config(d.path);
        Config wide = narrow;
        narrow.sliding_window = 2;
        wide.sliding_window = 1000;
        MapWeights W;
        fill_from_layout(W, narrow.g);
        Model m0(narrow, W), m1(wide, W);
        std::vector<float> a, b;
        std::string err;
        run_tokens(m0, {3, 1, 4, 2, 5}, a, err);
        run_tokens(m1, {3, 1, 4, 2, 5}, b, err);
        check(a != b, "the sliding window changes the answer (window 2 vs 1000)");
        // and the rope base changes it too (the rotation is applied)
        Config spun = wide;
        spun.rope_base = 10000.0;
        Model m2(spun, W);
        std::vector<float> c;
        run_tokens(m2, {3, 1, 4, 2, 5}, c, err);
        check(b != c, "rope.freq_base changes the answer (500000 vs 10000)");
    }
    {
        // the head by hand: every matrix zero, norms one, output = I, a known embedding:
        // logits = softcap(rms(e)) * logit_scale
        Config cfg = tiny_config(d.path);
        const auto& gt = cfg.g;
        MapWeights W;
        fill_from_layout(W, gt);
        zero_all(W);
        std::vector<float> e((size_t) gt.n_embd);
        for (int64_t i = 0; i < gt.n_embd; ++i) e[(size_t) i] = 0.5f + 0.25f * (float) i;
        std::vector<float> emb((size_t) (gt.n_vocab * gt.n_embd), 0.0f);
        std::copy(e.begin(), e.end(), emb.begin() + (ptrdiff_t) (1 * gt.n_embd));
        W.set("token_embd.weight", gt.n_vocab, gt.n_embd, emb);
        set_identity(W, "output.weight", gt.n_embd);   // kTinyVocab == kTiny embd
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(1, logits, err);
        std::vector<float> want = e;
        rms_inplace(want, std::vector<float>((size_t) gt.n_embd, 1.0f), cfg.rms_eps);
        for (float& t : want) t = cfg.logit_softcap * std::tanh(t / cfg.logit_softcap) * cfg.logit_scale;
        check(ok && near_vec(logits, want),
              "the head: output_norm, the projection, softcap(tanh(x/20)*20) then the logit scale" +
                  (ok ? std::string() : ": " + err));
    }
    {
        // a missing tensor is refused, naming it
        Config cfg = tiny_config(d.path);
        MapWeights W;
        fill_from_layout(W, cfg.g);
        W.mats.erase(tn(2, "ffn_down.weight"));
        Model m(cfg, W);
        std::vector<float> logits;
        std::string err;
        const bool ok = m.step(1, logits, err);
        check(!ok && err.find("blk.2.ffn_down.weight") != std::string::npos,
              "a missing tensor is refused, naming it: " + err);
    }
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
    {
        // ---- GPU parity: the same tiny model on every visible CUDA device against the CPU reference ----
        const std::vector<strata::muse_glimmer::CudaDevice> devices = strata::muse_glimmer::cuda_devices();
        check(!devices.empty(), "a CUDA device is visible to this build");
        int only = -1;
        if (const char* e = std::getenv("STRATA_MUSE_GLIMMER_DEVICE")) only = std::atoi(e);
        for (const strata::muse_glimmer::CudaDevice& dev : devices) {
            if (only >= 0 && dev.index != only) continue;
            const std::string label = "CUDA device " + std::to_string(dev.index) + " (" + dev.name + ", sm_" +
                                      std::to_string(dev.compute_major) + std::to_string(dev.compute_minor) + ")";
            Config cfg = tiny_config(d.path);
            MapWeights W;
            fill_from_layout(W, cfg.g);
            const std::vector<int64_t> toks = {3, 1, 4, 2, 5, 0, 6};
            Model cpu(cfg, W);
            std::vector<float> want;
            std::string err;
            const bool ran_cpu = run_tokens(cpu, toks, want, err);
            std::unique_ptr<strata::muse_glimmer::Runner> gpu =
                strata::muse_glimmer::make_cuda_model(cfg, W, dev.index, err);
            if (!gpu) {
                check(false, label + ": " + err);
                continue;
            }
            std::vector<float> got;
            const bool ran_gpu = run_tokens(*gpu, toks, got, err);
            const bool same_size = ran_cpu && ran_gpu && want.size() == got.size();
            double worst = 0.0;
            if (same_size)
                for (size_t i = 0; i < want.size(); ++i) {
                    const double scale = std::max(1.0, std::max(std::fabs((double) want[i]), std::fabs((double) got[i])));
                    worst = std::max(worst, std::fabs((double) want[i] - (double) got[i]) / scale);
                }
            char num[32];
            std::snprintf(num, sizeof num, "%.3g", worst);
            check(same_size && worst < 5e-4,
                  label + ": worst relative logit difference against the CPU reference " + num +
                      (same_size ? std::string() : ": " + err));
            std::unique_ptr<strata::muse_glimmer::Runner> gpu2 =
                strata::muse_glimmer::make_cuda_model(cfg, W, dev.index, err);
            std::vector<float> again;
            check(gpu2 && run_tokens(*gpu2, toks, again, err) && again == got, label + ": deterministic");
        }
    }
#endif
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
