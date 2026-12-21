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
#include "placement.hpp"
#include "muse_split.hpp"
#include "muse_dse1.hpp"
#include "muse_index.hpp"

#include "strata/quant/dequant.hpp"

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
#include <cuda_runtime.h>

#include "strata/kernels/iq_kernels.hpp"
#endif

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
    std::vector<float> values;       // an F32 tensor's values
    uint32_t type = 0;              // 0 F32, else a ggml type id (the raw blocks below)
    std::vector<uint8_t> raw;       // a non-F32 tensor's blocks as stored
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
    std::vector<uint64_t> offsets, sizes;
    uint64_t at = 0;
    for (const auto& t : ts) {
        uint64_t n = 1;
        for (uint64_t d : t.shape) n *= d;
        const uint64_t bytes = t.type == 0 ? n * 4 : (uint64_t) t.raw.size();
        if (t.type == 0 && n != t.values.size()) throw std::runtime_error("test fixture: " + t.name + "'s values are not its shape");
        if (t.type != 0 && t.raw.empty()) throw std::runtime_error("test fixture: " + t.name + " has no blocks");
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(at);
        offsets.push_back(at);
        sizes.push_back(bytes);
        at = (at + bytes + 31) / 32 * 32;
    }
    const uint64_t data_start = (b.size() + 31) / 32 * 32;
    b.resize((size_t) data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.resize((size_t) (data_start + offsets[i]), 0);
        if (ts[i].type == 0) put(ts[i].values.data(), ts[i].values.size() * sizeof(float));
        else put(ts[i].raw.data(), ts[i].raw.size());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("test fixture: cannot write " + path.string());
}

// ---- quantized blocks for the fixture: Q8_0 and Q5_K -------------------------------------------------
uint16_t f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

float half_value(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = std::ldexp((float) m, -24);
        return (s != 0) ? -v : v;
    }
    const uint32_t bits = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// F16 blocks (2 bytes a value, ggml type 1).
std::vector<uint8_t> f16_blocks(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = f16_bits(v[i]);
        std::memcpy(out.data() + 2 * i, &h, 2);
    }
    return out;
}

/// Q8_0 blocks ({half d; int8 qs[32]}): d = amax / 127, q = round(x / d).
std::vector<uint8_t> q8_0_blocks(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    for (size_t b = 0; b + 32 <= v.size(); b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b + (size_t) j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h = f16_bits(d);
        out.insert(out.end(), (const uint8_t*) &h, (const uint8_t*) &h + 2);
        for (int j = 0; j < 32; ++j) out.push_back((uint8_t) (int8_t) std::lround(v[b + (size_t) j] * id));
    }
    return out;
}

/// Q5_K blocks (176 bytes a 256 values): d = dmin = 1/16, every 6-bit scale 1 and every 6-bit min 8, so a value
/// is (q - 8) / 16 with q its 5-bit code: q = clamp(round(16 v + 8), 0, 31).  The layout is ggml's
/// (strata-quant-common.h block_q5_K: dm, scales[12], qh[32], qs[128]), as dequant_q5_K reads it.
std::vector<uint8_t> q5_K_blocks(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    for (size_t b = 0; b + 256 <= v.size(); b += 256) {
        uint8_t q[256];
        for (int i = 0; i < 256; ++i) {
            const long r = std::lround(v[b + (size_t) i] * 16.0f + 8.0f);
            q[i] = (uint8_t) std::min(31L, std::max(0L, r));
        }
        const uint8_t scales[12] = {1, 1, 1, 1, 8, 8, 8, 8, 0x81, 0x81, 0x81, 0x81};
        uint8_t qh[32] = {}, qs[128] = {};
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 32; ++l) {
                const uint8_t lo = q[64 * j + l], hi = q[64 * j + 32 + l];
                qs[32 * j + l] = (uint8_t) ((lo & 0xF) | (hi << 4));
                if (lo & 0x10) qh[l] |= (uint8_t) (1u << (2 * j));
                if (hi & 0x10) qh[l] |= (uint8_t) (1u << (2 * j + 1));
            }
        const uint16_t d = f16_bits(1.0f / 16.0f);
        out.insert(out.end(), (const uint8_t*) &d, (const uint8_t*) &d + 2);
        out.insert(out.end(), (const uint8_t*) &d, (const uint8_t*) &d + 2);
        out.insert(out.end(), scales, scales + 12);
        out.insert(out.end(), qh, qh + 32);
        out.insert(out.end(), qs, qs + 128);
    }
    return out;
}

// ---- Muse-Glimmer metadata: the published values, or a tiny model's ---------------------------------
struct Dims {
    uint64_t blocks, embd, heads, kv, head_dim, ff, window;
};
const Dims kReal = {52, 6656, 32, 2, 128, 19968, 2048};
const uint64_t kRealVocab = 202048;
const Dims kTiny = {8, 8, 2, 1, 4, 16, 2};
const uint64_t kTinyVocab = 8;

std::vector<Kv> metadata(const Dims& d, uint64_t vocab, bool with_pattern = true, bool pattern_ok = true,
                         uint64_t experts = 0, uint64_t used = 0) {
    const std::string p = "muse-glimmer.";
    std::vector<Kv> kv = {str("general.architecture", "muse-glimmer"),
                          u32(p + "block_count", d.blocks),
                          u32(p + "context_length", 1048576),
                          u32(p + "embedding_length", d.embd)};
    if (experts > 0) {   // the expertified FFN: no dense feed_forward_length
        kv.push_back(u32(p + "expert_count", experts));
        kv.push_back(u32(p + "expert_used_count", used));
        kv.push_back(u32(p + "expert_feed_forward_length", d.ff));
    } else {
        kv.push_back(u32(p + "feed_forward_length", d.ff));
    }
    kv.insert(kv.end(), {u32(p + "attention.head_count", d.heads),
                          u32(p + "attention.head_count_kv", d.kv),
                          u32(p + "attention.key_length", d.head_dim),
                          u32(p + "attention.value_length", d.head_dim),
                          u32(p + "attention.sliding_window", d.window),
                          f32(p + "rope.freq_base", 500000.0f),
                          f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
                          f32(p + "final_logit_softcapping", 20.0f),
                          f32(p + "logit_scale", 0.1961161345243454f)});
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
        if (it == mats.end()) {
            // a 1-D tensor (a norm) reads as one row, as the GGUF-backed source gives it
            const auto vit = vecs.find(name);
            if (vit == vecs.end()) return {};
            Mat m;
            m.rows = 1;
            m.cols = (int64_t) vit->second.size();
            const float* p = vit->second.data();
            m.row = [p](int64_t) { return p; };
            return m;
        }
        const Tensor& t = it->second;
        Mat m;
        m.rows = (int64_t) t.shape[1];
        m.cols = (int64_t) t.shape[0];
        if (t.type != 0) {
            // the raw blocks (the GPU path) and rows dequantized on demand (the CPU reference's view)
            m.raw = t.raw.data();
            m.raw_type = t.type;
            m.raw_row_bytes = t.raw.size() / (size_t) std::max<int64_t>(m.rows, 1);
            const uint8_t* base = t.raw.data();
            const size_t rb = m.raw_row_bytes;
            const int64_t cols = m.cols;
            const uint32_t type = t.type;
            auto scratch = std::make_shared<std::vector<float>>((size_t) cols);
            m.row = [base, rb, cols, type, scratch](int64_t r) -> const float* {
                const uint8_t* src = base + (size_t) r * rb;
                if (type == 1) {   // F16: the runner decodes it itself (strata::quant has no F16 dequant)
                    for (int64_t i = 0; i < cols; ++i) {
                        uint16_t h;
                        std::memcpy(&h, src + 2 * i, 2);
                        (*scratch)[(size_t) i] = half_value(h);
                    }
                    return scratch->data();
                }
                if (!strata::quant::dequant_row((strata::quant::Type) type, src, scratch->data(), cols))
                    throw std::runtime_error("test fixture: a block row did not dequantize");
                return scratch->data();
            };
            return m;
        }
        const float* p = t.values.data();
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
            t.name = name;
            t.shape = {(uint64_t) shape[0], (uint64_t) (n / shape[0])};
            t.values = std::move(v);
            mats[name] = std::move(t);
        }
    }
    void set(const std::string& name, int64_t rows, int64_t cols, const std::vector<float>& v) {
        Tensor t;
        t.name = name;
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

/// Turns a fixture matrix into blocks: F16 (type 1), Q8_0 (type 8) or Q5_K (type 13).
void quantize(MapWeights& W, const std::string& name, uint32_t type) {
    Tensor& t = W.mats.at(name);
    t.raw = type == 1 ? f16_blocks(t.values) : type == 8 ? q8_0_blocks(t.values) : q5_K_blocks(t.values);
    if (t.raw.empty()) throw std::runtime_error("test fixture: " + name + " did not quantize");
    t.type = type;
    t.values.clear();
}

const Dims kTinyQ = {8, 256, 8, 2, 32, 256, 2};   // 256-wide rows: a multiple of both types' blocks
const uint64_t kTinyQVocab = 256;

/// The quantized tiny model: Q8_0 attn_q / ffn_down / embedding, Q5_K ffn_gate / ffn_up / output, the rest F32.
Config quantized_tiny(const fs::path& dir, MapWeights& W) {
    const fs::path meta = dir / "muse-glimmer-tinyq-meta.gguf";
    write_gguf(meta, metadata(kTinyQ, kTinyQVocab), {});
    const strata::GgufFile f(meta.string());
    Config cfg;
    std::string err;
    if (!strata::muse_glimmer::config_from_gguf(f, cfg, err)) throw std::runtime_error("config: " + err);
    fill_from_layout(W, cfg.g);
    auto name = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    for (int64_t l = 0; l < cfg.g.n_layers; ++l) {
        quantize(W, name(l, "attn_q.weight"), 8);      // Q8_0
        quantize(W, name(l, "ffn_gate.weight"), 13);   // Q5_K
        quantize(W, name(l, "ffn_up.weight"), 13);
        quantize(W, name(l, "ffn_down.weight"), 8);
    }
    for (int64_t l = 0; l < cfg.g.n_layers; ++l) quantize(W, name(l, "attn_v.weight"), 1);   // F16: kept as Q8_0 on the card
    quantize(W, "token_embd.weight", 8);             // the embedding kernel's types
    quantize(W, "output.weight", 13);
    return cfg;
}

Config config_with(const fs::path& dir, const std::string& file, const Dims& d, uint64_t vocab,
                    uint64_t experts = 0, uint64_t used = 0) {
    const fs::path p = dir / file;
    write_gguf(p, metadata(d, vocab, true, true, experts, used), {});
    const strata::GgufFile f(p.string());
    Config cfg;
    std::string err;
    if (!strata::muse_glimmer::config_from_gguf(f, cfg, err)) throw std::runtime_error("config: " + err);
    return cfg;
}

/// Rows [row0, row0 + nrows) of a matrix tensor, as their own tensor.
Tensor slice_rows(const Tensor& t, int64_t row0, int64_t nrows) {
    Tensor r;
    r.name = t.name;
    r.shape = {t.shape[0], (uint64_t) nrows};
    const int64_t cols = (int64_t) t.shape[0];
    r.values.assign(t.values.begin() + (ptrdiff_t) (row0 * cols), t.values.begin() + (ptrdiff_t) ((row0 + nrows) * cols));
    return r;
}
/// Writes `src` over the rows [row0, ...) of a matrix tensor.
void put_rows(Tensor& t, int64_t row0, const Tensor& src) {
    const int64_t cols = (int64_t) t.shape[0];
    std::copy(src.values.begin(), src.values.end(), t.values.begin() + (ptrdiff_t) (row0 * cols));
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
    for (const auto& kv : W.mats) ts.push_back(kv.second);
    for (const auto& kv : W.vecs) ts.push_back({kv.first, {(uint64_t) kv.second.size()}, kv.second, 0, {}});
    return ts;
}

bool run_tokens(strata::muse_glimmer::Runner& m, const std::vector<int64_t>& toks, std::vector<float>& last,
                std::string& err) {
    for (int64_t t : toks)
        if (!m.step(t, last, err)) return false;
    return true;
}

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
// Include partial batches, a window edge, and growth beyond the initial KV cache.
void check_prompt_batches(strata::muse_glimmer::Runner& model, const std::string& label) {
    std::string err;
    bool ok = true;
    const auto width = model.prefill_width();
    std::vector<float> reference, grouped;
    for (const size_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 34}) {
        std::vector<int64_t> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (i * i + 3 * i + 1) % model.config().g.n_vocab;
        model.reset();
        ok = ok && run_tokens(model, ids, reference, err) && model.step(2, reference, err);
        model.reset();
        for (size_t i = 0; ok && i < n; i += width) {
            const auto count = std::min(width, n - i);
            ok = model.prefill_many({ids.data() + i, count}, grouped, err) &&
                 model.position() == (int64_t) (i + count);
        }
        if (!(ok && model.step(2, grouped, err) && model.position() == (int64_t) n + 1 &&
              grouped.size() == reference.size() && !reference.empty() &&
              std::memcmp(reference.data(), grouped.data(), reference.size() * sizeof(float)) == 0)) {
            ok = false;
            err += " n=" + std::to_string(n);
            break;
        }
    }
    model.reset();
    if (width > 1) {
        const int64_t bad[] = {1, model.config().g.n_vocab};
        std::string invalid;
        ok = ok && !model.prefill_many(bad, grouped, invalid) && !invalid.empty() && model.position() == 0;
    }
    check(ok, label + " causal prompt width " + std::to_string(width) + " and reset, bit-exact " + err);
}
#endif
}  // namespace

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
/// --dequant-check FILE TENSOR: the first row of a real tensor, dequantized by the CPU (strata::quant::
/// dequant_row) and by the GPU's own kernel (strata::kernels::iq_dequant_f32), element by element.
int dequant_check(const std::string& path, const std::string& name) {
    using strata::quant::Type;
    const strata::GgufModel model = strata::GgufModel::open(path);
    size_t shard = 0;
    const strata::TensorInfo* t = model.find(name, &shard);
    if (t == nullptr) {
        std::printf("no tensor %s\n", name.c_str());
        return 2;
    }
    const int64_t cols = (int64_t) t->shape[0];
    const uint8_t* src = model.shard(shard).tensor_data(*t);
    const size_t row_bytes = strata::quant::row_bytes((int) t->type, cols);
    std::vector<float> cpu((size_t) cols);
    if (!strata::quant::dequant_row((Type) t->type, src, cpu.data(), cols)) {
        std::printf("the CPU layer cannot dequantize type %u\n", t->type);
        return 2;
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, row_bytes) != cudaSuccess) return 2;
    cudaMemcpy(dev, src, row_bytes, cudaMemcpyHostToDevice);
    std::vector<float> gpu((size_t) cols, 0.0f);
    void* gout = nullptr;
    if (cudaMalloc(&gout, (size_t) cols * sizeof(float)) != cudaSuccess) return 2;
    strata::kernels::iq_dequant_f32((int) t->type, dev, cols, (float*) gout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("the GPU dequant kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 2;
    }
    cudaMemcpy(gpu.data(), gout, (size_t) cols * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dev);
    cudaFree(gout);
    double worst = 0.0;
    int64_t bad = 0;
    for (int64_t i = 0; i < cols; ++i) {
        const double scale = std::max(1.0, std::max(std::fabs((double) cpu[(size_t) i]), std::fabs((double) gpu[(size_t) i])));
        const double rel = std::fabs((double) cpu[(size_t) i] - (double) gpu[(size_t) i]) / scale;
        if (rel > worst) worst = rel;
        if (rel > 1e-5) ++bad;
    }
    std::printf("%s (type %u, %lld values): worst relative dequant difference %.3g, %lld values over 1e-5\n",
                name.c_str(), t->type, (long long) cols, worst, (long long) bad);
    return worst > 1e-5 ? 1 : 0;
}
#endif

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
/// --dot-check FILE TENSOR [ROWS]: the first ROWS rows of a real tensor, dotted with one activation,
/// by the CPU reference (full row dequant, double accumulation) and by the GPU's quantized matvec
/// (q8_1 activation + iq_mmvq): the arithmetic difference the two engine paths carry, per matrix.
int dot_check(const std::string& path, const std::string& name, int64_t nrows) {
    using strata::quant::Type;
    const strata::GgufModel model = strata::GgufModel::open(path);
    size_t shard = 0;
    const strata::TensorInfo* t = model.find(name, &shard);
    if (t == nullptr) {
        std::printf("no tensor %s\n", name.c_str());
        return 2;
    }
    const int64_t cols = (int64_t) t->shape[0];
    int64_t rows = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
    nrows = std::min(nrows, rows);
    const uint8_t* src = model.shard(shard).tensor_data(*t);
    const size_t row_bytes = strata::quant::row_bytes((int) t->type, cols);
    std::vector<float> x((size_t) cols);
    for (int64_t i = 0; i < cols; ++i) x[(size_t) i] = 0.1f * std::sin(0.01f * (float) i) + 0.05f * std::cos(0.03f * (float) i);
    std::vector<float> cpu((size_t) nrows);
    std::vector<float> row((size_t) cols);
    for (int64_t r = 0; r < nrows; ++r) {
        if (!strata::quant::dequant_row((Type) t->type, src + (size_t) r * row_bytes, row.data(), cols)) return 2;
        double acc = 0.0;
        for (int64_t i = 0; i < cols; ++i) acc += (double) row[(size_t) i] * (double) x[(size_t) i];
        cpu[(size_t) r] = (float) acc;
    }
    void* wdev = nullptr;
    void* xdev = nullptr;
    void* xq = nullptr;
    void* ydev = nullptr;
    if (cudaMalloc(&wdev, row_bytes * (size_t) nrows) != cudaSuccess ||
        cudaMalloc(&xdev, (size_t) cols * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&xq, (size_t) (cols / 32) * 36) != cudaSuccess ||
        cudaMalloc(&ydev, (size_t) nrows * sizeof(float)) != cudaSuccess)
        return 2;
    cudaMemcpy(wdev, src, row_bytes * (size_t) nrows, cudaMemcpyHostToDevice);
    cudaMemcpy(xdev, x.data(), (size_t) cols * sizeof(float), cudaMemcpyHostToDevice);
    strata::kernels::quantize_q8_1_rows((const float*) xdev, 1, cols, xq, nullptr);
    strata::kernels::iq_mmvq((int) t->type, wdev, xq, (float*) ydev, (int) cols, (int) nrows, 1, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("the GPU matvec failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 2;
    }
    std::vector<float> gpu((size_t) nrows);
    cudaMemcpy(gpu.data(), ydev, (size_t) nrows * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(wdev);
    cudaFree(xdev);
    cudaFree(xq);
    cudaFree(ydev);
    double worst = 0.0;
    for (int64_t r = 0; r < nrows; ++r) {
        const double scale = std::max(1.0, std::max(std::fabs((double) cpu[(size_t) r]), std::fabs((double) gpu[(size_t) r])));
        worst = std::max(worst, std::fabs((double) cpu[(size_t) r] - (double) gpu[(size_t) r]) / scale);
    }
    std::printf("%s (type %u, %lld rows x %lld): worst relative dot difference (q8_1 activation + iq_mmvq vs the CPU dequant dot) %.3g\n",
                name.c_str(), t->type, (long long) nrows, (long long) cols, worst);
    return 0;
}
#endif

static void check_q8_moe4(const fs::path& dir, const fs::path& file) {
    // 128 = 4 Q8_0 blocks per expert. Just like 4992 = 156 blocks, this
    // has a partial 256-value tile and must not enter Q4_K compact_down.
    constexpr uint64_t N = 256, FF = 128, V = 64, E = 4;
    const Dims dense_dims{4, N, 2, 1, 32, E * FF, 4};
    const Dims moe_dims{4, N, 2, 1, 32, FF, 4};
    const Config dense = config_with(dir, "q8-dense-meta.gguf", dense_dims, V);
    const Config moe = config_with(dir, "q8-moe-meta.gguf", moe_dims, V, E, E);
    MapWeights source;
    fill_from_layout(source, dense.g);
    for (auto& entry : source.mats) quantize(source, entry.first, 8);
    MapWeights split = source;
    for (int64_t layer = 0; layer < dense.g.n_layers; ++layer) {
        split.set(tn(layer, "ffn_gate_inp.weight"), E, N, std::vector<float>(E * N, 0.25f));
        for (const char* component : {"gate", "up", "down"}) {
            const std::string stem = "blk." + std::to_string(layer) + ".ffn_" + component;
            const auto& original = source.mats.at(stem + ".weight");
            split.mats.erase(stem + ".weight");
            Tensor& out = split.mats[stem + "_exps.weight"];
            out = original;
            out.name = stem + "_exps.weight";
            if (std::strcmp(component, "down") != 0) continue;
            out.shape = {FF, E * N};  // MapWeights flattens dimensions 1 and 2.
            constexpr size_t stride = FF / 32 * 34;
            for (size_t e = 0; e < E; ++e) {
                for (size_t r = 0; r < N; ++r) {
                    const auto* src = original.raw.data() + (r * E + e) * stride;
                    auto* dst = out.raw.data() + (e * N + r) * stride;
                    std::memcpy(dst, src, stride);
                    for (size_t b = 0; b < stride; b += 34) {
                        uint16_t d;
                        std::memcpy(&d, src + b, 2);
                        const auto scaled = f16_bits(4.0f * half_value(d));
                        if (half_value(scaled) != 4.0f * half_value(d))
                            throw std::runtime_error("fixture lost a Q8_0 scale");
                        std::memcpy(dst + b, &scaled, 2);
                    }
                }
            }
        }
    }
    auto tensors = fixture_tensors(split);
    size_t q8_bytes = 0;
    for (auto& t : tensors) {
        if (t.name.ends_with("_exps.weight")) {
            t.shape[1] /= E;
            t.shape.push_back(E);
        }
        if (t.type == 8) q8_bytes += t.raw.size();
    }
    write_gguf(file, metadata(moe_dims, V, true, true, E, E), tensors);
    const strata::GgufModel model({file.string()});
    Config parsed;
    std::string err;
    const bool valid = strata::muse_glimmer::config_from_gguf(model.meta(), parsed, err)
                       && parsed.g.n_expert == 4 && parsed.g.n_expert_used == 4 && parsed.g.n_ff == moe.g.n_ff
                       && strata::core::check_gguf_layout(model, parsed.g, err);
    check(valid, "Q8_0 MoE-4 GGUF metadata and rank-3 expert layout: " + err);
    if (!valid) return;
    Model a(dense, source), b(parsed, split);
    for (const int64_t id : {2, 63, 7}) {
        std::vector<float> lhs, rhs;
        const bool ok = a.step(id, lhs, err) && b.step(id, rhs, err)
                        && lhs.size() == V && rhs.size() == V && near_vec(lhs, rhs, 1e-4f)
                        && std::all_of(lhs.begin(), lhs.end(), [](float v) { return std::isfinite(v); })
                        && std::all_of(rhs.begin(), rhs.end(), [](float v) { return std::isfinite(v); });
        check(ok, "Q8_0 dense vs four active experts, finite CPU logits: " + err);
        if (!ok) return;
    }
    std::printf("Q8_0 MoE-4 fixture: %zu packed bytes expected from direct GPU load\n", q8_bytes);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 3 && std::string(argv[1]) == "--emit-model-q8-moe4") {
        if (fs::exists(argv[2])) return 2;
        TempDir tmp;
        check_q8_moe4(tmp.path, argv[2]);
        return g_fail ? 1 : 0;
    }
    {
        using namespace strata::muse_glimmer;
        int64_t draft[8]{};
        const int32_t cycle[] = {8,3,1,3,1,3};
        const int32_t none[] = {0,1,2,3,4,5,6};
        const int32_t copied[] = {1,2,3,4,5,6,7,8,9,0,1,2,3};
        check(muse_history_proposal(cycle,draft) && draft[0]==3 && draft[1]==1 && draft[7]==1,
              "overlapping suffix match repeats the observed period");
        check(!muse_history_proposal(none,draft) && !muse_history_proposal({},draft),
              "unseen suffixes stay on scalar decoding");
        check(muse_history_proposal(copied,draft) && draft[0]==3 && draft[1]==4 && draft[7]==0,
              "a nonoverlapping suffix copies its continuation");
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        // Independent signed multiply/XOR and remainder using the DSE1
        // layer 1/14 metadata. This sequence crosses the int64 sign bit.
        const int32_t ids[] = {2, 0, 200023, 202047};
        const auto dse = muse_dse1_rows(ids, 4);
        const int64_t expected[][3] = {{-15748452, 118685338, 254259555}, {13216596, 131232980, 258702548}};
        check(dse.nl == 2 && dse.cols == 3 &&
              std::equal(expected[0], expected[0]+3, dse.row_ids[0]) &&
              std::equal(expected[1], expected[1]+3, dse.row_ids[1]),
              "DSV4.1-1214 via Qwen4 C bridge uses signed DSE1 rows for Muse");
#endif
        MuseNgramCache cache;
        std::vector<int32_t> stream;
        int64_t indexed[8]{}, scalar[8]{};
        bool equal = true;
        uint32_t state = 42;
        for (int i = 0; i < 17000; ++i) {
            state = state * 1664525u + 1013904223u;
            stream.push_back(i % 73 < 14 ? i % 3 : int32_t((state >> 17) % 41));
            if (i % 37 != 0 && i < 16900) continue;  // model offers can skip index updates
            bool a = cache.propose(stream, indexed), b = muse_history_proposal(stream, scalar);
            if (a != b || (a && !std::equal(indexed, indexed + 8, scalar))) equal = false;
        }
        check(equal, "indexed n-gram proposals match the suffix scan after two history wraps");
        check(cache.propose(cycle, indexed) && indexed[1] == 1 && indexed[7] == 1,
              "n-gram cache restarts after history reset");
        int64_t predicted[]={4,5,6,7,8,9,0,3};
        check(muse_verified_prefix(draft,predicted)==8, "a complete match returns the final target prediction");
        predicted[2]=3;
        check(muse_verified_prefix(draft,predicted)==3, "first target mismatch terminates the verified prefix");
    }
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
    if (argc == 4 && std::string(argv[1]) == "--dequant-check") return dequant_check(argv[2], argv[3]);
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--dot-check")
        return dot_check(argv[2], argv[3], argc == 5 ? std::atoll(argv[4]) : 64);
#endif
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
    if (argc == 3 && std::string(argv[1]) == "--emit-model-moe") {
        // the MoE-4 tiny model (a uniform router, four identical experts), for the runner's serve mode
        TempDir tmp;
        Config cfg = config_with(tmp.path, "muse-glimmer-moe-meta.gguf", kTiny, kTinyVocab, 4, 4);
        MapWeights W;
        fill_from_layout(W, cfg.g);
        for (int64_t l = 0; l < cfg.g.n_layers; ++l) {
            for (const char* s : {"ffn_gate", "ffn_up", "ffn_down"}) {
                Tensor& ex = W.mats.at(tn(l, (std::string(s) + "_exps.weight").c_str()));
                const int64_t unit = (int64_t) ex.shape[1] / 4;
                for (int e = 1; e < 4; ++e) put_rows(ex, e * unit, slice_rows(ex, 0, unit));
            }
            std::vector<float>& router = W.mats.at(tn(l, "ffn_gate_inp.weight")).values;
            std::fill(router.begin(), router.end(), 0.0f);
        }
        write_gguf(argv[2], metadata(kTiny, kTinyVocab, true, true, 4, 4), fixture_tensors(W));
        std::printf("wrote %s\n", argv[2]);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--emit-model-q") {
        // the quantized tiny model (Q8_0 / Q5_K), for the runner: strata-muse-glimmer --model FILE --device N
        TempDir tmp;
        MapWeights W;
        (void) quantized_tiny(tmp.path, W);
        write_gguf(argv[2], metadata(kTinyQ, kTinyQVocab), fixture_tensors(W));
        std::printf("wrote %s\n", argv[2]);
        return 0;
    }
    std::printf("muse_glimmer_test\n");
    try {
    TempDir d;
    check_q8_moe4(d.path, d.path / "q8-moe4.gguf");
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

    {
        const uint8_t sample[] = {0, 1, 2, 3, 4, 5};
        strata::muse_glimmer::Mat m;
        m.raw = sample;
        m.raw_row_bytes = 3;
        m.rows = 2;
        std::vector<uint8_t> copied;
        auto append = [&](const uint8_t* src, size_t n) { copied.insert(copied.end(), src, src + n); };
        m.chunks(1, 4, append);
        m.stream_raw = [&](size_t off, size_t len, const strata::muse_glimmer::Mat::Consume& sink) {
            for (size_t j = 0; j < len; ++j) sink(sample + off + j, 1);
        };
        m.chunks(1, 4, append);
        bool refused = false;
        try { m.chunks(5, 2, append); } catch (const std::runtime_error&) { refused = true; }
        check(refused && copied == std::vector<uint8_t>({1,2,3,4,1,2,3,4}),
              "mapped and streamed subranges agree and refuse overrun");
        m.stream_raw = [](size_t, size_t, const strata::muse_glimmer::Mat::Consume&) {};
        refused = false;
        try { m.chunks(0, 1, append); } catch (const std::runtime_error&) { refused = true; }
        check(refused, "truncated streamed tensor is rejected");
    }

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
        float pair[] = {1.f, 0.f, 0.f, 1.f};
        strata::muse_glimmer::rope(pair, 1, 4, 1, 100.);
        check(near_vec({pair[0], pair[1], pair[2], pair[3]},
                       {std::cos(1.f), std::sin(1.f), -std::sin(.1f), std::cos(.1f)}),
              "Muse NORM RoPE rotates adjacent coordinates at distinct frequencies");
        // logits = softcap(scale * rms(rms(e)))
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
        rms_inplace(want, std::vector<float>((size_t) gt.n_embd, 1.0f), cfg.rms_eps);
        for (float& t : want) t = cfg.logit_softcap * std::tanh(t * cfg.logit_scale / cfg.logit_softcap);
        check(ok && near_vec(logits, want),
              "the head: embedding RMS, output norm, projection, scale then softcap" +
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
    {
        // ---- the routing itself: softmax, top-k, renormalize, stable ties ----
        std::vector<float> lo = {1.0f, 1.0f}, hi = {0.0f, 2.0f};
        const auto r = strata::muse_glimmer::route_token(lo.data(), nullptr, 2, 2);
        check(r.experts.size() == 2 && r.experts[0] == 0 && r.experts[1] == 1 && r.weights[0] == 0.5 && r.weights[1] == 0.5,
              "route_token: a uniform router gives 1/E each, in expert order");
        const auto t1 = strata::muse_glimmer::route_token(hi.data(), nullptr, 2, 1);
        check(t1.experts.size() == 1 && t1.experts[0] == 1 && t1.weights[0] == 1.0,
              "route_token: top-1 keeps the best, renormalized to 1");
        const auto tie = strata::muse_glimmer::route_token(lo.data(), nullptr, 2, 1);
        check(tie.experts[0] == 0, "route_token: a tie takes the lower expert id");
    }
    {
        // ---- MoE-4: an exactly uniform router over four identical experts is the dense path, bit for bit ----
        Config moe_cfg = config_with(d.path, "muse-glimmer-moe4-meta.gguf", kTiny, kTinyVocab, 4, 4);
        check(moe_cfg.g.n_expert == 4 && moe_cfg.g.n_expert_used == 4,
              "geometry: expert_count 4 and expert_used_count 4");
        MapWeights W;
        fill_from_layout(W, moe_cfg.g);
        for (int64_t l = 0; l < moe_cfg.g.n_layers; ++l) {
            for (const char* s : {"ffn_gate", "ffn_up", "ffn_down"}) {
                Tensor& ex = W.mats.at(tn(l, (std::string(s) + "_exps.weight").c_str()));
                const int64_t unit = (int64_t) ex.shape[1] / 4;   // rows a expert
                for (int e = 1; e < 4; ++e) put_rows(ex, e * unit, slice_rows(ex, 0, unit));
                Tensor dense = slice_rows(ex, 0, unit);
                dense.name = tn(l, (std::string(s) + ".weight").c_str());
                W.mats[dense.name] = std::move(dense);
            }
            std::vector<float>& router = W.mats.at(tn(l, "ffn_gate_inp.weight")).values;
            std::fill(router.begin(), router.end(), 0.25f);      // mechanical all-active router
        }
        Config dense_cfg = moe_cfg;
        dense_cfg.g.n_expert = 1;
        dense_cfg.g.n_expert_used = 1;
        Model dense(dense_cfg, W), moe(moe_cfg, W);
        std::vector<float> a, b;
        std::string err;
        const bool ran = run_tokens(dense, {3, 1, 4, 2}, a, err) && run_tokens(moe, {3, 1, 4, 2}, b, err);
        check(ran && a == b, "MoE-4: a uniform router over identical experts is the dense path bit for bit" +
                                (ran ? std::string() : ": " + err));
        {
            // the MoE layout as a file: the exps and the router, the optional router bias accepted
            std::vector<Tensor> ts = tensors_of(moe_cfg.g);
            ts.push_back({tn(0, "exp_probs_b.bias"), {(uint64_t) moe_cfg.g.n_expert},
                          std::vector<float>((size_t) moe_cfg.g.n_expert, 0.1f), 0, {}});
            const fs::path model = d.path / "muse-glimmer-moe4.gguf";
            write_gguf(model, metadata(kTiny, kTinyVocab, true, true, 4, 4), ts);
            const strata::GgufModel m({model.string()});
            std::string lerr;
            check(strata::core::check_gguf_layout(m, moe_cfg.g, lerr),
                  "the MoE-4 file passes its layout (the router, the experts, the optional router bias)" +
                      (lerr.empty() ? std::string() : ": " + lerr));
        }
        {
            strata::muse_glimmer::MuseIndex ix;
            float qk[640] = {};
            bool early = false;
            for (int pos = 0; pos < 2051; ++pos) early |= ix.select(qk, pos, 1e-6f);
            check(!early && ix.select(qk, 2051, 1e-6f) && ix.mask.size() == 514 &&
                  std::count(ix.mask.begin(), ix.mask.end(), 1) == 513 && !ix.mask[512] && ix.mask.back(),
                  "Muse QSA selects 512 complete blocks and retains the open block");
            ix.reset();
            check(ix.keys.empty() && ix.mask.empty(), "Muse QSA reset clears the request");
        }
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
        if (strata::muse_glimmer::cuda_devices().size() >= 2 && !std::getenv("STRATA_MUSE_GLIMMER_DEVICE")) {
            for (const auto* c : {&dense_cfg, &moe_cfg}) {
                auto split = strata::muse_glimmer::make_cuda_model(*c, W, 0, err, nullptr, 1);
                std::vector<float> got;
                bool ok = split && run_tokens(*split, {3,1,4,2}, got, err) && got.size() == b.size();
                if (ok) {
                    for (size_t k = 0; k < got.size(); ++k)
                        ok &= std::abs(got[k] - b[k]) < 1e-4f;
                    split->reset();
                    std::vector<float> again;
                    ok &= run_tokens(*split, {3,1,4,2}, again, err) && again == got;
                }
                check(ok, std::string(c == &dense_cfg ? "Dense" : "MoE-4") + " two-card split and reset " + err);
                if (ok && c == &dense_cfg) check_prompt_batches(*split, "two-card Dense");
            }
        }
#endif
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
        {
            int only = -1;
            if (const char* e = std::getenv("STRATA_MUSE_GLIMMER_DEVICE")) only = std::atoi(e);
            if (only < 0 && strata::muse_glimmer::cuda_devices().size() >= 2) {
                auto split = strata::muse_glimmer::make_cuda_model(moe_cfg, W, 0, err, nullptr, 1);
                std::vector<float> ref, got;
                bool ok = bool(split);
                for (int t : {3, 1, 4, 2}) ok = ok && split->step(t, ref, err);
                if (split) split->reset();
                ok = ok && split->prefill_step(3, got, err);
                if (split) split->reset(); // discard in-flight work
                for (int t : {3, 1, 4}) ok = ok && split->prefill_step(t, got, err);
                ok = ok && split->step(2, got, err);
                check(ok && !ref.empty() && ref == got && split->position() == 4,
                      "dual GPU MoE prefill and reset match serial logits exactly " + err);
                if (split) split->reset();
                int64_t id = -1;
                for (int t : {3, 1, 4, 2}) ok = ok && split->step_top1(t, got, id, err);
                check(ok && !ref.empty() && id == std::max_element(ref.begin(), ref.end()) - ref.begin(),
                      "dual GPU top-1 matches the first maximum of full logits " + err);
            }
            for (const strata::muse_glimmer::CudaDevice& dev : strata::muse_glimmer::cuda_devices()) {
                if (only >= 0 && dev.index != only) continue;
                const std::string label = "CUDA device " + std::to_string(dev.index) + " (" + dev.name + ")";
                std::unique_ptr<strata::muse_glimmer::Runner> gpu =
                    strata::muse_glimmer::make_cuda_model(moe_cfg, W, dev.index, err);
                if (!gpu) {
                    check(false, label + " MoE-4: " + err);
                    continue;
                }
                std::vector<float> got;
                const bool ran_gpu = run_tokens(*gpu, {3, 1, 4, 2}, got, err);
                const bool same_size = ran_gpu && b.size() == got.size();
                double worst = 0.0;
                if (same_size)
                    for (size_t i = 0; i < b.size(); ++i) {
                        const double scale = std::max(1.0, std::max(std::fabs((double) b[i]), std::fabs((double) got[i])));
                        worst = std::max(worst, std::fabs((double) b[i] - (double) got[i]) / scale);
                    }
                char num[32];
                std::snprintf(num, sizeof num, "%.3g", worst);
                check(same_size && worst < 5e-4, label + " MoE-4: worst relative logit difference against the CPU reference " + num);
            }
        }
#endif
    }
    {
        // ---- MoE top-1: a biased router that always takes expert 1 is that expert's dense path ----
        Config moe_cfg = config_with(d.path, "muse-glimmer-moe2-meta.gguf", kTiny, kTinyVocab, 2, 1);
        MapWeights W;
        fill_from_layout(W, moe_cfg.g);
        for (int64_t l = 0; l < moe_cfg.g.n_layers; ++l) {
            for (const char* s : {"ffn_gate", "ffn_up", "ffn_down"}) {
                Tensor& ex = W.mats.at(tn(l, (std::string(s) + "_exps.weight").c_str()));
                const int64_t unit = (int64_t) ex.shape[1] / 2;
                std::fill(ex.values.begin(), ex.values.begin() + (ptrdiff_t) (unit * (int64_t) ex.shape[0]), 0.0f);   // expert 0: zero
                Tensor dense = slice_rows(ex, unit, unit);
                dense.name = tn(l, (std::string(s) + ".weight").c_str());
                W.mats[dense.name] = std::move(dense);
            }
            W.setvec(tn(l, "exp_probs_b.bias"), {0.0f, 100.0f});   // the router's bias decides
        }
        Config dense_cfg = moe_cfg;
        dense_cfg.g.n_expert = 1;
        dense_cfg.g.n_expert_used = 1;
        Model dense(dense_cfg, W), moe(moe_cfg, W);
        std::vector<float> a, b;
        std::string err;
        const bool ran = run_tokens(dense, {5, 2}, a, err) && run_tokens(moe, {5, 2}, b, err);
        check(ran && a == b, "MoE top-1: the biased router takes expert 1, and that is its dense path bit for bit" +
                                (ran ? std::string() : ": " + err));
    }
    {
        // ---- the placement planner: no budget, the tier fill order, determinism, overflow ----
        using strata::muse_glimmer::MatFootprint;
        using strata::muse_glimmer::PlacementPlan;
        using strata::muse_glimmer::Tier;
        using strata::muse_glimmer::TierBudget;
        using strata::muse_glimmer::plan_matrix_placement;
        using strata::muse_glimmer::resident_cut;
        const std::vector<uint64_t> sizes{3, 8, 4, 7};
        check(resident_cut(sizes, 20, 20, 2) == 2, "resident split keeps affordable bandwidth target");
        check(resident_cut(sizes, 10, 19, 3) == 1, "resident split limits first GPU");
        check(resident_cut(sizes, 15, 8, 1) == 3, "resident split limits second GPU");
        check(resident_cut(sizes, 10, 18, 2) == 0, "resident split refuses implicit spill");
        check(resident_cut(sizes, 99, 99, 0) == 1 && resident_cut(sizes, 99, 99, 4) == 3,
              "resident split uses both devices");
        const std::vector<uint64_t> huge{UINT64_MAX, 1, UINT64_MAX};
        check(resident_cut(huge, UINT64_MAX, UINT64_MAX, 1) == 0, "resident split resists integer wrap");
        const std::vector<MatFootprint> feet = {{"a", 0, 3ull << 30}, {"b", 0, 2ull << 30}, {"c", 1, 1ull << 30}};
        std::vector<MatFootprint> jt = {{"other", 1, 900000000},
            {"blk.0.ffn_gate_inp.weight", 0, 1}, {"blk.0.ffn_down_exps.weight", 0, 1},
            {"blk.0.ffn_gate_exps.weight", 0, 100}, {"blk.0.ffn_up_exps.weight", 0, 100}};
        strata::muse_glimmer::account_julietta(jt);
        TierBudget jb;
        jb.vram_bytes = 531734528 + 200;
        jb.ram_bytes = 2000000000;
        const auto fit = plan_matrix_placement(jt, jb);
        check(fit.fits && fit.tier_bytes[0] == 531734728 && fit.mats[0].tier == Tier::kRam,
              "Julietta reserves its FP32 router, projection and selected input matrices first");
        --jb.vram_bytes;
        const auto short_plan = plan_matrix_placement(jt, jb);
        check(!short_plan.fits && short_plan.resident_overflow,
              "Julietta refuses a resident deficit even when RAM is available");
        const PlacementPlan resident = plan_matrix_placement(feet, TierBudget{});
        check(resident.mats[0].tier == Tier::kVram && resident.mats[1].tier == Tier::kVram &&
                  resident.mats[2].tier == Tier::kVram && resident.ms_per_token == 0.0,
              "no budget: every matrix is resident in VRAM (the default path)");
        TierBudget b;
        b.vram_bytes = 4ll << 30;
        b.pinned_bytes = 8ll << 30;
        const PlacementPlan p = plan_matrix_placement(feet, b);
        check(p.mats[0].tier == Tier::kVram && p.mats[2].tier == Tier::kVram && p.mats[1].tier == Tier::kRamPinned,
              "the tier fill order: the largest matrices claim VRAM first, the rest falls to pinned RAM");
        check(p.tier_bytes[0] == (4ull << 30) && p.tier_bytes[1] == (2ull << 30) && p.ms_per_token > 0.0,
              "the tier totals and the ms/token price");
        const PlacementPlan again = plan_matrix_placement(feet, b);
        bool same = again.mats.size() == p.mats.size();
        for (size_t i = 0; same && i < p.mats.size(); ++i)
            same = again.mats[i].tier == p.mats[i].tier && again.mats[i].offset == p.mats[i].offset;
        check(same && again.ms_per_token == p.ms_per_token, "the plan is deterministic (the same table twice)");
        TierBudget none;
        none.vram_bytes = 1ll << 30;
        check(!plan_matrix_placement(feet, none).fits, "a plan with no tier left says it does not fit");
        {
            // the synthetic 20 GB model: the published geometry's matrices at Q5_K's 176 bytes a 256 values
            std::vector<MatFootprint> big;
            auto add = [&](const std::string& name, int64_t layer, const std::vector<int64_t>& shape) {
                uint64_t n = 1;
                for (int64_t d : shape) n *= (uint64_t) d;
                big.push_back({name, layer, n * 176 / 256});
            };
            for (const auto& w : strata::core::global_tensors(g)) add(w.name, -1, w.shape);
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, l, w.shape);
            TierBudget pc;
            pc.vram_bytes = 12ll << 30;
            pc.pinned_bytes = 2ll << 30;
            pc.ram_bytes = 16ll << 30;
            pc.nvme_bytes = 100ll << 30;
            const PlacementPlan twenty = plan_matrix_placement(big, pc);
            std::printf("  the synthetic 20 GB model (Q5_K-sized blocks, 12 GiB VRAM / 2 GiB pinned / 16 GiB RAM / 100 GiB NVMe):\n%s",
                        strata::muse_glimmer::placement_table(twenty).c_str());
            check(twenty.fits && twenty.tier_count[0] > 0 && twenty.tier_count[1] > 0 && twenty.tier_count[2] > 0 &&
                      twenty.tier_bytes[0] <= (12ull << 30) && twenty.tier_bytes[1] <= (8ull << 30) && twenty.tier_bytes[2] <= (16ull << 30),
                  "the 20 GB model fills VRAM, pinned RAM and RAM within their budgets");
        }
    }
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
    {
        TempDir tmp;
        const auto cfg = config_with(tmp.path,"verify.gguf",Dims{4,256,8,2,32,256,16},16);
        MapWeights w;
        fill_from_layout(w,cfg.g);
        const char* key = "STRATA_MUSE_LOOKUP";
        const char* saved = std::getenv(key);
        const std::string prior = saved ? saved : "";
        const bool present = saved!=nullptr;
        auto toggle = [&](const char* value) {
#ifdef _WIN32
            _putenv_s(key,value ? value : "");
#else
            if (value) setenv(key,value,1); else unsetenv(key);
#endif
        };
        toggle("1");
        auto exercise = [&](int device, int second) {
            std::string err;
            auto m=strata::muse_glimmer::make_cuda_model(cfg,w,device,err,nullptr,second);
            if (!m) { std::fprintf(stderr,"verification fixture: %s\n",err.c_str()); return false; }
            if (m->prefill_width()<8) return m->verify_width()==0;
            if (m->verify_width()!=8) return false;
            // A deliberately wrong input at 'keep' must leave the exact
            // same next-step logits as the corresponding scalar history.
            std::vector<float> reference[9],scratch;
            int64_t truth[10]{3};
            for (int i=0;i<9;++i) {
                if (!m->step(truth[i],reference[i],err)) return false;
                truth[i+1]=std::max_element(reference[i].begin(),reference[i].end())-reference[i].begin();
            }
            for (size_t keep=1;keep<=8;++keep) {
                m->reset();
                int64_t ids[8],pred[8]{};
                std::copy_n(truth,8,ids);
                if (keep<8) ids[keep]=(ids[keep]+1)%cfg.g.n_vocab;
                size_t accepted=0;
                if (!m->verify_history(ids,pred,accepted,scratch,err) || accepted!=keep ||
                    m->position()!=(int64_t)keep || !std::equal(pred,pred+keep,truth+1) ||
                    !m->step(truth[keep],scratch,err) || scratch!=reference[keep]) return false;
            }
            m->reset();
            int64_t preds[8]{};
            size_t n=0;
            return !m->verify_history({truth,7},preds,n,scratch,err) && m->position()==0;
        };
        const auto devices=strata::muse_glimmer::cuda_devices();
        const auto* only=std::getenv("STRATA_MUSE_GLIMMER_DEVICE");
        auto eligible=[](const auto& d) {
            const int sm=d.compute_major*10+d.compute_minor;
            return sm==86 || sm==120;
        };
        for (const auto& dev : devices)
            if ((!only || dev.index==std::atoi(only)) && eligible(dev))
                check(exercise(dev.index,-1),"greedy verification and rollback lengths 1..8 on "+dev.name);
        if (!only && devices.size()>=2 && eligible(devices[0]) && eligible(devices[1]))
            check(exercise(devices[0].index,devices[1].index),"greedy verification and rollback on two GPUs");
        toggle(present ? prior.c_str() : nullptr);
    }
    {
        // The actual attention shape in a small synthetic residual model.
        // Cross graph capture boundaries, then return to a short prompt.
        TempDir tmp;
        const auto cfg = config_with(tmp.path,"heads.gguf",Dims{4,16,32,2,128,32,2048},8);
        MapWeights w;
        fill_from_layout(w,cfg.g);
        const char* key = "STRATA_MUSE_PARALLEL_ATTN";
        const char* saved = std::getenv(key);
        const std::string prior = saved ? saved : "";
        const bool present = saved != nullptr;
        auto toggle = [&](const char* value) {
#ifdef _WIN32
            _putenv_s(key,value ? value : "");
#else
            if (value) setenv(key,value,1); else unsetenv(key);
#endif
        };
        auto exercise = [&](int device,int second,const char* mode,std::vector<float>& result) {
            toggle(mode);
            std::string err;
            auto gpu=strata::muse_glimmer::make_cuda_model(cfg,w,device,err,nullptr,second);
            if (!gpu) { std::fprintf(stderr,"attention fixture: %s\n",err.c_str()); return false; }
            int64_t ids[8]={3,1,4,2,5,0,6,7};
            std::vector<float> scratch;
            for (int n : {273,9,65,257,281}) {
                gpu->reset();
                if (!gpu->prepare_prompt(n,err)) return false;
                int i=0;
                for (;i+8<n;i+=8)
                    if (!gpu->prefill_many({ids,8},scratch,err)) return false;
                for (;i<n+2;++i) {
                    if (!gpu->step(ids[i%8],scratch,err)) return false;
                    result.insert(result.end(),scratch.begin(),scratch.end());
                }
            }
            return true;
        };
        const auto devs=strata::muse_glimmer::cuda_devices();
        const auto* only=std::getenv("STRATA_MUSE_GLIMMER_DEVICE");
        for (const auto& dev:devs) {
            if (only && dev.index!=std::atoi(only)) continue;
            std::vector<float> ref,got;
            const bool ok=exercise(dev.index,-1,"0",ref) && exercise(dev.index,-1,"1",got);
            check(ok && !ref.empty() && got==ref,
                  "D128 32Q/2K parallel attention, graph threshold and reset on "+dev.name);
        }
        if (!only && devs.size()>=2) {
            std::vector<float> ref,got;
            check(exercise(devs[0].index,devs[1].index,"0",ref) &&
                  exercise(devs[0].index,devs[1].index,"1",got) && !ref.empty() && got==ref,
                  "D128 32Q/2K parallel attention and reset on two GPUs");
        }
        toggle(present ? prior.c_str() : nullptr);
    }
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
            check_prompt_batches(*gpu, label + " F32");
        }
    }
    {
        // ---- the quantized path: Q8_0 and Q5_K blocks in the file, the GPU's iq_mmvq against the CPU's
        // dequantized reference, per card ----
        MapWeights W;
        std::string err;
        Config cfg = quantized_tiny(d.path, W);
        {
            // the same set as a file passes the layout (the block sizes against the reader's)
            std::vector<Tensor> ts;
            for (const auto& kv : W.mats) ts.push_back(kv.second);
            for (const auto& kv : W.vecs) ts.push_back({kv.first, {(uint64_t) kv.second.size()}, kv.second, 0, {}});
            const fs::path model = d.path / "muse-glimmer-tinyq.gguf";
            write_gguf(model, metadata(kTinyQ, kTinyQVocab), ts);
            const strata::GgufModel m({model.string()});
            std::string lerr;
            check(strata::core::check_gguf_layout(m, cfg.g, lerr), "the quantized tiny file passes its layout" +
                                                                      (lerr.empty() ? std::string() : ": " + lerr));
        }
        Model cpu(cfg, W);
        std::vector<float> want;
        const std::vector<int64_t> toks = {3, 1, 4, 2, 5};
        const bool ran_cpu = run_tokens(cpu, toks, want, err);
        check(ran_cpu, "the quantized tiny model runs on the CPU reference" + (ran_cpu ? std::string() : ": " + err));
        const std::vector<strata::muse_glimmer::CudaDevice> devices = strata::muse_glimmer::cuda_devices();
        int only = -1;
        if (const char* e = std::getenv("STRATA_MUSE_GLIMMER_DEVICE")) only = std::atoi(e);
        for (const strata::muse_glimmer::CudaDevice& dev : devices) {
            if (only >= 0 && dev.index != only) continue;
            const std::string label = "CUDA device " + std::to_string(dev.index) + " (" + dev.name + ", sm_" +
                                      std::to_string(dev.compute_major) + std::to_string(dev.compute_minor) + ")";
            std::unique_ptr<strata::muse_glimmer::Runner> gpu = strata::muse_glimmer::make_cuda_model(cfg, W, dev.index, err);
            if (!gpu) {
                check(false, label + " quantized: " + err);
                continue;
            }
            std::vector<float> got;
            const bool ran = run_tokens(*gpu, toks, got, err);
            const bool same_size = ran && want.size() == got.size();
            double worst = 0.0;
            if (same_size)
                for (size_t i = 0; i < want.size(); ++i) {
                    const double scale = std::max(1.0, std::max(std::fabs((double) want[i]), std::fabs((double) got[i])));
                    worst = std::max(worst, std::fabs((double) want[i] - (double) got[i]) / scale);
                }
            char num[32];
            std::snprintf(num, sizeof num, "%.3g", worst);
            // the q8_1 activation is 8-bit, so the tolerance is looser than the F32 path's 5e-4
            check_prompt_batches(*gpu, label + " Q8_0/Q5_K");
            check(same_size && worst < 5e-2,
                  label + " quantized (Q8_0 / Q5_K): worst relative logit difference against the CPU reference " + num +
                      " (tolerance 5e-2: the q8_1 activation)" + (same_size ? std::string() : ": " + err));
        }
    }
    {
        // ---- the tiered path: budgets far under the model force matrices into pinned RAM, pageable
        // RAM and the NVMe spill; the logits still match the CPU reference, per card ----
        MapWeights W;
        std::string err;
        Config cfg = quantized_tiny(d.path, W);
        Model cpu(cfg, W);
        std::vector<float> want;
        const std::vector<int64_t> toks = {3, 1, 4, 2, 5};
        const bool ran_cpu = run_tokens(cpu, toks, want, err);
        check(ran_cpu, "the tiered fixture runs on the CPU reference" + (ran_cpu ? std::string() : ": " + err));
        strata::muse_glimmer::PlacementOptions po;
        po.vram_budget_mib = 0;      // no weight resident
        po.reserve_mib = 0;
        po.ram_budget_mib = 1;       // a quarter pinned (256 KiB), the rest pageable
        po.nvme_dir = d.path.string();
        bool spill_seen = false;
        const std::vector<strata::muse_glimmer::CudaDevice> devices = strata::muse_glimmer::cuda_devices();
        int only = -1;
        if (const char* e = std::getenv("STRATA_MUSE_GLIMMER_DEVICE")) only = std::atoi(e);
        for (const strata::muse_glimmer::CudaDevice& dev : devices) {
            if (only >= 0 && dev.index != only) continue;
            const std::string label = "CUDA device " + std::to_string(dev.index) + " (" + dev.name + ", sm_" +
                                      std::to_string(dev.compute_major) + std::to_string(dev.compute_minor) + ")";
            // the table the runner prints with --print-placement: the same function
            const std::string table = strata::muse_glimmer::placement_table_for(cfg, W, dev.index, po, err);
            check(!table.empty() && table.find("NVMe") != std::string::npos,
                  label + ": --print-placement's table lists the NVMe tier" + (table.empty() ? ": " + err : std::string()));
            std::unique_ptr<strata::muse_glimmer::Runner> gpu =
                strata::muse_glimmer::make_cuda_model(cfg, W, dev.index, err, &po);
            if (!gpu) {
                check(false, label + " tiered: " + err);
                continue;
            }
            for (const auto& e : fs::directory_iterator(d.path))
                if (e.path().filename().string().rfind("muse-glimmer-spill-", 0) == 0) spill_seen = true;
            std::vector<float> got;
            const bool ran = run_tokens(*gpu, toks, got, err);
            const bool same_size = ran && want.size() == got.size();
            double worst = 0.0;
            if (same_size)
                for (size_t i = 0; i < want.size(); ++i) {
                    const double scale = std::max(1.0, std::max(std::fabs((double) want[i]), std::fabs((double) got[i])));
                    worst = std::max(worst, std::fabs((double) want[i] - (double) got[i]) / scale);
                }
            char num[32];
            std::snprintf(num, sizeof num, "%.3g", worst);
            check(same_size && worst < 5e-2,
                  label + " tiered (VRAM 0, RAM 1 MiB, NVMe spill): worst relative logit difference against the CPU reference " +
                      num + " (tolerance 5e-2)" + (same_size ? std::string() : ": " + err));
            // the slot-exhaustion hook: both slots look occupied by not-yet-used tensors, so every
            // streamed use must cancel one instead of failing - and the answer must not change
#ifdef _WIN32
            _putenv_s("STRATA_MUSE_GLIMMER_TEST_OCCUPY", "1");
#else
            setenv("STRATA_MUSE_GLIMMER_TEST_OCCUPY", "1", 1);
#endif
            std::unique_ptr<strata::muse_glimmer::Runner> forced =
                strata::muse_glimmer::make_cuda_model(cfg, W, dev.index, err, &po);
#ifdef _WIN32
            _putenv_s("STRATA_MUSE_GLIMMER_TEST_OCCUPY", "");
#else
            unsetenv("STRATA_MUSE_GLIMMER_TEST_OCCUPY");
#endif
            std::vector<float> forced_logits;
            check(forced && run_tokens(*forced, toks, forced_logits, err) && forced_logits == got,
                  label + ": forced slot exhaustion gives the same logits" + (forced ? std::string() : ": " + err));
        }
        check(spill_seen, "the NVMe tier wrote its spill file");
    }
#endif
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
