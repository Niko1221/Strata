#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace dense {
namespace {
static_assert(sizeof(size_t) >= 8, "64-bit process required");
static_assert(sizeof(sd_config) == 44, "unexpected sd_config packing");
thread_local char error_text[512] = {};

void require(bool condition, const char *why) {
    if (!condition) throw std::runtime_error(why);
}

struct Weight : Matrix {
    uint64_t offset = 0;
};
struct Layer {
    Weight norm, q, k, v, q_scale, k_scale, proj, post, gate, up, down;
};

class Session {
    sd_config c;
    std::ifstream file;
    uint64_t file_size;
    std::vector<Layer> layers;
    Weight embedding{}, output_norm{}, output{};
    std::map<std::string, Weight *> schema;
    std::unique_ptr<Backend> engine;
    float *hidden, *input, *q, *k, *v, *scores, *attention, *gate, *up, *logits;
    int pos = 0;
    bool running = false;
    bool started = false;
    int begin_layer = 0, end_layer = 0;
    float alpha = 0;
    std::vector<float> directions;
    const float *units = nullptr;

    void expect(const std::string &name, Weight &w, int cols, int rows = 1) {
        w.cols = cols;
        w.rows = rows;
        schema.emplace(name + ".weight", &w);
    }
    void validate() const {
        require(c.layers > 0 && c.layers <= 512 && c.vocab > 0 && c.vocab <= 1048576 &&
                c.dim > 0 && c.dim <= 65536 && c.ff > 0 && c.ff <= 1048576 &&
                c.heads > 0 && c.heads <= 512 && c.kv_heads > 0 && c.heads % c.kv_heads == 0 &&
                c.head_dim >= 2 && c.head_dim <= 512 && c.head_dim % 2 == 0 &&
                c.context > 0 && c.context <= 1048576, "invalid model dimensions");
        require(std::isfinite(c.rms_eps) && c.rms_eps > 0 &&
                std::isfinite(c.rope_base) && c.rope_base > 1, "invalid normalization or RoPE constants");
        require(c.device >= -1, "invalid device");
#ifndef SD_CUDA
        require(c.device == -1, "CUDA unavailable in this build");
#endif
    }

public:
    Session(sd_config cfg, const char *path) : c(cfg) {
        validate();
        file.open(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
        require(file && file.tellg() > 0, "cannot open a nonempty model file");
        file_size = uint64_t(file.tellg());
        layers.resize(c.layers);
        expect("token_embd", embedding, c.dim, c.vocab);
        expect("output_norm", output_norm, c.dim);
        expect("output", output, c.dim, c.vocab);
        for (int i = 0; i < c.layers; ++i) {
            const std::string name = "blk." + std::to_string(i) + ".";
            auto &l = layers[i];
            expect(name + "attn_norm", l.norm, c.dim);
            expect(name + "attn_q", l.q, c.dim, c.heads * c.head_dim);
            expect(name + "attn_k", l.k, c.dim, c.kv_heads * c.head_dim);
            expect(name + "attn_v", l.v, c.dim, c.kv_heads * c.head_dim);
            expect(name + "attn_q_norm", l.q_scale, c.head_dim);
            expect(name + "attn_k_norm", l.k_scale, c.head_dim);
            expect(name + "attn_output", l.proj, c.heads * c.head_dim, c.dim);
            expect(name + "ffn_norm", l.post, c.dim);
            expect(name + "ffn_gate", l.gate, c.dim, c.ff);
            expect(name + "ffn_up", l.up, c.dim, c.ff);
            expect(name + "ffn_down", l.down, c.ff, c.dim);
        }
    }
    void add(const char *name, int type, int cols, int rows, uint64_t offset, uint64_t bytes, uint32_t flags) {
        require(!engine && name && !flags, "invalid registration or transformed tensor");
        auto it = schema.find(name);
        require(it != schema.end(), "unexpected tensor name");
        auto &w = *it->second;
        require(w.type == -1, "duplicate tensor");
        require(w.cols == cols && w.rows == rows, "unexpected tensor dimensions");
        require(sd_valid_span(type, cols, rows, offset, bytes, file_size), "invalid tensor layout or range");
        w.offset = offset;
        w.type = type;
        w.stride = sd_stride(type, cols);
    }
    void ready() {
        require(!engine, "already loaded");
        std::vector<Weight *> ordered;
        for (const auto &item : schema) {
            Weight *w = item.second;
            if (w == &output && w->type == -1) continue;
            if (w->type == -1) throw std::runtime_error("missing " + item.first);
            ordered.push_back(w);
        }
        std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a->offset < b->offset; });
        uint64_t end = 0, weights = 0;
        for (const auto *w : ordered) {
            require(w->offset >= end, "overlapping tensors");
            end = w->offset + w->stride * w->rows;
            weights += end - w->offset;
        }
        // The disjoint spans fit the signed 64-bit file size. validate() bounds
        // the remaining products (including both FP32 KV histories) below 2^51.
        const size_t history = size_t(c.layers) * c.context * c.kv_heads * c.head_dim;
        const size_t score_count = size_t(c.context) * (c.device < 0 ? 1 : c.heads);
        std::unique_ptr<Backend> b;
        if (c.device == -1) {
            b = cpu();
        } else {
#if defined(SD_CUDA)
            const size_t floats = 2 * (history + c.dim + c.heads * c.head_dim + c.ff)
                                + c.vocab + score_count;
            b = cuda(c.device, weights + floats * sizeof(float));
#endif
            require(bool(b), "CUDA backend unavailable");
        }
        // Bounds in validate() keep every product below SIZE_MAX.
        const auto alloc = [&](size_t n) { return static_cast<float *>(b->allocate(n * sizeof(float))); };
        hidden = alloc(c.dim);
        input = alloc(c.dim);
        q = alloc(c.heads * c.head_dim);
        k = alloc(history);
        v = alloc(history);
        scores = alloc(score_count);
        attention = alloc(c.heads * c.head_dim);
        gate = alloc(c.ff);
        up = alloc(c.ff);
        logits = alloc(c.vocab);
        std::vector<uint8_t> chunk(4 * 1024 * 1024);
        for (auto *w : ordered) {
            const size_t bytes = w->stride * w->rows;
            w->data = static_cast<uint8_t *>(b->allocate(bytes));
            file.seekg(w->offset);
            for (size_t i = 0; i < bytes; i += chunk.size()) {
                const size_t n = std::min(bytes - i, chunk.size());
                require(bool(file.read(reinterpret_cast<char *>(chunk.data()), n)), "model read failed");
                b->upload(w->data + i, chunk.data(), n);
            }
        }
        if (output.type == -1) output = embedding;
        file.close();
        engine = std::move(b);
        running = true;
    }
    void configure(int first, int last, const float *u, uint64_t count, float strength) {
        require(!started, "projection locked after decoding starts");
        require(first >= 1 && first <= last && last <= c.layers, "invalid projection range");
        require(u && count == size_t(last - first + 1) * c.dim, "invalid projection shape");
        require(std::isfinite(strength) && strength >= 0 && strength <= 1, "invalid alpha");
        std::vector<float> candidate(u, u + count);
        for (size_t offset = 0; offset < count; offset += c.dim) {
            double norm2 = 0;
            for (int j = 0; j < c.dim; ++j) {
                const double value = candidate[offset + j];
                norm2 += value * value;
            }
            require(std::abs(norm2 - 1) <= 1e-5, "expected finite unit direction");
            const double scale = 1 / std::sqrt(norm2);
            for (int j = 0; j < c.dim; ++j) candidate[offset + j] *= scale;
        }
        directions.swap(candidate);
        begin_layer = first - 1;
        end_layer = last;
        alpha = strength;
    }
    void reset() {
        require(running, "session unavailable");
        // Future attention sees only 0..pos inclusive. Each slot is overwritten
        // before its first use, so no stale KV participates in a new sequence.
        pos = 0;
    }
    void step(int token, float *out, int count) {
        require(running, "session unavailable");
        require(pos < c.context, "context full");
        require(token >= 0 && token < c.vocab && out && count == c.vocab, "invalid token or output buffer");
        running = false; // A failed launch or non-finite state invalidates the session.
        auto &b = *engine;
        // Freeze before writing KV. Reset never changes the projection.
        if (!started && alpha != 0) {
            const size_t bytes = directions.size() * sizeof(float);
            auto *buffer = static_cast<float *>(b.allocate(bytes));
            b.upload(buffer, directions.data(), bytes);
            units = buffer;
        }
        started = true;
        b.row(embedding, token, hidden);
        const int stride = c.kv_heads * c.head_dim;
        for (int i = 0; i < c.layers; ++i) {
            const auto &l = layers[i];
            float *keys = k + size_t(i) * c.context * stride;
            float *values = v + size_t(i) * c.context * stride;
            float *key = keys + size_t(pos) * stride;
            b.norm(l.norm, hidden, input, c.rms_eps);
            b.project(l.q, input, q);
            b.project(l.k, input, key);
            b.project(l.v, input, values + size_t(pos) * stride);
            b.norm(l.q_scale, q, q, c.rms_eps, c.heads);
            b.norm(l.k_scale, key, key, c.rms_eps, c.kv_heads);
            b.rope(q, c.heads, c.head_dim, pos, c.rope_base);
            b.rope(key, c.kv_heads, c.head_dim, pos, c.rope_base);
            b.attend(c, q, keys, values, pos + 1, scores, attention);
            b.project(l.proj, attention, hidden, true);
            b.norm(l.post, hidden, input, c.rms_eps);
            b.project(l.gate, input, gate);
            b.project(l.up, input, up);
            b.swiglu(gate, up, c.ff);
            b.project(l.down, gate, hidden, true);
            if (units && i >= begin_layer && i < end_layer)
                b.remove_component(hidden, units + size_t(i - begin_layer) * c.dim, c.dim, alpha);
        }
        b.norm(output_norm, hidden, input, c.rms_eps);
        b.project(output, input, logits);
        b.download(out, logits, count);
        for (int i = 0; i < count; ++i) require(std::isfinite(out[i]), "non-finite output");
        ++pos;
        running = true;
    }
};

template<class Action>
int call(Action action) noexcept {
    error_text[0] = 0;
    try {
        action();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error_text, sizeof(error_text), "%s", e.what());
    } catch (...) {
        std::snprintf(error_text, sizeof(error_text), "unexpected native error");
    }
    return -1;
}
Session &session(void *p) {
    require(p != nullptr, "null session");
    return *static_cast<Session *>(p);
}
} // namespace
} // namespace dense

extern "C" {
uint32_t sd_abi_version() { return 1; }
int sd_has_cuda() {
#ifdef SD_CUDA
    return 1;
#else
    return 0;
#endif
}
const char *sd_last_error() { return dense::error_text; }
void *sd_create(const sd_config *cfg, const char *path) {
    dense::Session *s = nullptr;
    dense::call([&] {
        dense::require(cfg && path && *path, "missing configuration or filename");
        s = new dense::Session(*cfg, path);
    });
    return s;
}
int sd_tensor(void *s, const char *name, int32_t type, int32_t cols, int32_t rows,
              uint64_t offset, uint64_t bytes, uint32_t flags) {
    return dense::call([&] { dense::session(s).add(name, type, cols, rows, offset, bytes, flags); });
}
int sd_ready(void *s) { return dense::call([&] { dense::session(s).ready(); }); }
int sd_set_projection(void *s, int32_t first, int32_t last, const float *u, uint64_t count, float alpha) {
    return dense::call([&] { dense::session(s).configure(first, last, u, count, alpha); });
}
int sd_step(void *s, int32_t token, float *out, int32_t count) {
    return dense::call([&] { dense::session(s).step(token, out, count); });
}
int sd_reset(void *s) { return dense::call([&] { dense::session(s).reset(); }); }
void sd_destroy(void *s) { delete static_cast<dense::Session *>(s); }
}
