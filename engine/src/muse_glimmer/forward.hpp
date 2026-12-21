// engine/src/muse_glimmer/forward.hpp - the Muse-Glimmer 1.5 30B (GGUF architecture `muse-glimmer`) CPU forward.
//
// AtomicChat's Muse-Glimmer 1.5 30B is a decoder of 52 identical blocks over one residual stream.  The
// published file is dense (no routed experts); an expertified build (a router and NE routed SwiGLU
// experts a layer, ffn_gate_exps / ffn_up_exps / ffn_down_exps) runs the same forward with the MoE FFN.
// One block, as its tensor names say:
//
//   h = rms_norm(x, attn_norm)                       pre-norm
//   q = Wq h   k = Wk h   v = Wv h   z = Wz h        32 Q heads, 2 KV heads, head_dim 128 (GQA: 16 Q per KV)
//   q = rms_norm_per_head(q, q_norm)                  per-head RMSNorm over the 128 values
//   k = rms_norm_per_head(k, k_norm)
//   q, k = rope(q, k, position, base 500000)          interleaved rotation on sliding layers only
//   o = softmax(q k^T / sqrt(128) + mask) v           causal; on a sliding-window layer only the last
//                                                    `attention.sliding_window` keys are visible
//   o *= sigmoid(z)                                  the output gate (the separate attn_gate projection)
//   x += rms_norm(Wo o, post_attention_norm)          the post-norm on the sublayer's OUTPUT (sandwich)
//   h = rms_norm(x, ffn_norm)
//   x += rms_norm(FFN(h), post_ffw_norm)
//
// FFN is the dense SwiGLU Wdown(silu(Wgate h) * Wup h), or the MoE's router (softmax, top-k,
// renormalized) combining each selected expert's SwiGLU in a double accumulator - so an exactly
// uniform router over identical experts is the dense result bit for bit.
//
// The layer pattern is three sliding-window layers then one full-attention layer
// ([True, True, True, False] repeated 13 times, iRoPE-style): read as qsa_interval 4, full attention on
// layers 3, 7, ... (core::is_qsa_layer).
//
// Normalize embeddings before the first block. Scale head logits before softcapping.
//
// Where the file's metadata does not pin a detail, the choice is the one the engine's other GGUF paths
// make, and it is named here: RoPE is the interleaved rotation (llama.cpp's NORM style), the gate is
// sigmoid, and the post-norms normalize the sublayer output before the residual add.
//
// Header-only and GPU-free: the runner (src/muse_glimmer) backs WeightSource with a GGUF, the tests with
// in-memory arrays.  The tensor names and shapes are core::layer_tensors / core::global_tensors
// (family_layout.hpp); a tensor of the wrong shape is refused, never misread.

#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {

/// The interleaved rotation (llama.cpp's NORM style): pair (2i, 2i + 1) turns by pos * base^(-2i/D).
inline void rope(float* x, int64_t n_heads, int64_t D, int64_t pos, double base) {
    const int64_t half = D / 2;
    for (int64_t h = 0; h < n_heads; ++h) {
        float* v = x + h * D;
        for (int64_t i = 0; i < half; ++i) {
            const double theta = (double) pos * std::pow(base, -2.0 * (double) i / (double) D);
            const float cs = (float) std::cos(theta), sn = (float) std::sin(theta);
            const float a = v[2 * i], b = v[2 * i + 1];
            v[2 * i] = a * cs - b * sn;
            v[2 * i + 1] = a * sn + b * cs;
        }
    }
}

/// One model tensor as a 2-D matrix: `rows` output rows of `cols` inputs (GGUF shape [cols, rows],
/// dim 0 contiguous).
struct Mat {
    int64_t rows = 0;
    int64_t cols = 0;
    /// Row `r`, `cols` values.  Valid until the next call: a quantized source dequantizes into scratch.
    std::function<const float*(int64_t r)> row;
    /// Optional raw view for a GPU backend: the tensor's bytes as stored (GGUF row-major, `rows` rows of
    /// `raw_row_bytes`), `raw_type` a ggml type id.  nullptr: no raw view, so a GPU backend widens row() instead.
    /// The bytes outlive the Mat (they belong to the file).
    const uint8_t* raw = nullptr;
    uint32_t raw_type = 0;
    size_t raw_row_bytes = 0;
    // Optional synchronous range reader for compressed GPU weight uploads.
    using Consume = std::function<void(const uint8_t*, size_t)>;
    std::function<void(size_t, size_t, const Consume&)> stream_raw;
    void chunks(size_t offset, size_t bytes, const Consume& sink) const {
        if (!raw || rows <= 0 || !raw_row_bytes || size_t(rows) > SIZE_MAX / raw_row_bytes)
            throw std::runtime_error("Invalid Muse matrix");
        const size_t total = size_t(rows) * raw_row_bytes;
        if (offset > total || bytes > total - offset) throw std::runtime_error("Invalid Muse matrix range");
        if (!stream_raw) { sink(raw + offset, bytes); return; }
        size_t remaining = bytes;
        stream_raw(offset, bytes, [&](const uint8_t* data, size_t n) {
            if (n > remaining || (!data && n)) throw std::runtime_error("Invalid Muse read chunk");
            sink(data, n);
            remaining -= n;
        });
        if (remaining) throw std::runtime_error("Incomplete Muse read");
    }

    explicit operator bool() const { return rows > 0 && cols > 0 && static_cast<bool>(row); }
};

/// The model's tensors by GGUF name.  The forward never touches a file.
class WeightSource {
public:
    virtual ~WeightSource() = default;
    /// The tensor `name`, or an empty Mat when the model does not carry it.
    virtual Mat mat(const std::string& name) const = 0;
    /// A 1-D tensor's `n` values (a norm's weight), or nullptr when absent.
    virtual const float* vec(const std::string& name, int64_t n) const = 0;
};

/// Everything the forward needs besides the tensors: the geometry and the numeric settings of the
/// metadata that are not geometry.
struct Config {
    core::ModelGeometry g;
    int64_t sliding_window = 2048;   ///< attention.sliding_window: keys a sliding-window layer sees
    double rope_base = 500000.0;     ///< rope.freq_base
    float rms_eps = 1e-5f;           ///< attention.layer_norm_rms_epsilon
    float logit_softcap = 20.0f;     ///< final_logit_softcapping; 0 turns it off
    float logit_scale = 1.0f;        ///< logit_scale, applied before the softcap
};

/// Fills `cfg` from a `muse-glimmer` GGUF's metadata: the geometry and the numeric settings the forward
/// takes from the file.  False with `err` when the guard refuses the file.  Missing optional keys keep
/// the Config defaults.
inline bool config_from_gguf(const strata::GgufFile& meta, Config& cfg, std::string& err) {
    int64_t top_k = 0;
    if (!core::geometry_from_gguf(meta, cfg.g, top_k, err)) return false;
    const std::string p = "muse-glimmer.";
    auto get = [&](const char* key) { return meta.get(p + key); };
    if (const strata::MetaValue* v = get("attention.sliding_window")) cfg.sliding_window = (int64_t) v->u;
    if (const strata::MetaValue* v = get("rope.freq_base")) cfg.rope_base = v->num();
    if (const strata::MetaValue* v = get("attention.layer_norm_rms_epsilon")) cfg.rms_eps = (float) v->num();
    if (const strata::MetaValue* v = get("final_logit_softcapping")) cfg.logit_softcap = (float) v->num();
    if (const strata::MetaValue* v = get("logit_scale")) cfg.logit_scale = (float) v->num();
    cfg.g.rms_eps = cfg.rms_eps;
    return true;
}

/// Whether `layer` is a full-attention layer (the fourth of each group of four); the others are
/// sliding-window layers.
inline bool full_attention_layer(const core::ModelGeometry& g, int64_t layer) {
    return core::is_qsa_layer(g, layer);
}

/// Whether a query at `query` may read the key at `key` on `layer`: causal, and on a sliding-window
/// layer only the last `window` positions (key > query - window).
inline bool attends(const core::ModelGeometry& g, int64_t layer, int64_t query, int64_t key, int64_t window) {
    if (key < 0 || key > query) return false;
    if (full_attention_layer(g, layer)) return true;
    return key > query - window;
}

/// The family's runner entry point (src/muse_glimmer/muse_glimmer_main.cpp): the whole command line.
int run(int argc, char** argv);

/// The step contract of a Muse-Glimmer backend: the CPU reference Model below, and the CUDA model of a
/// CUDA build (src/muse_glimmer/muse_glimmer_gpu.cu, STRATA_HAVE_MUSE_GLIMMER_CUDA).  The runner drives one
/// through a pointer; both give the same tokens the same logits, to float rounding.
class Runner {
public:
    virtual ~Runner() = default;
    virtual const Config& config() const = 0;
    virtual void reset() = 0;
    // Greedy without penalties. Other samplers still require all scores.
    virtual bool step_top1(int64_t token, std::vector<float>& scratch, int64_t& best, std::string& err) {
        if (!step(token, scratch, err)) return false;
        best = 0;
        for (size_t i = 1; i < scratch.size(); ++i)
            if (scratch[i] > scratch[(size_t) best]) best = (int64_t) i;
        return true;
    }
    virtual bool step(int64_t token, std::vector<float>& logits, std::string& err) = 0;
    // Consume a non-final prompt token. Only the KV/index state is needed.
    virtual bool prefill_step(int64_t token, std::vector<float>& scratch, std::string& err) {
        return step(token, scratch, err);
    }
    // Ordinary prefill_many is KV-only. A backend can separately consume
    // a final group if it runs the LM head only on its last row.
    // Wider prompts are opt-in. The proposal protocol and verification
    // head keep their own fixed width regardless of the prompt setting.
    static constexpr size_t kDefaultPrefillRows = 8;
    static constexpr size_t kMaxPrefillRows = 128;
    static constexpr size_t kMaxVerifyRows = 8;
    static constexpr size_t kMaxVerifySpan = 4 * kMaxVerifyRows;
    virtual size_t prefill_width() const { return 1; }
    virtual bool can_finish_prompt(size_t) const { return false; }
    virtual bool finish_prompt(std::span<const int64_t>, std::vector<float>&, int64_t*, std::string& err) {
        err = "batched prompt head unavailable";
        return false;
    }
    // Exact greedy verification consumes only the accepted input prefix.
    // A zero width disables proposals, including around a QSA phase change.
    virtual size_t verify_width() const { return 0; }
    virtual size_t verify_capacity() const { return verify_width(); }
    virtual bool has_neural_draft() const { return false; }
    // A streamed Q8 model owns a single target row. No speculative KV writes.
    virtual bool serial_verification() const { return false; }
    virtual bool propose(std::span<const int32_t>, std::span<int64_t>, bool&, std::string& err) {
        err = "Julietta proposal unavailable";
        return false;
    }
    virtual bool verify_history(std::span<const int64_t>, std::span<int64_t>,
                                size_t&, std::vector<float>&, std::string& err) {
        err = "Muse history verification unavailable";
        return false;
    }
    virtual bool prefill_many(std::span<const int64_t> ids, std::vector<float>& scratch, std::string& err) {
        for (const auto id : ids)
            if (!prefill_step(id, scratch, err)) return false;
        return true;
    }
    virtual int64_t position() const = 0;
    // A hint only. CPU and streaming implementations grow on demand.
    virtual bool prepare_prompt(size_t, std::string&) { return true; }
};

/// The router's decision for one token: the selected experts (highest score first) and their
/// renormalized weights.  The CPU reference and the CUDA path share it, so they route alike.
struct Routing {
    std::vector<int64_t> experts;
    std::vector<double> weights;
};
inline Routing route_token(const float* logits, const float* bias, int64_t n_expert, int64_t top_k) {
    std::vector<float> p((size_t) n_expert);
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t e = 0; e < n_expert; ++e) {
        p[(size_t) e] = logits[e] + (bias != nullptr ? bias[e] : 0.0f);
        mx = std::max(mx, p[(size_t) e]);
    }
    double sum = 0.0;
    for (float& t : p) {
        t = std::exp(t - mx);
        sum += t;
    }
    for (float& t : p) t = (float) (t / sum);
    std::vector<int64_t> order((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = e;
    std::stable_sort(order.begin(), order.end(),
                     [&](int64_t a, int64_t b) { return p[(size_t) a] > p[(size_t) b]; });
    Routing r;
    double wsum = 0.0;
    for (int64_t i = 0; i < top_k; ++i) wsum += p[(size_t) order[(size_t) i]];
    if (wsum <= 0.0) wsum = 1.0;
    for (int64_t i = 0; i < top_k; ++i) {
        r.experts.push_back(order[(size_t) i]);
        r.weights.push_back((double) p[(size_t) order[(size_t) i]] / wsum);
    }
    return r;
}

/// The forward's recurrent state: one decode step at a time, positions 0.. in order.
class Model final : public Runner {
public:
    // Optional CPU validation hook. Layer -1 is the normalized token embedding.
    using Trace = void (*)(int64_t position, int64_t layer, const std::vector<float>& residual);
    Model(Config config, const WeightSource& weights, Trace trace = nullptr)
        : cfg_(std::move(config)), w_(weights), trace_(trace) {
        const core::ModelGeometry& g = cfg_.g;
        if (g.family != ModelFamily::MuseGlimmer)
            throw std::runtime_error("Muse-Glimmer forward: the geometry is not the Muse-Glimmer family");
        if (g.n_layers <= 0) throw std::runtime_error("Muse-Glimmer forward: the layer count must be positive");
        if (g.qsa_interval != 4)
            throw std::runtime_error("Muse-Glimmer forward: only the 3 sliding : 1 full pattern (interval 4) is implemented");
        if (g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim % 2 != 0 || g.n_head % g.n_head_kv != 0)
            throw std::runtime_error("Muse-Glimmer forward: the attention head counts are inconsistent");
        if (g.n_embd <= 0 || g.n_ff <= 0 || g.n_vocab <= 0)
            throw std::runtime_error("Muse-Glimmer forward: the embedding, FFN or vocabulary width is not positive");
        if (g.n_expert > 1 && (g.n_expert_used <= 0 || g.n_expert_used > g.n_expert))
            throw std::runtime_error("Muse-Glimmer forward: expert_used_count is out of range");
        if (cfg_.sliding_window <= 0) throw std::runtime_error("Muse-Glimmer forward: attention.sliding_window must be positive");
        if (!(cfg_.rms_eps > 0)) throw std::runtime_error("Muse-Glimmer forward: the RMS epsilon must be positive");
        if (!(cfg_.rope_base > 0)) throw std::runtime_error("Muse-Glimmer forward: rope.freq_base must be positive");
        kv_.assign((size_t) g.n_layers, {});
        cap_ = 0;
    }

    const Config& config() const override { return cfg_; }

    /// Forgets every token: the KV cache of every layer.
    void reset() override {
        pos_ = 0;
        for (auto& c : kv_) std::fill(c.begin(), c.end(), 0.0f);
    }

    /// Runs token `token` at the current position and fills `logits` (n_vocab).  False with `err` when
    /// the metadata or a tensor cannot be read.
    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        try {
            const core::ModelGeometry& g = cfg_.g;
            if (token < 0 || token >= g.n_vocab) {
                err = "Muse-Glimmer forward: token " + std::to_string(token) + " is outside the vocabulary (0.." +
                      std::to_string(g.n_vocab - 1) + ")";
                return false;
            }
            reserve(pos_ + 1);
            const int64_t N = g.n_embd, H = g.n_head, KVH = g.n_head_kv, D = g.head_dim;
            const int64_t QW = H * D, KVW = KVH * D;
            std::vector<float> x((size_t) N);
            {
                Mat e = need_mat("token_embd.weight", g.n_vocab, N);
                const float* row = e.row(token);
                std::copy(row, row + N, x.begin());
                rms_norm(x.data(), nullptr, N, cfg_.rms_eps);
                if (trace_) trace_(pos_, -1, x);
            }
            std::vector<float> h, q, k, v, z, o, aout, fg, fu, fd;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                // ---- attention half
                h = x;
                rms_norm(h.data(), need_vec(tn(l, "attn_norm.weight"), N), N, cfg_.rms_eps);
                q.assign((size_t) QW, 0.0f); k.assign((size_t) KVW, 0.0f);
                v.assign((size_t) KVW, 0.0f); z.assign((size_t) QW, 0.0f);
                {
                    Mat mq = layer_mat(l, "attn_q.weight", QW, N);
                    Mat mk = layer_mat(l, "attn_k.weight", KVW, N);
                    Mat mv = layer_mat(l, "attn_v.weight", KVW, N);
                    Mat mg = layer_mat(l, "attn_gate.weight", QW, N);
                    gemv(mq, h.data(), q.data());
                    gemv(mk, h.data(), k.data());
                    gemv(mv, h.data(), v.data());
                    gemv(mg, h.data(), z.data());
                }
                const float* qn = need_vec(tn(l, "attn_q_norm.weight"), D);
                const float* kn = need_vec(tn(l, "attn_k_norm.weight"), D);
                for (int64_t i = 0; i < H; ++i) rms_norm(q.data() + i * D, qn, D, cfg_.rms_eps);
                for (int64_t i = 0; i < KVH; ++i) rms_norm(k.data() + i * D, kn, D, cfg_.rms_eps);
                // Muse iRoPE follows the SWA pattern. Full attention has no rotary positions.
                if (!full_attention_layer(g, l)) {
                    rope(q.data(), H, D, pos_, cfg_.rope_base);
                    rope(k.data(), KVH, D, pos_, cfg_.rope_base);
                }
                // this position's K/V, two blocks per position ([K | V])
                std::vector<float>& cache = kv_[(size_t) l];
                std::copy(k.begin(), k.end(), cache.begin() + (ptrdiff_t) (2 * pos_ * KVW));
                std::copy(v.begin(), v.end(), cache.begin() + (ptrdiff_t) (2 * pos_ * KVW + KVW));
                attention(g, l, q, cache, o);
                for (int64_t i = 0; i < QW; ++i) o[(size_t) i] *= sigmoid(z[(size_t) i]);
                aout.assign((size_t) N, 0.0f);
                {
                    Mat mo = layer_mat(l, "attn_output.weight", N, QW);
                    gemv(mo, o.data(), aout.data());
                }
                rms_norm(aout.data(), need_vec(tn(l, "post_attention_norm.weight"), N), N, 1e-8f);
                for (int64_t i = 0; i < N; ++i) x[(size_t) i] += aout[(size_t) i];
                // ---- FFN half
                h = x;
                rms_norm(h.data(), need_vec(tn(l, "ffn_norm.weight"), N), N, cfg_.rms_eps);
                fd.assign((size_t) N, 0.0f);
                if (g.n_expert > 1)
                    moe_ffn(l, h, fd);
                else
                    dense_ffn(l, h, fd);
                rms_norm(fd.data(), need_vec(tn(l, "post_ffw_norm.weight"), N), N, 1e-8f);
                for (int64_t i = 0; i < N; ++i) x[(size_t) i] += fd[(size_t) i];
                if (trace_) trace_(pos_, l, x);
            }
            // ---- the head: output_norm, the output projection, the scale, the softcap
            rms_norm(x.data(), need_vec("output_norm.weight", N), N, cfg_.rms_eps);
            Mat out = need_mat("output.weight", g.n_vocab, N);
            logits.assign((size_t) g.n_vocab, 0.0f);
            gemv(out, x.data(), logits.data());
            for (float& t : logits) {
                t *= cfg_.logit_scale;
                if (cfg_.logit_softcap > 0.0f) t = cfg_.logit_softcap * std::tanh(t / cfg_.logit_softcap);
            }
            ++pos_;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    /// The number of tokens run so far.
    int64_t position() const override { return pos_; }

private:
    static constexpr int64_t kInitialContext = 16;

    // ---- small numeric helpers -------------------------------------------------------------------
    static float silu(float x) { return x / (1.0f + std::exp(-x)); }
    static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static void rms_norm(float* x, const float* w, int64_t n, float eps) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
        const float r = 1.0f / std::sqrt((float) (s / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) x[i] = x[i] * r * (w ? w[i] : 1.0f);
    }

    /// y[r] = dot(W row (row0 + r), x), r < nrows.
    static void gemv_rows(Mat& m, const float* x, float* y, int64_t row0, int64_t nrows) {
        for (int64_t r = 0; r < nrows; ++r) {
            const float* row = m.row(row0 + r);
            double acc = 0.0;
            for (int64_t i = 0; i < m.cols; ++i) acc += (double) row[i] * x[i];
            y[r] = (float) acc;
        }
    }
    static void gemv(Mat& m, const float* x, float* y) { gemv_rows(m, x, y, 0, m.rows); }

    // ---- the FFNs ----------------------------------------------------------------------------------
    /// The dense SwiGLU FFN of a layer.
    void dense_ffn(int64_t l, const std::vector<float>& h, std::vector<float>& y) {
        const int64_t FF = cfg_.g.n_ff, N = cfg_.g.n_embd;
        std::vector<float> fg((size_t) FF), fu((size_t) FF);
        Mat mg = layer_mat(l, "ffn_gate.weight", FF, N);
        Mat mu = layer_mat(l, "ffn_up.weight", FF, N);
        Mat md = layer_mat(l, "ffn_down.weight", N, FF);
        gemv(mg, h.data(), fg.data());
        gemv(mu, h.data(), fu.data());
        for (int64_t i = 0; i < FF; ++i) fg[(size_t) i] = silu(fg[(size_t) i]) * fu[(size_t) i];
        gemv(md, fg.data(), y.data());
    }
    /// The expertified FFN: the router (softmax, top-k, renormalized), each selected expert's SwiGLU,
    /// combined.  The combine accumulates in double and rounds once, so the exact 1/E-uniform case with
    /// identical experts is the dense path bit for bit (E a power of two; MoE-4 is the expertifier's).
    void moe_ffn(int64_t l, const std::vector<float>& h, std::vector<float>& y) {
        const core::ModelGeometry& g = cfg_.g;
        const int64_t NE = g.n_expert, K = g.n_expert_used, FF = g.n_ff, N = g.n_embd;
        if (K <= 0 || K > NE) throw std::runtime_error("Muse-Glimmer forward: expert_used_count is out of range");
        std::vector<float> rl((size_t) NE, 0.0f);
        {
            Mat mr = layer_mat(l, "ffn_gate_inp.weight", NE, N);
            gemv(mr, h.data(), rl.data());
        }
        const float* bias = w_.vec(tn(l, "exp_probs_b.bias"), NE);   // nullptr when the file has none
        const Routing rt = route_token(rl.data(), bias, NE, K);
        Mat gate = layer_mat(l, "ffn_gate_exps.weight", FF * NE, N);
        Mat up = layer_mat(l, "ffn_up_exps.weight", FF * NE, N);
        Mat down = layer_mat(l, "ffn_down_exps.weight", N * NE, FF);
        std::vector<double> acc((size_t) N, 0.0);
        std::vector<float> fg((size_t) FF), fu((size_t) FF), ed((size_t) N);
        for (size_t i = 0; i < rt.experts.size(); ++i) {
            const int64_t e = rt.experts[i];
            const double we = rt.weights[i];
            gemv_rows(gate, h.data(), fg.data(), e * FF, FF);
            gemv_rows(up, h.data(), fu.data(), e * FF, FF);
            for (int64_t j = 0; j < FF; ++j) fg[(size_t) j] = silu(fg[(size_t) j]) * fu[(size_t) j];
            gemv_rows(down, fg.data(), ed.data(), e * N, N);
            for (int64_t j = 0; j < N; ++j) acc[(size_t) j] += we * (double) ed[(size_t) j];
        }
        y.assign((size_t) N, 0.0f);
        for (int64_t i = 0; i < N; ++i) y[(size_t) i] = (float) acc[(size_t) i];
    }

    // ---- tensor access ----------------------------------------------------------------------------
    Mat need_mat(const std::string& name, int64_t rows, int64_t cols) const {
        Mat m = w_.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer forward: the model has no tensor " + name);
        if (m.rows != rows || m.cols != cols)
            throw std::runtime_error("Muse-Glimmer forward: " + name + " is [" + std::to_string(m.cols) + ", " +
                                     std::to_string(m.rows) + "], the forward needs [" + std::to_string(cols) + ", " +
                                     std::to_string(rows) + "]");
        return m;
    }
    const float* need_vec(const std::string& name, int64_t n) const {
        const float* v = w_.vec(name, n);
        if (v == nullptr) throw std::runtime_error("Muse-Glimmer forward: the model has no tensor " + name);
        return v;
    }
    std::string tn(int64_t layer, const char* suffix) const {
        return "blk." + std::to_string(layer) + "." + suffix;
    }
    Mat layer_mat(int64_t layer, const char* suffix, int64_t rows, int64_t cols) const {
        return need_mat(tn(layer, suffix), rows, cols);
    }

    // ---- memory -----------------------------------------------------------------------------------
    void reserve(int64_t cap) {
        if (cap <= cap_) return;
        const int64_t want = std::max<int64_t>(cap, cap_ * 2);
        const core::ModelGeometry& g = cfg_.g;
        const int64_t kvw = g.n_head_kv * g.head_dim;
        for (auto& c : kv_) c.resize((size_t) (2 * want * kvw), 0.0f);   // resize keeps the earlier tokens
        cap_ = want;
    }

    // ---- attention --------------------------------------------------------------------------------
    void attention(const core::ModelGeometry& g, int64_t l, const std::vector<float>& q,
                   const std::vector<float>& cache, std::vector<float>& out) {
        const int64_t H = g.n_head, KVH = g.n_head_kv, D = g.head_dim;
        const int64_t kvw = KVH * D, group = H / KVH;
        const int64_t lo = full_attention_layer(g, l) ? 0 : std::max<int64_t>(0, pos_ - cfg_.sliding_window + 1);
        const int64_t n = pos_ - lo + 1;
        out.assign((size_t) (H * D), 0.0f);
        std::vector<float> sc((size_t) n), prob((size_t) n);
        const float scale = 1.0f / std::sqrt((float) D);
        for (int64_t head = 0; head < H; ++head) {
            const int64_t kvh = head / group;
            const float* qh = q.data() + head * D;
            float best = -std::numeric_limits<float>::infinity();
            for (int64_t i = 0; i < n; ++i) {
                const int64_t p = lo + i;
                const float* kk = cache.data() + p * 2 * kvw + kvh * D;
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qh[d] * kk[d];
                sc[(size_t) i] = s * scale;
                best = std::max(best, sc[(size_t) i]);
            }
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                prob[(size_t) i] = std::exp(sc[(size_t) i] - best);
                sum += prob[(size_t) i];
            }
            for (int64_t i = 0; i < n; ++i) {
                const float p = prob[(size_t) i] / sum;
                const int64_t at = lo + i;
                const float* vv = cache.data() + at * 2 * kvw + kvw + kvh * D;
                for (int64_t d = 0; d < D; ++d) out[(size_t) (head * D + d)] += p * vv[d];
            }
        }
    }

    Config cfg_;
    const WeightSource& w_;
    Trace trace_;
    int64_t pos_ = 0, cap_ = 0;
    std::vector<std::vector<float>> kv_;   // per layer: [cap][K | V]
};

}  // namespace strata::muse_glimmer
