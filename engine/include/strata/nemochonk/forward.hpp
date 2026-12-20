// include/strata/nemochonk/forward.hpp - the NemoChonk (GGUF architecture `nemochonk`) CPU forward.
//
// NemoChonk-Nano-95B-A7B is Mistral 5 Nano (Mistral AI / NVIDIA): a hybrid decoder of 40 trunk blocks
// over a three-stream wide residual ("hyper-connections").  Each block is one mixer and, on most
// blocks, one feed-forward:
//
//   mixer   Gated DeltaProduct (GDP), a gated delta rule with `householder` (3) updates per token, on
//           the blocks whose `attention.head_count_kv` entry is 0; sparse multi-query attention
//           (MQA: n_head Q heads x head_dim, one KV head, NO positional encoding) on the rest.
//   FFN     a plain dense FFN, a latent "shortcut" MoE (512 routed experts top-10 plus one shared
//           expert through a 768-wide latent), or nothing.  The masks are in core::ModelGeometry.
//
// The wide residual (3 streams of n_embd):
//     read(w, norm)      h = rms_norm(sum_s w[s] * X[s], norm)
//     write(mix, w, y)   X[s] = sum_t mix[s][t] * X[t] + w[s] * y
// The mixer reads and writes its own site; the FFN reads the streams after the mixer's write, and
// the MoE's router + routed experts read the streams from BEFORE it (the "shortcut" input), through
// ffn_pre_exp_norm.  The shared expert reads the FFN's input.  The head is read(hc_head_read,
// output_norm), then the output projection.
//
// Per-layer mixer (GDP), `h` groups of state `d`, `v` values per group, `r` Householder steps:
//   qkv = silu(conv1d4([Wq x | Wk x | Wv x]))
//   q = l2norm(q) / sqrt(d); k = l2norm(k) per step; beta = sigmoid(Wb x)
//   g = softplus(Wa x + dt_b) * A     (clamped to [decay_min, 0] when decay_min < 0)
//   per group, per step j: S *= exp(g) on j = 0 only; delta = (v_j - S k_j) * beta_j; S += delta k_j^T
//   o = S q on the last step only; o *= silu(Wg x); o = rms_norm_per_v_head(o) * ssm_norm; y = Wo o
//
// The attention layer is MQA with a DeepSeek-style sparse indexer: when the context is longer than
// `indexer_top_k`, the query attends only to the keys the indexer scores highest:
//   k_i = LayerNorm(W_ik x); q_i = LayerNorm(W_iq_norm x) W_iq_b; w = W_ip x / sqrt(i_heads * i_dim)
//   score(p) = sum_h w[h] * relu(q_i[h] . k_i[p])       (causal)
//
// Header-only and GPU-free: the runner (src/nemochonk) backs WeightSource with a GGUF, the tests with
// in-memory arrays.  The tensor names and shapes are core::layer_tensors / core::global_tensors
// (family_layout.hpp); a tensor of the wrong shape is refused, never misread.

#pragma once

#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

/// One model tensor as a 2-D matrix: `rows` output rows of `cols` inputs (GGUF shape [cols, rows],
/// dim 0 contiguous).  A 3-D expert tensor reads as rows = ff * experts: expert e is rows
/// [e*ff, (e+1)*ff).
struct Mat {
    int64_t rows = 0;
    int64_t cols = 0;
    /// Row `r`, `cols` values.  Valid until the next call: a quantized source dequantizes into scratch.
    std::function<const float*(int64_t r)> row;
    /// Optional raw view for a GPU backend: the tensor's bytes as stored (GGUF row-major, `rows` rows
    /// of `raw_row_bytes`), `raw_type` a quant::Type id.  nullptr: no raw view, so a GPU backend
    /// widens row() on the host instead.  The bytes outlive the Mat (they belong to the file).
    const uint8_t* raw = nullptr;
    uint32_t raw_type = 0;
    size_t raw_row_bytes = 0;

    explicit operator bool() const { return rows > 0 && cols > 0 && static_cast<bool>(row); }
};

/// The model's tensors by GGUF name.  The forward never touches a file.
class WeightSource {
public:
    virtual ~WeightSource() = default;
    /// The tensor `name`, or an empty Mat when the model does not carry it.
    virtual Mat mat(const std::string& name) const = 0;
    /// A 1-D tensor's `n` values (a norm's weight, a bias, ssm_a, dt), or nullptr when absent.
    virtual const float* vec(const std::string& name, int64_t n) const = 0;
};

/// Everything the forward needs besides the tensors: the geometry (which carries the per-layer
/// masks) and the few numeric settings the metadata holds.
struct Config {
    core::ModelGeometry g;
    int64_t top_k = 10;                 ///< expert_used_count: routed experts per token
    int64_t householder = 3;            ///< GDP's delta-rule updates per token
    int64_t indexer_top_k = 2048;       ///< attention.indexer.top_k: keys kept when the context is longer
    float rms_eps = 1e-5f;              ///< attention.layer_norm_rms_epsilon
    float ln_eps = 1e-6f;               ///< the indexer's LayerNorm epsilon
    float relu_clamp = 16.0f;           ///< squared ReLU's tanh clamp: (16 tanh(relu(x)/16))^2
    float routed_scale = 1.0f;          ///< expert_weights_scale (3.16 on the published file)
    float decay_min = 0.0f;             ///< ssm.decay_min (a lower bound on g) when negative
    bool weights_norm = true;           ///< expert_weights_norm: renormalize the selected router weights
    bool router_bias_on_logits = false; ///< router_bias_space == "logit" (Nano is "score")
};

/// The step contract of a NemoChonk backend: the CPU reference Model below, and the CUDA model of a
/// CUDA build (src/nemochonk/nemochonk_gpu.cu, opt-in through STRATA_NEMOCHONK_CUDA=1).  The runner
/// drives one through a pointer; both give the same tokens the same logits, to float rounding.
class Runner {
public:
    virtual ~Runner() = default;
    virtual const Config& config() const = 0;
    virtual void reset() = 0;
    virtual bool prefill_step(int64_t token, std::vector<float>& scratch, std::string& err) {
        return step(token, scratch, err);
    }
    // Greedy without penalties. Other samplers still require all scores.
    virtual bool step_top1(int64_t token, std::vector<float>& scratch, int64_t& best, std::string& err) {
        if (!step(token, scratch, err)) return false;
        best = 0;
        for (size_t i = 1; i < scratch.size(); ++i)
            if (scratch[i] > scratch[(size_t) best]) best = (int64_t) i;
        return true;
    }
    virtual bool step(int64_t token, std::vector<float>& logits, std::string& err) = 0;
    virtual int64_t position() const = 0;
};

/// The forward's recurrent state: one decode step at a time, positions 0.. in order.
class Model final : public Runner {
public:
    Model(Config config, const WeightSource& weights) : cfg_(std::move(config)), w_(weights) {
        const core::ModelGeometry& g = cfg_.g;
        if (g.family != ModelFamily::NemoChonk)
            throw std::runtime_error("NemoChonk forward: the geometry is not the NemoChonk family");
        if (g.n_layers <= 0 || g.n_layers > 64)
            throw std::runtime_error("NemoChonk forward: the layer count is not 1..64");
        hc_ = g.hc;
        if (hc_ <= 0) throw std::runtime_error("NemoChonk forward: hyper_connection.count must be positive");
        if (g.ssm_v_heads != g.ssm_k_heads)
            throw std::runtime_error("NemoChonk forward: ssm.time_step_rank != ssm.group_count, a GDP variant this "
                                     "forward does not implement");
        gr_ = g.ssm_k_heads;
        sd_ = g.ssm_state_size;
        sv_ = g.ssm_value_dim / gr_;
        if (gr_ <= 0 || sd_ <= 0 || sv_ <= 0 || g.ssm_value_dim % gr_ != 0)
            throw std::runtime_error("NemoChonk forward: GDP group / state / value dimensions are inconsistent");
        if (cfg_.householder < 1) throw std::runtime_error("NemoChonk forward: the Householder count must be positive");
        ch_ = gr_ * sd_ + cfg_.householder * (gr_ * sd_ + gr_ * sv_);
        if (g.ssm_d_conv < 1) throw std::runtime_error("NemoChonk forward: ssm.conv_kernel must be positive");
        if (g.n_expert <= 0 || cfg_.top_k <= 0 || cfg_.top_k > g.n_expert)
            throw std::runtime_error("NemoChonk forward: expert_count / expert_used_count are out of range");
        if (g.n_ff_latent <= 0 || g.n_ff <= 0 || g.n_ff_shexp <= 0)
            throw std::runtime_error("NemoChonk forward: the MoE widths are not positive");
        if (g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_head % g.n_head_kv != 0)
            throw std::runtime_error("NemoChonk forward: the attention head counts are inconsistent");
        kv_ = std::vector<std::vector<float>>((size_t) g.n_layers);
        idxk_ = std::vector<std::vector<float>>((size_t) g.n_layers);
        ssm_ = std::vector<std::vector<float>>((size_t) g.n_layers);
        conv_ = std::vector<std::vector<float>>((size_t) g.n_layers);
        streams_.assign((size_t) (hc_ * g.n_embd), 0.0f);
        const int64_t kvw = g.n_head_kv * g.head_dim;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (core::is_qsa_layer(g, l)) {
                kv_[(size_t) l].assign((size_t) (2 * kInitialContext * kvw), 0.0f);
                idxk_[(size_t) l].assign((size_t) (kInitialContext * g.idx_key_dim), 0.0f);
            } else {
                ssm_[(size_t) l].assign((size_t) (gr_ * sd_ * sd_), 0.0f);
                conv_[(size_t) l].assign((size_t) ((g.ssm_d_conv - 1) * ch_), 0.0f);
            }
        }
        cap_ = kInitialContext;
    }

    const Config& config() const override { return cfg_; }

    /// Forgets every token: streams, KV, indexer keys, GDP state and conv state.
    void reset() override {
        pos_ = 0;
        std::fill(streams_.begin(), streams_.end(), 0.0f);
        for (auto& c : kv_) std::fill(c.begin(), c.end(), 0.0f);
        for (auto& c : idxk_) std::fill(c.begin(), c.end(), 0.0f);
        for (auto& c : ssm_) std::fill(c.begin(), c.end(), 0.0f);
        for (auto& c : conv_) std::fill(c.begin(), c.end(), 0.0f);
    }

    /// Runs token `token` at the current position and fills `logits` (n_vocab).  False with `err` when
    /// the metadata or a tensor cannot be read.
    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        try {
            const core::ModelGeometry& g = cfg_.g;
            if (token < 0 || token >= g.n_vocab) {
                err = "NemoChonk forward: token " + std::to_string(token) + " is outside the vocabulary (0.." +
                      std::to_string(g.n_vocab - 1) + ")";
                return false;
            }
            reserve(pos_ + 1);
            // embedding, repeated over the wide residual's streams
            {
                Mat e = need_mat("token_embd.weight", g.n_vocab, g.n_embd);
                const float* row = e.row(token);
                for (int64_t s = 0; s < hc_; ++s)
                    std::copy(row, row + g.n_embd, streams_.begin() + (ptrdiff_t) (s * g.n_embd));
            }
            std::vector<float> cur, shortcut;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                read_streams(l, "hc_attn_read.weight", "attn_norm.weight", cur);
                const bool moe = (g.moe_layer_mask >> l) & 1ull;
                if (moe) read_streams(l, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", shortcut);
                if (core::is_qsa_layer(g, l))
                    attention(l, cur);
                else
                    gdp(l, cur);
                write_streams(l, "hc_attn_mix.weight", "hc_attn_write.weight", cur);
                const bool dense = (g.dense_ffn_layer_mask >> l) & 1ull;
                if (!moe && !dense) continue;
                read_streams(l, "hc_ffn_read.weight", "ffn_norm.weight", cur);
                std::vector<float> y;
                if (moe)
                    moe_ffn(l, cur, shortcut, y);
                else
                    dense_ffn(l, cur, y);
                write_streams(l, "hc_ffn_mix.weight", "hc_ffn_write.weight", y);
            }
            // head: one last read of the streams (no layer), then the output projection
            std::vector<float> x;
            read_streams(-1, "hc_head_read.weight", "output_norm.weight", x);
            Mat out = need_mat("output.weight", g.n_vocab, g.n_embd);
            logits.assign((size_t) g.n_vocab, 0.0f);
            gemv(out, x.data(), logits.data(), 0, g.n_vocab);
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
    static void rms_norm(float* x, const float* w, int64_t n, float eps) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
        const float r = 1.0f / std::sqrt((float) (s / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) x[i] = x[i] * r * w[i];
    }
    static void layer_norm(float* out, const float* x, const float* w, const float* b, int64_t n, float eps) {
        double mean = 0.0;
        for (int64_t i = 0; i < n; ++i) mean += x[i];
        mean /= (double) n;
        double var = 0.0;
        for (int64_t i = 0; i < n; ++i) var += ((double) x[i] - mean) * ((double) x[i] - mean);
        var /= (double) n;
        const float r = 1.0f / std::sqrt((float) var + eps);
        for (int64_t i = 0; i < n; ++i) out[i] = ((float) ((double) x[i] - mean)) * r * w[i] + b[i];
    }
    static void l2_norm(float* x, int64_t n, float eps) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
        const float r = 1.0f / std::sqrt((float) s + eps);
        for (int64_t i = 0; i < n; ++i) x[i] *= r;
    }
    static float silu(float x) { return x / (1.0f + std::exp(-x)); }
    static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
    float act(float x) const {
        const float r = std::max(x, 0.0f);
        const float t = cfg_.relu_clamp * std::tanh(r / cfg_.relu_clamp);
        return t * t;
    }
    /// y[r] = dot(W row (row0 + r), x), r < nrows.
    static void gemv(Mat& m, const float* x, float* y, int64_t row0, int64_t nrows) {
        for (int64_t r = 0; r < nrows; ++r) {
            const float* row = m.row(row0 + r);
            double acc = 0.0;
            for (int64_t i = 0; i < m.cols; ++i) acc += (double) row[i] * x[i];
            y[r] = (float) acc;
        }
    }

    // ---- tensor access ----------------------------------------------------------------------------
    Mat need_mat(const std::string& name, int64_t rows, int64_t cols) const {
        Mat m = w_.mat(name);
        if (!m)
            throw std::runtime_error("NemoChonk forward: the model has no tensor " + name);
        if (m.rows != rows || m.cols != cols)
            throw std::runtime_error("NemoChonk forward: " + name + " is [" + std::to_string(m.cols) + ", " +
                                     std::to_string(m.rows) + "], the forward needs [" + std::to_string(cols) + ", " +
                                     std::to_string(rows) + "]");
        return m;
    }
    const float* need_vec(const std::string& name, int64_t n) const {
        const float* v = w_.vec(name, n);
        if (v == nullptr) throw std::runtime_error("NemoChonk forward: the model has no tensor " + name);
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
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (core::is_qsa_layer(g, l)) {
                kv_[(size_t) l].resize((size_t) (2 * want * kvw), 0.0f);   // resize keeps the earlier tokens
                idxk_[(size_t) l].resize((size_t) (want * g.idx_key_dim), 0.0f);
            }
        }
        cap_ = want;
    }

    // ---- wide residual ----------------------------------------------------------------------------
    void read_streams(int64_t layer, const char* wname, const char* norm, std::vector<float>& out) const {
        const core::ModelGeometry& g = cfg_.g;
        const std::string name = layer < 0 ? std::string(wname) : tn(layer, wname);
        const std::string nname = layer < 0 ? std::string(norm) : tn(layer, norm);
        const float* w = need_vec(name, hc_);
        out.assign((size_t) g.n_embd, 0.0f);
        for (int64_t s = 0; s < hc_; ++s)
            for (int64_t i = 0; i < g.n_embd; ++i)
                out[(size_t) i] += w[s] * streams_[(size_t) (s * g.n_embd + i)];
        rms_norm(out.data(), need_vec(nname, g.n_embd), g.n_embd, cfg_.rms_eps);
    }
    void write_streams(int64_t layer, const char* mixname, const char* wname, const std::vector<float>& update) {
        const core::ModelGeometry& g = cfg_.g;
        Mat mix = layer_mat(layer, mixname, hc_, hc_);
        const float* w = need_vec(tn(layer, wname), hc_);
        std::vector<float> mixed((size_t) (hc_ * g.n_embd), 0.0f);
        for (int64_t s = 0; s < hc_; ++s) {
            const float* row = mix.row(s);
            for (int64_t t = 0; t < hc_; ++t) {
                if (row[t] == 0.0f) continue;
                for (int64_t i = 0; i < g.n_embd; ++i)
                    mixed[(size_t) (s * g.n_embd + i)] += row[t] * streams_[(size_t) (t * g.n_embd + i)];
            }
        }
        for (int64_t s = 0; s < hc_; ++s)
            for (int64_t i = 0; i < g.n_embd; ++i)
                streams_[(size_t) (s * g.n_embd + i)] = mixed[(size_t) (s * g.n_embd + i)] + w[s] * update[(size_t) i];
    }

    // ---- attention (sparse MQA) --------------------------------------------------------------------
    void attention(int64_t l, std::vector<float>& x) {
        const core::ModelGeometry& g = cfg_.g;
        const int64_t H = g.n_head, KVH = g.n_head_kv, D = g.head_dim, N = g.n_embd;
        const int64_t kvw = KVH * D;
        std::vector<float> q((size_t) (H * D)), k((size_t) kvw), v((size_t) kvw);
        {
            Mat mq = layer_mat(l, "attn_q.weight", H * D, N);
            Mat mk = layer_mat(l, "attn_k.weight", kvw, N);
            Mat mv = layer_mat(l, "attn_v.weight", kvw, N);
            gemv(mq, x.data(), q.data(), 0, H * D);
            gemv(mk, x.data(), k.data(), 0, kvw);
            gemv(mv, x.data(), v.data(), 0, kvw);
        }
        // this position's K/V, two blocks per position ([K | V])
        std::copy(k.begin(), k.end(), kv_[(size_t) l].begin() + (ptrdiff_t) (2 * pos_ * kvw));
        std::copy(v.begin(), v.end(), kv_[(size_t) l].begin() + (ptrdiff_t) (2 * pos_ * kvw + kvw));
        // the sparse indexer: one key per position, a score per position, the top `indexer_top_k` kept
        std::vector<int64_t> allowed;
        if (g.idx_q_heads > 0 && g.idx_key_dim > 0) {
            const int64_t IH = g.idx_q_heads, ID = g.idx_key_dim;
            Mat mki = layer_mat(l, "indexer.attn_k.weight", ID, N);
            std::vector<float> ik((size_t) ID), in((size_t) ID);
            gemv(mki, x.data(), ik.data(), 0, ID);
            in = ik;
            layer_norm(ik.data(), in.data(), need_vec(tn(l, "indexer.k_norm.weight"), ID),
                       need_vec(tn(l, "indexer.k_norm.bias"), ID), ID, cfg_.ln_eps);
            std::copy(ik.begin(), ik.end(), idxk_[(size_t) l].begin() + (ptrdiff_t) (pos_ * ID));
            if (pos_ + 1 <= cfg_.indexer_top_k) {
                allowed.resize((size_t) (pos_ + 1));
                for (int64_t p = 0; p <= pos_; ++p) allowed[(size_t) p] = p;
            } else {
                std::vector<float> qn((size_t) N);
                layer_norm(qn.data(), x.data(), need_vec(tn(l, "indexer.q_norm.weight"), N),
                           need_vec(tn(l, "indexer.q_norm.bias"), N), N, cfg_.ln_eps);
                Mat mqb = layer_mat(l, "indexer.attn_q_b.weight", IH * ID, N);
                Mat mp = layer_mat(l, "indexer.proj.weight", IH, N);
                std::vector<float> qb((size_t) (IH * ID)), wp((size_t) IH);
                gemv(mqb, qn.data(), qb.data(), 0, IH * ID);
                gemv(mp, x.data(), wp.data(), 0, IH);
                const float wscale = 1.0f / std::sqrt((float) (IH * ID));
                std::vector<std::pair<float, int64_t>> score((size_t) (pos_ + 1));
                for (int64_t p = 0; p <= pos_; ++p) {
                    const float* kp = idxk_[(size_t) l].data() + p * ID;
                    float s = 0.0f;
                    for (int64_t h = 0; h < IH; ++h) {
                        float dot = 0.0f;
                        for (int64_t i = 0; i < ID; ++i) dot += qb[(size_t) (h * ID + i)] * kp[i];
                        s += wp[(size_t) h] * std::max(dot, 0.0f);
                    }
                    score[(size_t) p] = {s * wscale, p};
                }
                std::stable_sort(score.begin(), score.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                const int64_t keep = std::min<int64_t>(cfg_.indexer_top_k, pos_ + 1);
                allowed.resize((size_t) keep);
                for (int64_t i = 0; i < keep; ++i) allowed[(size_t) i] = score[(size_t) i].second;
                std::sort(allowed.begin(), allowed.end());
            }
        } else {
            allowed.resize((size_t) (pos_ + 1));
            for (int64_t p = 0; p <= pos_; ++p) allowed[(size_t) p] = p;
        }
        // causal softmax attention, GQA: query head h reads KV head h / (H / KVH)
        std::vector<float> out((size_t) (H * D), 0.0f), sc(allowed.size()), prob(allowed.size());
        const float scale = 1.0f / std::sqrt((float) D);
        for (int64_t h = 0; h < H; ++h) {
            const int64_t kvh = h / (H / KVH);
            const float* qh = q.data() + h * D;
            float best = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < allowed.size(); ++i) {
                const float* kk = kv_[(size_t) l].data() + allowed[i] * 2 * kvw + kvh * D;
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qh[d] * kk[d];
                sc[i] = s * scale;
                best = std::max(best, sc[i]);
            }
            float sum = 0.0f;
            for (size_t i = 0; i < allowed.size(); ++i) {
                prob[i] = std::exp(sc[i] - best);
                sum += prob[i];
            }
            for (size_t i = 0; i < allowed.size(); ++i) {
                const float p = prob[i] / sum;
                const float* vv = kv_[(size_t) l].data() + allowed[i] * 2 * kvw + kvw + kvh * D;
                for (int64_t d = 0; d < D; ++d) out[(size_t) (h * D + d)] += p * vv[d];
            }
        }
        Mat mo = layer_mat(l, "attn_output.weight", N, H * D);
        gemv(mo, out.data(), x.data(), 0, N);
    }

    // ---- GDP (gated delta product) -----------------------------------------------------------------
    void gdp(int64_t l, std::vector<float>& x) {
        const core::ModelGeometry& g = cfg_.g;
        const int64_t N = g.n_embd, R = cfg_.householder;
        const int64_t qw = gr_ * sd_, kw = R * gr_ * sd_, vw = R * gr_ * sv_;
        std::vector<float> q((size_t) qw), k((size_t) kw), v((size_t) vw), z((size_t) (gr_ * sv_));
        {
            Mat mq = layer_mat(l, "attn_q.weight", qw, N);
            Mat mk = layer_mat(l, "attn_k.weight", kw, N);
            Mat mv = layer_mat(l, "attn_v.weight", vw, N);
            Mat mg = layer_mat(l, "attn_gate.weight", gr_ * sv_, N);
            gemv(mq, x.data(), q.data(), 0, qw);
            gemv(mk, x.data(), k.data(), 0, kw);
            gemv(mv, x.data(), v.data(), 0, vw);
            gemv(mg, x.data(), z.data(), 0, gr_ * sv_);
        }
        // the causal conv over [q | k | v], then SiLU
        std::vector<float> qkv((size_t) ch_), mixed((size_t) ch_);
        std::copy(q.begin(), q.end(), qkv.begin());
        std::copy(k.begin(), k.end(), qkv.begin() + (ptrdiff_t) qw);
        std::copy(v.begin(), v.end(), qkv.begin() + (ptrdiff_t) (qw + kw));
        {
            Mat mc = layer_mat(l, "ssm_conv1d.weight", ch_, g.ssm_d_conv);
            std::vector<float>& st = conv_[(size_t) l];
            for (int64_t c = 0; c < ch_; ++c) {
                const float* w = mc.row(c);
                float acc = 0.0f;
                for (int64_t j = 0; j < g.ssm_d_conv - 1; ++j) acc += st[(size_t) (j * ch_ + c)] * w[j];
                acc += qkv[(size_t) c] * w[g.ssm_d_conv - 1];
                mixed[(size_t) c] = silu(acc);
            }
            for (int64_t c = 0; c < ch_; ++c) {
                for (int64_t j = 0; j + 2 < g.ssm_d_conv; ++j)
                    st[(size_t) (j * ch_ + c)] = st[(size_t) ((j + 1) * ch_ + c)];
                if (g.ssm_d_conv > 1) st[(size_t) ((g.ssm_d_conv - 2) * ch_ + c)] = qkv[(size_t) c];
            }
        }
        // the per-head projections and the delta rule, one group at a time
        std::vector<float> alpha((size_t) gr_), beta((size_t) (gr_ * R));
        {
            Mat ma = layer_mat(l, "ssm_alpha.weight", gr_, N);
            Mat mb = layer_mat(l, "ssm_beta.weight", gr_ * R, N);
            gemv(ma, x.data(), alpha.data(), 0, gr_);
            gemv(mb, x.data(), beta.data(), 0, gr_ * R);
        }
        const float* A = need_vec(tn(l, "ssm_a.weight"), gr_);
        const float* dt = need_vec(tn(l, "ssm_dt.bias"), gr_);
        std::vector<float> o((size_t) (gr_ * sv_));
        std::vector<float> kb((size_t) sd_), vb((size_t) sd_);
        for (int64_t h = 0; h < gr_; ++h) {
            float gv = softplus(alpha[(size_t) h] + dt[h]) * A[h];
            if (cfg_.decay_min < 0.0f) gv = std::min(std::max(gv, cfg_.decay_min), 0.0f);
            const float decay = std::exp(gv);
            float* S = ssm_[(size_t) l].data() + h * sd_ * sd_;
            for (int64_t j = 0; j < R; ++j) {
                if (j == 0)
                    for (int64_t i = 0; i < sd_ * sd_; ++i) S[i] *= decay;
                const float* src_k = mixed.data() + qw + j * gr_ * sd_ + h * sd_;
                std::copy(src_k, src_k + sd_, kb.begin());
                l2_norm(kb.data(), sd_, 1e-6f);
                const float* src_v = mixed.data() + qw + kw + j * gr_ * sv_ + h * sv_;
                std::fill(vb.begin(), vb.end(), 0.0f);
                std::copy(src_v, src_v + sv_, vb.begin());
                const float b = sigmoid(beta[(size_t) (j * gr_ + h)]);
                for (int64_t i = 0; i < sd_; ++i) {
                    float* Si = S + i * sd_;
                    float kv = 0.0f;
                    for (int64_t c = 0; c < sd_; ++c) kv += Si[c] * kb[(size_t) c];
                    const float delta = (vb[(size_t) i] - kv) * b;
                    for (int64_t c = 0; c < sd_; ++c) Si[c] += delta * kb[(size_t) c];
                }
            }
            // read on the last step: q is l2-normalized and scaled by 1/sqrt(d)
            const float* src_q = mixed.data() + h * sd_;
            std::copy(src_q, src_q + sd_, kb.begin());
            l2_norm(kb.data(), sd_, 1e-6f);
            const float qscale = 1.0f / std::sqrt((float) sd_);
            for (int64_t i = 0; i < sv_; ++i) {
                const float* Si = S + i * sd_;
                float acc = 0.0f;
                for (int64_t c = 0; c < sd_; ++c) acc += Si[c] * kb[(size_t) c];
                o[(size_t) (h * sv_ + i)] = acc * qscale;
            }
        }
        // the Mamba-2 output gate, the per-v-head RMS norm, then the output projection
        for (int64_t i = 0; i < gr_ * sv_; ++i) o[(size_t) i] *= silu(z[(size_t) i]);
        // the norm's weight has one entry per value element (ssm.inner_size wide): head h reads its own slice
        const float* sn = need_vec(tn(l, "ssm_norm.weight"), gr_ * sv_);
        for (int64_t h = 0; h < gr_; ++h) rms_norm(o.data() + h * sv_, sn + h * sv_, sv_, cfg_.rms_eps);
        Mat mo = layer_mat(l, "attn_output.weight", N, gr_ * sv_);
        gemv(mo, o.data(), x.data(), 0, N);
    }

    // ---- feed-forwards ----------------------------------------------------------------------------
    void dense_ffn(int64_t l, const std::vector<float>& x, std::vector<float>& y) {
        const core::ModelGeometry& g = cfg_.g;
        std::vector<float> u((size_t) g.n_ff_dense);
        Mat mu = layer_mat(l, "ffn_up.weight", g.n_ff_dense, g.n_embd);
        gemv(mu, x.data(), u.data(), 0, g.n_ff_dense);
        for (float& t : u) t = act(t);
        Mat md = layer_mat(l, "ffn_down.weight", g.n_embd, g.n_ff_dense);
        y.assign((size_t) g.n_embd, 0.0f);
        gemv(md, u.data(), y.data(), 0, g.n_embd);
    }
    void moe_ffn(int64_t l, const std::vector<float>& x, const std::vector<float>& routed_in,
                 std::vector<float>& y) {
        const core::ModelGeometry& g = cfg_.g;
        const int64_t NE = g.n_expert, K = cfg_.top_k, L = g.n_ff_latent, FF = g.n_ff;
        Mat mg = layer_mat(l, "ffn_gate_inp.weight", NE, g.n_embd);
        std::vector<float> logits((size_t) NE), probs((size_t) NE);
        gemv(mg, routed_in.data(), logits.data(), 0, NE);
        const float* bias = w_.vec(tn(l, "exp_probs_b.bias"), NE);
        std::vector<std::pair<float, int64_t>> sel((size_t) NE);
        for (int64_t e = 0; e < NE; ++e) {
            const float p = sigmoid(logits[(size_t) e]);
            probs[(size_t) e] = p;
            const float s = cfg_.router_bias_on_logits ? logits[(size_t) e] : p;
            sel[(size_t) e] = {s + (bias ? bias[e] : 0.0f), e};
        }
        std::stable_sort(sel.begin(), sel.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        float wsum = 0.0f;
        for (int64_t i = 0; i < K; ++i) wsum += probs[(size_t) sel[(size_t) i].second];
        if (wsum <= 0.0f) wsum = 1.0f;
        // latent down, the routed experts, the latent norm, the latent up
        std::vector<float> z((size_t) L);
        {
            Mat md = layer_mat(l, "ffn_latent_down.weight", L, g.n_embd);
            gemv(md, routed_in.data(), z.data(), 0, L);
        }
        Mat up = layer_mat(l, "ffn_up_exps.weight", FF * NE, L);
        Mat down = layer_mat(l, "ffn_down_exps.weight", L * NE, FF);
        std::vector<float> acc((size_t) L, 0.0f), u((size_t) FF), d((size_t) L);
        for (int64_t i = 0; i < K; ++i) {
            const int64_t e = sel[(size_t) i].second;
            const float wgt = cfg_.weights_norm ? probs[(size_t) e] / wsum : probs[(size_t) e];
            const float scale = wgt * cfg_.routed_scale;
            gemv(up, z.data(), u.data(), e * FF, FF);
            for (float& t : u) t = act(t);
            gemv(down, u.data(), d.data(), e * L, L);
            for (int64_t j = 0; j < L; ++j) acc[(size_t) j] += scale * d[(size_t) j];
        }
        rms_norm(acc.data(), need_vec(tn(l, "ffn_routed_norm.weight"), L), L, cfg_.rms_eps);
        y.assign((size_t) g.n_embd, 0.0f);
        {
            Mat mu = layer_mat(l, "ffn_latent_up.weight", g.n_embd, L);
            gemv(mu, acc.data(), y.data(), 0, g.n_embd);
        }
        // the shared expert reads the FFN's own input
        {
            const int64_t FS = g.n_ff_shexp;
            std::vector<float> su((size_t) FS), sd((size_t) g.n_embd);
            Mat mu = layer_mat(l, "ffn_up_shexp.weight", FS, g.n_embd);
            gemv(mu, x.data(), su.data(), 0, FS);
            for (float& t : su) t = act(t);
            Mat md = layer_mat(l, "ffn_down_shexp.weight", g.n_embd, FS);
            gemv(md, su.data(), sd.data(), 0, g.n_embd);
            for (int64_t i = 0; i < g.n_embd; ++i) y[(size_t) i] += sd[(size_t) i];
        }
    }

    Config cfg_;
    const WeightSource& w_;
    int64_t hc_ = 0, gr_ = 0, sd_ = 0, sv_ = 0, ch_ = 0;
    int64_t pos_ = 0, cap_ = 0;
    std::vector<float> streams_;
    std::vector<std::vector<float>> kv_, idxk_, ssm_, conv_;
};

}  // namespace strata::nemochonk
