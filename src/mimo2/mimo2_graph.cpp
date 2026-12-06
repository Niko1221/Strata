// src/mimo2/mimo2_graph.cpp - the W2/W3 graph's CPU reference (see mimo2_graph.hpp).  Every formula here is the
// HF teacher's (modeling_mimo_v2.py): the rounding order, the softmax's max subtraction, the sink column, the
// router's +1e-20 denominator.  The parity gate (mimo2_graph_test) compares this against that teacher layer by
// layer; the device path (W4) is held to the same numbers.
#include "mimo2_graph.hpp"

#include "strata/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::mimo2 {

// ---------------------------------------------------------------- the bf16 chain
// The teacher's eager bf16 path (and the engine's bf16 working rows) round every intermediate to BF16; the F32
// reference skips it.  Each helper is one HF operation's rounding: a bf16 multiply/accumulate result comes back
// through one round to the storage type (torch's CPU bf16 ops compute in F32 and round once).
namespace {
inline float rn16(float v) { return bf16_to_fp32(bf16_rn(v)); }
}  // namespace

// ---------------------------------------------------------------- the config
GraphCfg GraphCfg::from(const Geometry& g, const GgufModel& model, int chunk, std::string& err) {
    const GgufFile& meta = model.meta();
    GraphCfg c;
    c.n_layer = g.n_layer;
    c.n_embd = g.n_embd;
    c.n_vocab = g.n_vocab;
    c.n_head = g.n_head;
    c.head_dim_k = g.head_dim_k;
    c.head_dim_v = g.head_dim_v;
    c.rope_dims = g.rope_dims;
    c.n_expert = g.n_expert;
    c.top_k = g.n_expert_used;
    c.n_ff_exp = g.n_ff_exp;
    c.n_ff = g.n_ff;
    c.window = (int) g.n_swa;
    c.chunk = chunk > 0 ? chunk : 128;
    c.v_scale = g.value_scale;
    c.rms_eps = g.rms_eps;
    c.freq_base = g.rope_freq_base;
    c.freq_base_swa = g.rope_freq_base_swa > 0 ? g.rope_freq_base_swa : g.rope_freq_base;
    if (const MetaValue* v = meta.get("mimo2.expert_weights_scale")) c.routed_scale = v->num();
    if (const MetaValue* v = meta.get("mimo2.expert_weights_norm")) c.norm_topk = v->u != 0;
    if (const MetaValue* v = meta.get("mimo2.expert_gating_func")) {
        // the real file's llama.cpp enum (2 = sigmoid); the converter's string form reads the same
        const bool ok = v->type == MetaType::STRING ? v->s == "sigmoid" : v->u == 2;
        if (!ok) {
            err = "mimo2.expert_gating_func: only sigmoid (noaux_tc) is implemented, got '" +
                  (v->type == MetaType::STRING ? v->s : std::to_string(v->u)) + "'";
            return c;
        }
    }
    c.layers.resize((size_t) g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        LayerCfg& lc = c.layers[(size_t) l];
        lc.kv_heads = g.kv_heads[(size_t) l];
        lc.swa = l < (int64_t) g.swa_pattern.size() ? g.swa_pattern[(size_t) l] != 0 : false;
        lc.sinks = model.find(std::string("blk.") + std::to_string(l) + ".attn_sinks.weight") != nullptr;
        lc.moe = model.find(std::string("blk.") + std::to_string(l) + ".ffn_gate_inp.weight") != nullptr;
    }
    // the geometry the attention math cannot run without
    if (c.n_head <= 0 || c.head_dim_k <= 0 || c.head_dim_v <= 0) { err = "attention geometry missing"; return c; }
    if (c.rope_dims <= 0 || c.rope_dims > c.head_dim_k || (c.rope_dims & 1)) {
        err = "rope.dimension_count " + std::to_string(c.rope_dims) + " of head_dim_k " +
              std::to_string(c.head_dim_k);
        return c;
    }
    for (int64_t l = 0; l < c.n_layer; ++l)
        if (c.n_head % c.layers[(size_t) l].kv_heads != 0) {
            err = "blk." + std::to_string(l) + ": " + std::to_string(c.n_head) + " heads over " +
                  std::to_string(c.layers[(size_t) l].kv_heads) + " kv heads";
            return c;
        }
    if (c.top_k <= 0 || c.top_k > c.n_expert) { err = "expert_used_count out of range"; return c; }
    return c;
}

// ---------------------------------------------------------------- the weights
namespace {

/// The types the CPU graph materialises (the device path owns the IQ lanes).
bool cpu_decodable(uint32_t t) { return t == 0 || t == 1 || t == 30 || t == 8 || t == 39; }

}  // namespace

const HostWeights::Entry& HostWeights::load(const std::string& name, std::string& err) {
    for (const auto& it : cache_)
        if (it.first == name) return it.second;
    cache_.emplace_back(name, Entry{});
    Entry& e = cache_.back().second;
    size_t shard = 0;
    const TensorInfo* t = model_.find(name, &shard);
    if (!t) {
        err = "missing tensor " + name;
        return e;
    }
    if (t->shape.empty() || !cpu_decodable(t->type)) {
        err = "tensor " + name + ": type " + type_name(t->type) + " has no CPU graph lane (the device path's)";
        return e;
    }
    const int64_t ne0 = (int64_t) t->shape[0];
    const int64_t rows_total = (int64_t) (t->elements() / t->shape[0]);
    const size_t row_bytes = (size_t) type_row_bytes(t->type, ne0);
    if (row_bytes == 0) {
        err = "tensor " + name + ": no row layout for type " + type_name(t->type);
        return e;
    }
    const uint8_t* base = model_.shard(shard).tensor_data(*t);
    e.d0 = ne0;
    e.d1 = t->shape.size() > 1 ? (int64_t) t->shape[1] : 0;
    e.d2 = t->shape.size() > 2 ? (int64_t) t->shape[2] : 1;
    e.data.assign((size_t) rows_total * (size_t) ne0, 0.0f);
    for (int64_t r = 0; r < rows_total; ++r) {
        const uint8_t* row = base + (size_t) r * row_bytes;
        float* out = e.data.data() + (size_t) r * (size_t) ne0;
        switch (t->type) {
            case 0:
                std::memcpy(out, row, (size_t) ne0 * 4);
                break;
            case 1:
                for (int64_t j = 0; j < ne0; ++j) out[j] = fp16_to_fp32(read_u16(row + (size_t) j * 2));
                break;
            case 30:
                for (int64_t j = 0; j < ne0; ++j) out[j] = bf16_to_fp32(read_u16(row + (size_t) j * 2));
                break;
            case 8:
                for (int64_t b = 0; b < ne0 / 32; ++b) dequantize_q8_0(row + (size_t) b * 34, out + (size_t) b * 32);
                break;
            case 39:
                for (int64_t b = 0; b < ne0 / 32; ++b) dequantize_mxfp4(row + (size_t) b * 17, out + (size_t) b * 32);
                break;
        }
    }
    return e;
}

const float* HostWeights::mat2(const std::string& name, int64_t& rows, int64_t& cols, std::string& err) {
    const Entry& e = load(name, err);
    if (!err.empty()) return nullptr;
    if (e.d2 != 1 || e.d1 == 0) {
        err = "tensor " + name + " is not 2D";
        return nullptr;
    }
    rows = e.d1;
    cols = e.d0;
    return e.data.data();
}

const float* HostWeights::slab3(const std::string& name, int64_t x, int64_t& rows, int64_t& cols, std::string& err) {
    const Entry& e = load(name, err);
    if (!err.empty()) return nullptr;
    if (e.d2 == 1 || e.d1 == 0) {
        err = "tensor " + name + " is not a 3D expert block";
        return nullptr;
    }
    if (x < 0 || x >= e.d2) {
        err = "tensor " + name + ": expert " + std::to_string(x) + " of " + std::to_string(e.d2);
        return nullptr;
    }
    rows = e.d1;
    cols = e.d0;
    return e.data.data() + (size_t) x * (size_t) e.d0 * (size_t) e.d1;
}

const float* HostWeights::vec(const std::string& name, int64_t& n, std::string& err) {
    const Entry& e = load(name, err);
    if (!err.empty()) return nullptr;
    if (e.d1 != 0) {
        err = "tensor " + name + " is not 1D";
        return nullptr;
    }
    n = e.d0;
    return e.data.data();
}

void HostWeights::clear() { cache_.clear(); }

// ---------------------------------------------------------------- the state
void GraphState::init(const GraphCfg& cfg) {
    n_pos_ = 0;
    layers.assign((size_t) cfg.n_layer, Layer{});
    for (int64_t l = 0; l < cfg.n_layer; ++l) {
        Layer& ly = layers[(size_t) l];
        const int64_t kw = cfg.k_size(l), vw = cfg.v_size(l);
        if (cfg.layers[(size_t) l].swa && cfg.window > 0) {
            ly.k.assign((size_t) cfg.window * (size_t) kw, 0.0f);
            ly.v.assign((size_t) cfg.window * (size_t) vw, 0.0f);
            ly.slot.assign((size_t) cfg.window, -1);
        }
    }
}

// ---------------------------------------------------------------- the graph
Graph::Graph(const GgufModel& model, const Geometry& g, const GraphCfg& cfg, std::string& err)
    : model_(model), g_(g), cfg_(cfg), w_(model, g) {
    if (cfg_.layers.size() != (size_t) cfg_.n_layer) {
        err = "graph cfg does not match the geometry";
        return;
    }
    st_.init(cfg_);
    // the rope tables: half-pairs (i, i + rope_dims/2) of the rope section (HF's rotate_half on rope_dim dims),
    // one table per attention kind (the source: 1e7 full, 1e4 SWA)
    const int half = (int) (cfg_.rope_dims / 2);
    inv_freq_.resize((size_t) half);
    inv_freq_swa_.resize((size_t) half);
    for (int i = 0; i < half; ++i) {
        const double ex = 2.0 * i / (double) cfg_.rope_dims;
        inv_freq_[(size_t) i] = (float) (1.0 / std::pow(cfg_.freq_base, ex));
        inv_freq_swa_[(size_t) i] = (float) (1.0 / std::pow(cfg_.freq_base_swa, ex));
    }
}

void Graph::rms_norm(const float* x, const float* w, std::vector<float>& out) const {
    const int64_t D = cfg_.n_embd;
    double ss = 0.0;
    for (int64_t c = 0; c < D; ++c) ss += (double) x[c] * x[c];
    const float scale = (float) (1.0 / std::sqrt(ss / (double) D + cfg_.rms_eps));
    for (int64_t c = 0; c < D; ++c) {
        const float v = x[c] * scale;   // (HF: fp32 normalized, .to(bf16), then the bf16 weight multiply)
        out[(size_t) c] = cfg_.bf16_chain ? rn16(w[c] * rn16(v)) : v * w[c];
    }
}

/// Partial RoPE in place on one row's q and k sections: the first rope_dims dims of every head rotate in
/// half-pairs (i, i + rope_dims/2), the rest pass through (HF's split([rope_dim, head_dim - rope_dim])).  With
/// the chain, the cos/sin come back through their own BF16 round (the teacher's cos.to(dtype)) and every
/// product/add rounds (its bf16 elementwise ops).
static void rope_row(float* row, int64_t width, int64_t hd, int64_t rope_dims, const float* inv_freq,
                     int64_t pos, bool chain) {
    const int half = (int) (rope_dims / 2);
    for (int64_t off = 0; off < width; off += hd) {
        float* h = row + off;
        for (int i = 0; i < half; ++i) {
            const float ang = (float) pos * inv_freq[(size_t) i];
            float cs = std::cos(ang), sn = std::sin(ang);
            if (chain) {
                cs = rn16(cs);
                sn = rn16(sn);
            }
            const float a = h[i], b = h[i + half];
            if (chain) {
                h[i] = rn16(rn16(a * cs) + rn16(-b * sn));
                h[i + half] = rn16(rn16(a * sn) + rn16(b * cs));
            } else {
                h[i] = a * cs - b * sn;
                h[i + half] = a * sn + b * cs;
            }
        }
    }
}

void Graph::layer_attention(int64_t l, const float* x, int64_t t0, int64_t t, std::vector<float>& out,
                            std::string& err) {
    const LayerCfg& lc = cfg_.layers[(size_t) l];
    const int64_t D = cfg_.n_embd;
    const int64_t qs = cfg_.q_size(), ks = cfg_.k_size(l), vs = cfg_.v_size(l);
    const int64_t width = cfg_.qkv_width(l);
    const std::string p = "blk." + std::to_string(l) + ".";
    int64_t rows = 0, cols = 0;

    // the chunk's fused rows (W2's split happens as index math over these: q head h at h*dk, k head m at
    // qs + m*dk, v head m at qs + ks + m*dv - the conversion's row order, W1's qkv_width contract)
    const float* wqkv = w_.mat2(p + "attn_qkv.weight", rows, cols, err);
    if (!err.empty()) return;
    if (rows != width || cols != D) {
        err = p + "attn_qkv.weight: [" + std::to_string(cols) + ", " + std::to_string(rows) + "], the graph wants [" +
              std::to_string(D) + ", " + std::to_string(width) + "]";
        return;
    }
    std::vector<float> qkv((size_t) t * (size_t) width);
    for (int64_t i = 0; i < t; ++i) {
        const float* xr = x + (size_t) i * (size_t) D;
        for (int64_t r = 0; r < width; ++r) {
            const float* wr = wqkv + (size_t) r * (size_t) D;
            double acc = 0.0;
            for (int64_t c = 0; c < D; ++c) acc += (double) xr[c] * wr[c];
            qkv[(size_t) i * (size_t) width + (size_t) r] =
                cfg_.bf16_chain ? rn16((float) acc) : (float) acc;   // the bf16 GEMM's one round at the end
        }
    }
    // rope on the q and k sections, v scaled - in place, per row (HF scales V before the cache)
    const float* inv = lc.swa ? inv_freq_swa_.data() : inv_freq_.data();
    for (int64_t i = 0; i < t; ++i) {
        float* row = qkv.data() + (size_t) i * (size_t) width;
        const int64_t pos = t0 + i;
        rope_row(row, qs, cfg_.head_dim_k, cfg_.rope_dims, inv, pos, cfg_.bf16_chain);
        rope_row(row + qs, ks, cfg_.head_dim_k, cfg_.rope_dims, inv, pos, cfg_.bf16_chain);
        float* v = row + qs + ks;
        for (int64_t j = 0; j < vs; ++j) v[j] = cfg_.bf16_chain ? rn16(v[j] * (float) cfg_.v_scale) : v[j] * (float) cfg_.v_scale;
    }

    // the KV rows into the state (write-then-attend: a SWA ring slot holds exactly [pos-window+1, pos])
    GraphState::Layer& ly = st_.layers[(size_t) l];
    if (!lc.swa || cfg_.window <= 0) {
        if (ly.k.empty()) {
            ly.k.assign((size_t) t * (size_t) ks, 0.0f);
            ly.v.assign((size_t) t * (size_t) vs, 0.0f);
        } else {
            ly.k.resize(ly.k.size() + (size_t) t * (size_t) ks, 0.0f);
            ly.v.resize(ly.v.size() + (size_t) t * (size_t) vs, 0.0f);
        }
    }
    const float* sinks = nullptr;
    if (lc.sinks) {
        int64_t n = 0;
        sinks = w_.vec(p + "attn_sinks.weight", n, err);
        if (!err.empty()) return;
        if (n != cfg_.n_head) {
            err = p + "attn_sinks.weight: " + std::to_string(n) + " of " + std::to_string(cfg_.n_head);
            return;
        }
    }

    const int64_t hd_k = cfg_.head_dim_k, hd_v = cfg_.head_dim_v;
    const int64_t groups = cfg_.n_head / lc.kv_heads;
    const float scale = (float) (1.0 / std::sqrt((double) hd_k));
    const int64_t win = cfg_.window;
    const bool ring = lc.swa && win > 0;
    // a query's visible span: at most the ring's window, or everything before it (the full layers' bank) - plus
    // the sink column
    const int64_t max_cols = (ring ? std::min<int64_t>(win, t0 + t) : t0 + t) + 1;
    std::vector<float> sc((size_t) max_cols);
    std::vector<float> pr((size_t) max_cols);
    out.assign((size_t) t * (size_t) cfg_.o_rows(), 0.0f);

    for (int64_t i = 0; i < t; ++i) {
        const int64_t pos = t0 + i;
        const float* row = qkv.data() + (size_t) i * (size_t) width;
        float* krow;
        float* vrow;
        if (ring) {
            const size_t slot = (size_t) (pos % win);
            ly.slot[slot] = pos;
            krow = ly.k.data() + slot * (size_t) ks;
            vrow = ly.v.data() + slot * (size_t) vs;
        } else {
            krow = ly.k.data() + (size_t) pos * (size_t) ks;
            vrow = ly.v.data() + (size_t) pos * (size_t) vs;
        }
        std::memcpy(krow, row + qs, (size_t) ks * 4);
        std::memcpy(vrow, row + qs + ks, (size_t) vs * 4);

        const int64_t lo = ring ? std::max<int64_t>(0, pos - win + 1) : 0;
        const int64_t n_vis = pos - lo + 1;
        const float* q = row;

        for (int64_t h = 0; h < cfg_.n_head; ++h) {
            const int64_t kvh = h / groups;   // GQA: the query heads of a group share one kv head
            const float* qh = q + (size_t) h * (size_t) hd_k;
            const int64_t n_col = n_vis + (sinks ? 1 : 0);
            float mx = -INFINITY;
            for (int64_t j = 0; j < n_vis; ++j) {
                const int64_t src = ring ? lo + j : lo + j;
                const float* kh = ly.k.data() + (size_t) (ring ? (size_t)(src % win) : (size_t) src) * (size_t) ks +
                                  (size_t) kvh * (size_t) hd_k;
                double acc = 0.0;
                for (int64_t d = 0; d < hd_k; ++d) acc += (double) qh[d] * kh[d];
                // the chain: the bf16 score GEMM's round, then the scale's (the teacher multiplies after)
                sc[(size_t) j] = cfg_.bf16_chain ? rn16(rn16((float) acc) * scale) : (float) acc * scale;
                mx = std::max(mx, sc[(size_t) j]);
            }
            if (sinks) {
                sc[(size_t) n_vis] = sinks[h];   // the sink joins the max and the softmax (gpt-oss's rule)
                mx = std::max(mx, sinks[h]);
            }
            double z = 0.0;
            for (int64_t j = 0; j < n_col; ++j) {
                pr[(size_t) j] = std::exp(sc[(size_t) j] - mx);   // the softmax itself is F32 (the teacher's)
                z += (double) pr[(size_t) j];
            }
            const float inv_z = (float) (1.0 / z);
            float* oh = out.data() + (size_t) i * (size_t) cfg_.o_rows() + (size_t) h * (size_t) hd_v;
            for (int64_t d = 0; d < hd_v; ++d) oh[d] = 0.0f;
            for (int64_t j = 0; j < n_vis; ++j) {
                const int64_t src = ring ? lo + j : lo + j;
                const float* vh = ly.v.data() + (size_t) (ring ? (size_t)(src % win) : (size_t) src) * (size_t) vs +
                                  (size_t) kvh * (size_t) hd_v;
                // the chain: the probabilities round to bf16 after the softmax (the teacher's .to(query.dtype))
                const float w = cfg_.bf16_chain ? rn16(pr[(size_t) j] * inv_z) : pr[(size_t) j] * inv_z;
                for (int64_t d = 0; d < hd_v; ++d) oh[d] += w * vh[d];
            }
            if (cfg_.bf16_chain)
                for (int64_t d = 0; d < hd_v; ++d) oh[d] = rn16(oh[d]);   // the bf16 probs@V GEMM's round
            // the sink's probability is dropped: it only renormalised the window's mass
        }
    }

    // o_proj: the GGUF's {heads * d_v, D} - D rows of the heads' v width - back to [t][D] for the residual
    const float* wo = w_.mat2(p + "attn_output.weight", rows, cols, err);
    if (!err.empty()) return;
    if (rows != D || cols != cfg_.o_rows()) { err = p + "attn_output.weight shape"; return; }
    std::vector<float> proj((size_t) t * (size_t) D);
    for (int64_t i = 0; i < t; ++i) {
        const float* xr = out.data() + (size_t) i * (size_t) cfg_.o_rows();
        for (int64_t r = 0; r < D; ++r) {
            const float* wr = wo + (size_t) r * (size_t) cols;
            double acc = 0.0;
            for (int64_t c = 0; c < cfg_.o_rows(); ++c) acc += (double) xr[c] * wr[c];
            proj[(size_t) i * (size_t) D + (size_t) r] = cfg_.bf16_chain ? rn16((float) acc) : (float) acc;
        }
    }
    out.swap(proj);
}

void Graph::layer_ffn(int64_t l, const float* x, int64_t t, std::vector<float>& out, std::string& err) {
    const LayerCfg& lc = cfg_.layers[(size_t) l];
    const int64_t D = cfg_.n_embd;
    const std::string p = "blk." + std::to_string(l) + ".";
    out.assign((size_t) t * (size_t) D, 0.0f);
    int64_t rows = 0, cols = 0;

    if (!lc.moe) {
        // the dense MLP (blk.0 and the MTP blocks)
        const float* wg = w_.mat2(p + "ffn_gate.weight", rows, cols, err);
        if (!err.empty()) return;
        const int64_t ff = rows;
        const float* wu = w_.mat2(p + "ffn_up.weight", rows, cols, err);
        if (!err.empty()) return;
        const float* wd = w_.mat2(p + "ffn_down.weight", rows, cols, err);
        if (!err.empty()) return;
        if (rows != D || cols != ff) { err = p + "ffn_down.weight shape"; return; }
        std::vector<float> gu((size_t) ff);
        for (int64_t i = 0; i < t; ++i) {
            const float* xr = x + (size_t) i * (size_t) D;
            for (int64_t r = 0; r < ff; ++r) {
                const float* gr = wg + (size_t) r * (size_t) D;
                const float* ur = wu + (size_t) r * (size_t) D;
                double ag = 0.0, au = 0.0;
                for (int64_t c = 0; c < D; ++c) {
                    ag += (double) xr[c] * gr[c];
                    au += (double) xr[c] * ur[c];
                }
                float g = cfg_.bf16_chain ? rn16((float) ag) : (float) ag;
                float u = cfg_.bf16_chain ? rn16((float) au) : (float) au;
                const float sil = g / (1.0f + std::exp(-g));   // silu: one F32 evaluate, the chain rounds once
                gu[(size_t) r] = cfg_.bf16_chain ? rn16(rn16(sil) * u) : sil * u;   // silu(gate) * up
            }
            float* yr = out.data() + (size_t) i * (size_t) D;
            for (int64_t r = 0; r < D; ++r) {
                const float* dr = wd + (size_t) r * (size_t) ff;
                double acc = 0.0;
                for (int64_t c = 0; c < ff; ++c) acc += (double) gu[(size_t) c] * dr[c];
                yr[r] = cfg_.bf16_chain ? rn16((float) acc) : (float) acc;
            }
        }
        return;
    }

    // ---- the MoE path (W3): sigmoid scores, noaux_tc selection (n_group 1), norm_topk_prob weights
    const float* router = w_.mat2(p + "ffn_gate_inp.weight", rows, cols, err);
    if (!err.empty()) return;
    if (rows != cfg_.n_expert || cols != D) { err = p + "ffn_gate_inp.weight shape"; return; }
    int64_t nb = 0;
    const float* bias = nullptr;
    if (model_.find(p + "exp_probs_b.bias")) {
        bias = w_.vec(p + "exp_probs_b.bias", nb, err);
        if (!err.empty()) return;
        if (nb != cfg_.n_expert) { err = p + "exp_probs_b.bias width"; return; }
    }
    const int64_t E = cfg_.n_expert, K = cfg_.top_k;
    std::vector<float> s((size_t) E);
    std::vector<int64_t> sel((size_t) K);
    std::vector<float> wts((size_t) K);
    std::vector<float> h((size_t) cfg_.n_ff_exp);
    for (int64_t i = 0; i < t; ++i) {
        const float* xr = x + (size_t) i * (size_t) D;
        for (int64_t e = 0; e < E; ++e) {
            const float* rr = router + (size_t) e * (size_t) D;
            double acc = 0.0;
            for (int64_t c = 0; c < D; ++c) acc += (double) xr[c] * rr[c];
            s[(size_t) e] = 1.0f / (1.0f + std::exp(-(float) acc));   // sigmoid
        }
        // the selection: top-k of (score + bias); the weights: the bare scores (HF's noaux_tc)
        for (int64_t m = 0; m < K; ++m) {
            int64_t best = -1;
            float best_v = -INFINITY;
            for (int64_t e = 0; e < E; ++e) {
                bool taken = false;
                for (int64_t u = 0; u < m; ++u) taken = taken || sel[(size_t) u] == e;
                if (taken) continue;
                const float v = s[(size_t) e] + (bias ? bias[e] : 0.0f);
                if (v > best_v) {
                    best_v = v;
                    best = e;
                }
            }
            sel[(size_t) m] = best;
            wts[(size_t) m] = s[(size_t) best];
        }
        if (cfg_.norm_topk) {
            double sum = 1e-20;
            for (int64_t m = 0; m < K; ++m) sum += (double) wts[(size_t) m];
            for (int64_t m = 0; m < K; ++m) wts[(size_t) m] = (float) ((double) wts[(size_t) m] / sum);
        }
        for (int64_t m = 0; m < K; ++m) wts[(size_t) m] *= (float) cfg_.routed_scale;

        float* yr = out.data() + (size_t) i * (size_t) D;
        for (int64_t m = 0; m < K; ++m) {
            const int64_t e = sel[(size_t) m];
            int64_t er = 0, ec = 0;
            const float* wg = w_.slab3(p + "ffn_gate_exps.weight", e, er, ec, err);
            if (!err.empty()) return;
            const int64_t ff = er;
            const float* wu = w_.slab3(p + "ffn_up_exps.weight", e, er, ec, err);
            if (!err.empty()) return;
            const float* wd = w_.slab3(p + "ffn_down_exps.weight", e, er, ec, err);
            if (!err.empty()) return;
            if (er != D || ec != ff) { err = p + "ffn_down_exps.weight shape"; return; }
            for (int64_t r = 0; r < ff; ++r) {
                const float* gr = wg + (size_t) r * (size_t) D;
                const float* ur = wu + (size_t) r * (size_t) D;
                double ag = 0.0, au = 0.0;
                for (int64_t c = 0; c < D; ++c) {
                    ag += (double) xr[c] * gr[c];
                    au += (double) xr[c] * ur[c];
                }
                float g = cfg_.bf16_chain ? rn16((float) ag) : (float) ag;
                float u = cfg_.bf16_chain ? rn16((float) au) : (float) au;
                const float sil = g / (1.0f + std::exp(-g));
                h[(size_t) r] = cfg_.bf16_chain ? rn16(rn16(sil) * u) : sil * u;
            }
            const float w = wts[(size_t) m];
            for (int64_t r = 0; r < D; ++r) {
                const float* dr = wd + (size_t) r * (size_t) ff;
                double acc = 0.0;
                for (int64_t c = 0; c < ff; ++c) acc += (double) h[(size_t) c] * dr[c];
                // the chain: the expert's output is bf16; the weighted sum accumulates in F32 (the teacher's
                // index_add_ into the fp32 final), the layer's sum rounds at the end
                yr[r] += cfg_.bf16_chain ? (double) w * (double) rn16((float) acc) : (double) w * acc;
            }
        }
        if (cfg_.bf16_chain)
            for (int64_t r = 0; r < D; ++r) yr[r] = rn16(yr[r]);   // .type(hidden_states.dtype)
    }
}

bool Graph::head(const float* x, int64_t t, float* logits, std::string& err) {
    int64_t rows = 0, cols = 0;
    const float* wo = w_.mat2("output.weight", rows, cols, err);
    if (!err.empty()) return false;
    if (rows != cfg_.n_vocab || cols != cfg_.n_embd) { err = "output.weight shape"; return false; }
    for (int64_t i = 0; i < t; ++i) {
        const float* xr = x + (size_t) i * (size_t) cfg_.n_embd;
        float* lr = logits + (size_t) i * (size_t) cfg_.n_vocab;
        for (int64_t v = 0; v < cfg_.n_vocab; ++v) {
            const float* wr = wo + (size_t) v * (size_t) cfg_.n_embd;
            double acc = 0.0;
            for (int64_t c = 0; c < cfg_.n_embd; ++c) acc += (double) xr[c] * wr[c];
            lr[v] = cfg_.bf16_chain ? rn16((float) acc) : (float) acc;
        }
    }
    return true;
}

bool Graph::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                    ForwardTrace* trace) {
    const int64_t T = (int64_t) tokens.size();
    logits.clear();
    if (T == 0) return true;
    const int64_t t0 = st_.n_pos();
    const int64_t D = cfg_.n_embd;

    // the embeddings
    std::vector<float> h((size_t) T * (size_t) D, 0.0f);
    {
        int64_t rows = 0, cols = 0;
        const float* te = w_.mat2("token_embd.weight", rows, cols, err);
        if (!err.empty()) return false;
        if (rows != cfg_.n_vocab || cols != D) { err = "token_embd.weight shape"; return false; }
        for (int64_t i = 0; i < T; ++i) {
            const int32_t id = tokens[(size_t) i];
            if (id < 0 || id >= cfg_.n_vocab) {
                err = "token " + std::to_string(id) + " out of the vocab";
                return false;
            }
            std::memcpy(h.data() + (size_t) i * (size_t) D, te + (size_t) id * (size_t) D, (size_t) D * 4);
        }
    }
    if (trace) trace->layer_hidden.assign((size_t) cfg_.n_layer * (size_t) T * (size_t) D, 0.0f);

    // the trunk in chunks (the chunk's GEMMs batch; the attention walks the positions)
    std::vector<float> nrm((size_t) D), nrm2((size_t) D);
    std::vector<float> attn((size_t) cfg_.chunk * (size_t) D);
    std::vector<float> ffn((size_t) D);
    for (int64_t c0 = 0; c0 < T; c0 += cfg_.chunk) {
        const int64_t t = std::min<int64_t>(cfg_.chunk, T - c0);
        for (int64_t l = 0; l < cfg_.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            int64_t n = 0;
            const float* w_attn_norm = w_.vec(p + "attn_norm.weight", n, err);
            if (!err.empty()) return false;
            if (n != D) { err = p + "attn_norm.weight width"; return false; }
            // the chunk's norm rows
            std::vector<float> nchunk((size_t) t * (size_t) D);
            for (int64_t i = 0; i < t; ++i) {
                rms_norm(h.data() + (size_t) (c0 + i) * (size_t) D, w_attn_norm, nrm);
                std::memcpy(nchunk.data() + (size_t) i * (size_t) D, nrm.data(), (size_t) D * 4);
            }
            std::vector<float> aside((size_t) t * (size_t) D);
            layer_attention(l, nchunk.data(), t0 + c0, t, aside, err);
            if (!err.empty()) return false;
            for (int64_t i = 0; i < t; ++i) {
                float* hr = h.data() + (size_t) (c0 + i) * (size_t) D;
                const float* ar = aside.data() + (size_t) i * (size_t) D;
                for (int64_t c = 0; c < D; ++c) hr[c] = cfg_.bf16_chain ? rn16(hr[c] + ar[c]) : hr[c] + ar[c];
            }
            const float* w_ffn_norm = w_.vec(p + "ffn_norm.weight", n, err);
            if (!err.empty()) return false;
            if (n != D) { err = p + "ffn_norm.weight width"; return false; }
            for (int64_t i = 0; i < t; ++i) {
                rms_norm(h.data() + (size_t) (c0 + i) * (size_t) D, w_ffn_norm, nrm2);
                layer_ffn(l, nrm2.data(), 1, ffn, err);
                if (!err.empty()) return false;
                float* hr = h.data() + (size_t) (c0 + i) * (size_t) D;
                for (int64_t c = 0; c < D; ++c) hr[c] = cfg_.bf16_chain ? rn16(hr[c] + ffn[(size_t) c]) : hr[c] + ffn[(size_t) c];
            }
            if (trace)
                for (int64_t i = 0; i < t; ++i)
                    std::memcpy(trace->layer_hidden.data() +
                                    ((size_t) l * (size_t) T + (size_t) (c0 + i)) * (size_t) D,
                                h.data() + (size_t) (c0 + i) * (size_t) D, (size_t) D * 4);
        }
    }

    // the head: norm then the vocab GEMM
    int64_t n = 0;
    const float* w_out_norm = w_.vec("output_norm.weight", n, err);
    if (!err.empty()) return false;
    if (n != D) { err = "output_norm.weight width"; return false; }
    std::vector<float> hn((size_t) T * (size_t) D);
    for (int64_t i = 0; i < T; ++i) {
        rms_norm(h.data() + (size_t) i * (size_t) D, w_out_norm, nrm);
        std::memcpy(hn.data() + (size_t) i * (size_t) D, nrm.data(), (size_t) D * 4);
    }
    std::vector<float> full((size_t) T * (size_t) cfg_.n_vocab);
    if (!head(hn.data(), T, full.data(), err)) return false;
    if (trace) trace->logits = full;
    logits.resize((size_t) cfg_.n_vocab);
    std::memcpy(logits.data(), full.data() + (size_t) (T - 1) * (size_t) cfg_.n_vocab,
                (size_t) cfg_.n_vocab * 4);
    st_.n_pos_ = t0 + T;
    return true;
}

}  // namespace strata::mimo2
