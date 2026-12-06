// src/mimo2/mimo2_graph.hpp - the MiMo-V2.6-Forward graph of W2 (attention) and W3 (experts), MIMO-PORT-PLAN.md.
// This file is the graph's SEMANTICS layer: what one forward computes, in the order and the precision the HF
// remote-code model (modeling_mimo_v2.py, the parity teacher) defines it.  The CPU reference implementation lives
// in mimo2_graph.cpp - it is the parity gate's engine side (mimo2_graph_test) and the seed of the CPU lane's
// expert execution; the device path (W4) reimplements the same semantics on the cards behind these contracts.
//
// The graph, one trunk layer l (the MTP blocks blk.N>=n_layer are loaded and skipped, glm_mtp's treatment):
//   h = rms_norm(x, attn_norm)                      (F32 math, HF's MiMoV2RMSNorm)
//   qkv = h @ W_qkv^T                               (the fused row: q 64*192 | k kv*192 | v kv*128, W1's qkv_width)
//   v *= value_scale (0.707)                        (HF scales V before the cache; o_proj-linear, llama.cpp
//                                                    scales after - the same map, ours matches the teacher)
//   q,k: partial RoPE - the first rope_dims (64 of 192) rotate in half-pairs (i, i+rope_dims/2), neox-style
//        within the rope section; dims >= rope_dims pass through.  Base: the full layers' mimo2.rope.freq_base
//        (1e7 on the source), the SWA layers' mimo2.rope.freq_base_swa (1e4) - two caches on the device path.
//   scores = q.k^T / sqrt(head_dim_k), causal; SWA layers see only the last n_swa positions (sliding_window)
//   SWA layers (and only those - the source's full ones carry no tensor): a sink logit per head joins the
//        softmax (attn_sinks.weight), its probability is dropped after it renormalises the window's mass
//   out = probs @ V, heads concatenated, @ W_out^T  (o_proj), residual add
//   ffn: the MoE layers (blk.1-47) route: logits = x @ router^T (F32), scores = sigmoid, selection = top-k of
//        (score + exp_probs_b.bias) (noaux_tc, n_group 1), weights = score[selected] / (sum + 1e-20) * scale;
//        each expert silu(gate.x) * (up.x) @ down^T, the top-k's weighted sum.  The dense layers (blk.0, MTP)
//        run the plain MLP.
// The head: rms_norm(output_norm) then @ output^T over the vocab.
//
// The forward runs the prompt in chunks (the engine's attention_chunk_size, 128 on the source; a launch
// parameter, not GGUF metadata) and the decode steps one token at a time; both drive the SAME KV state, whose
// SWA layers are a ring of the last n_swa rows and whose full layers keep every row (W2's window/ring pair).
#pragma once

#include "mimo2_gguf.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace strata::mimo2 {

// ---------------------------------------------------------------- the graph's configuration
struct LayerCfg {
    bool swa = false;      // the sliding-window attention (pattern 1)
    int kv_heads = 0;      // this layer's GQA width (the source: 4 full, 8 SWA)
    bool sinks = false;    // a sink logit per head joins the softmax (the attn_sinks tensor's presence)
    bool moe = false;      // the routed experts (the ffn_gate_inp tensor's presence)
};

struct GraphCfg {
    int64_t n_layer = 0;        // the trunk (48); blocks n_layer.. are MTP and skipped
    int64_t n_embd = 0, n_vocab = 0;
    int64_t n_head = 0, head_dim_k = 0, head_dim_v = 0, rope_dims = 0;
    int64_t n_expert = 0, top_k = 0, n_ff_exp = 0, n_ff = 0;
    int window = 0;             // n_swa (128)
    int chunk = 128;            // the prompt's attention chunk (attention_chunk_size; not GGUF metadata)
    double v_scale = 1.0, rms_eps = 1e-6;
    double freq_base = 1e4, freq_base_swa = 1e4;
    double routed_scale = 1.0;  // routed_scaling_factor (1.0: the source leaves it unset)
    bool norm_topk = true;
    /// The bf16 rounding chain: every intermediate rounds to BF16 as the teacher's eager bf16 path (and the
    /// engine's bf16 working rows) does - the norm products, the GEMM outputs, the rope terms, the softmax's
    /// probabilities.  Off: the whole forward stays F32 (the pure-math reference; the F32 parity gate).
    bool bf16_chain = false;
    std::vector<LayerCfg> layers;

    int64_t q_size() const { return n_head * head_dim_k; }
    int64_t k_size(int64_t l) const { return layers[(size_t) l].kv_heads * head_dim_k; }
    int64_t v_size(int64_t l) const { return layers[(size_t) l].kv_heads * head_dim_v; }
    int64_t qkv_width(int64_t l) const { return q_size() + k_size(l) + v_size(l); }
    int64_t o_rows() const { return n_head * head_dim_v; }   // the o_proj input's width
    /// The RoPE base of layer l (the SWA layers' own base when one was given).
    double base_of(int64_t l) const {
        return layers[(size_t) l].swa && freq_base_swa > 0 ? freq_base_swa : freq_base;
    }

    /// From the W1 geometry and the model (the metadata shard's keys: the rope bases, the gating func, the
    /// routing groups; the per-layer tensor presence decides the sinks and the MoE branches); the chunk is the
    /// caller's.  A non-empty error names the first problem.
    static GraphCfg from(const Geometry& g, const GgufModel& model, int chunk, std::string& err);
};

// ---------------------------------------------------------------- the host weights
/// The tensors the graph consumes, as F32 rows.  A 2D weight of the GGUF's {in, out} shape materialises as
/// `out` rows of `in` (row r = the r-th output feature); the 3D expert blocks as `n_expert` slabs of the same.
/// Every type the W1 lanes classify is taken: F32 / BF16 / F16 as they are, Q8_0 and MXFP4 through the scalar
/// decoders, the IQ lanes left to the device path (the CPU graph names them and refuses).
class HostWeights {
public:
    HostWeights(const GgufModel& model, const Geometry& g) : model_(model), g_(g) {}
    ~HostWeights() { clear(); }
    HostWeights(const HostWeights&) = delete;
    HostWeights& operator=(const HostWeights&) = delete;

    /// Rows of a 2D weight ([rows][cols] F32, rows = out).  The cache keeps one materialised copy per tensor.
    const float* mat2(const std::string& name, int64_t& rows, int64_t& cols, std::string& err);
    /// One expert's slab of a 3D block ([rows][cols] F32); materialises the whole block once.
    const float* slab3(const std::string& name, int64_t e, int64_t& rows, int64_t& cols, std::string& err);
    /// A vector (the norms, the sinks, the router's bias...).
    const float* vec(const std::string& name, int64_t& n, std::string& err);
    void clear();

private:
    struct Entry {
        std::vector<float> data;
        int64_t d0 = 0, d1 = 0, d2 = 1;   // the GGUF's ne[0..2] (in, out, experts)
    };
    const Entry& load(const std::string& name, std::string& err);
    const GgufModel& model_;
    const Geometry& g_;
    // a deque: the returned rows point into an Entry, and later loads must not move it
    std::deque<std::pair<std::string, Entry>> cache_;
};

// ---------------------------------------------------------------- the KV state
/// The trunk's attention state: full layers keep every row, the SWA layers a ring of the last `window`.
/// Rows are the layer's GQA width: k [pos][kv * head_dim_k], v [pos][kv * head_dim_v] (v already scaled).
class GraphState {
public:
    struct Layer {
        std::vector<float> k, v;      // full: [n_pos][width]; ring: [window][width]
        std::vector<int64_t> slot;    // ring only: slot -> the position it holds (-1: empty)
        int64_t n_pos = 0;            // full: rows; ring: positions ever written
    };
    void init(const GraphCfg& cfg);
    int64_t n_pos() const { return n_pos_; }

private:
    friend class Graph;
    int64_t n_pos_ = 0;
    std::vector<Layer> layers;
};

// ---------------------------------------------------------------- the forward
/// What one forward may hand back (the parity harness reads it; the engine ignores it).
struct ForwardTrace {
    std::vector<float> layer_hidden;   // [n_layer][T][n_embd]: each layer's output (post-residual)
    std::vector<float> logits;         // [T][n_vocab]: every position's head output
};

class Graph {
public:
    Graph(const GgufModel& model, const Geometry& g, const GraphCfg& cfg, std::string& err);
    /// The tokens from position state.n_pos() on (prefill chunks and decode steps share the call; the chunking
    /// is internal).  logits row -1 is the last token's; the trace (when given) takes every layer and position.
    /// The state advances by tokens.size(); reset() rewinds it.
    bool forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                 ForwardTrace* trace = nullptr);
    void reset() { st_ = GraphState(); st_.init(cfg_); }

private:
    void layer_attention(int64_t l, const float* x, int64_t t0, int64_t t, std::vector<float>& out, std::string& err);
    void layer_ffn(int64_t l, const float* x, int64_t t, std::vector<float>& out, std::string& err);
    void rms_norm(const float* x, const float* w, std::vector<float>& out) const;
    bool head(const float* x, int64_t t, float* logits, std::string& err);

    const GgufModel& model_;
    Geometry g_;
    GraphCfg cfg_;
    GraphState st_;
    HostWeights w_;
    std::vector<float> inv_freq_;          // [rope_dims / 2], the full layers'
    std::vector<float> inv_freq_swa_;      // the SWA layers'
};

}  // namespace strata::mimo2
