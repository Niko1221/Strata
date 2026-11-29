// metal/src/gemma4/gemma4_metal.cpp - Gemma 4 26B-A4B-IT forward engine (resident GGUF & SSD ExpertStream).
//
// The arithmetic follows engine/third_party/strata-llama/src/models/gemma4.cpp
// (read as the spec, never linked): sqrt(hidden) embedding scale, FP32 RMSNorm
// with eps 1e-6 and the GGUF weight as-is, 16 Q heads with learned Q/K norms,
// sliding layers with a separate V projection (attn_v.weight) and full layers
// reusing the raw K projection as V, both with an unweighted V norm,
// scale-1.0 causal GQA, NEOX half-split RoPE by absolute position (sliding
// layers base 10000, full layers base 1000000 with the rope_freqs proportional
// factors), F16 KV caches (sliding layers a 1024-row ring, full layers ctx rows),
// shared + routed (top-8 of 128, renormalized softmax) GELU-tanh FFNs with
// per-expert down scales, and 30*tanh(logit/30) on the tied head.
//
// Compute runs on the CPU in FP32 over the same read-only mapping the GPU
// residency uses (resident: the whole GGUF wrapped no-copy; stream: dense
// weights in the dense buffer, experts paged through the arena with at_layer).
// Row loops (matvec, expert gate/up/down) split across hardware threads with a
// join barrier; per-row arithmetic is unchanged, so results match serial code.
// The Metal device owns residency, the compiled gemma4.metal kernel library and
// the scratch buffers, all set up once at open.
#include "gemma4/gemma4_metal.h"

#include "engine/arena_budget.h"
#include "engine/stream.h"
#include "gemma4/gemma4_layout.h"
#include "gemma4/gemma4_profile.h"
#include "gguf_lite.h"
#include "mtl_rt.h"
#include "ref_quant.h"

#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>
#include <utility>
#include <vector>

namespace strata::metal_gemma4 {

namespace {

constexpr int kLayers = 30;
constexpr int kEmb = 2816;
constexpr int kVocab = 262144;
constexpr int kExperts = 128;
constexpr int kTopK = 8;
constexpr int kFfnShared = 2112;
constexpr int kFfnExp = 704;
constexpr int kHeads = 16;
constexpr int kSwaWindow = 1024;
constexpr float kEps = 1e-6f;
constexpr float kSoftcap = 30.0f;
const float kEmbScale = std::sqrt(static_cast<float>(kEmb));
constexpr int kChunkResident = 32;       // prefill chunk, resident path
constexpr int kChunkStream = 8;          // prefill chunk, stream path (at_layer decode windows)
constexpr int kMinSlots = 128;           // arena slots per size class: one token's top-8 plus a chunk's union

float dot_f32(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void rms_norm(const float* x, const float* w, float* y, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float g = 1.0f / std::sqrt(s / n + kEps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * g * w[i];
}

void rms_plain(const float* x, float* y, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float g = 1.0f / std::sqrt(s / n + kEps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * g;
}

inline float gelu_tanh(float x) {
    const float c = 0.7978845608028654f * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + std::tanh(c));
}

// NEOX half-split RoPE on the first n_rot dims: pair (x[j], x[j+n_rot/2]) rotates
// by angle pos * base^(-2j/n_rot) / factors[j] (factors null: /1).  Matches
// ggml_rope_ext in NEOX mode with freq_scale 1, ext_factor 0, attn_factor 1.
void rope_neox(float* x, int head_dim, int n_rot, float base, int pos, const float* factors) {
    const int half = n_rot / 2;
    for (int j = 0; j < half; ++j) {
        const float ff = factors ? factors[j] : 1.0f;
        const float ang = (float)pos * std::pow(base, -2.0f * (float)j / (float)n_rot) / ff;
        const float c = std::cos(ang), s = std::sin(ang);
        const float a = x[j], b = x[j + half];
        x[j] = a * c - b * s;
        x[j + half] = a * s + b * c;
    }
}

void softmax_inplace(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - m); s += x[i]; }
    const float inv = (float)(1.0 / s);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Per-thread dequant scratch for row-parallel loops.  Each worker thread keeps
// its own buffer (grown on demand), so parallel rows never share mutable state.
thread_local std::vector<float> tl_tmp;
inline float* tmp_for(size_t n) {
    if (tl_tmp.size() < n) tl_tmp.resize(n);
    return tl_tmp.data();
}

// Mirror structs of the Metal forward glue (kernels/gemma4.metal, gemv.metal).
// Layouts must match the MSL structs exactly (uint = 32 bits).
struct G4AttnBatchA {
    uint32_t T, H, Hkv, hd;
    int32_t p0;
    uint32_t swa, ring_rows, k_stride;
};
struct G4TopkA {
    uint32_t T, N, K;
};
struct GemvArgsA {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};
struct DqArgsQ { uint32_t n_in, n_out, row_bytes, perm; };
struct GemmArgsQ { int32_t M, N, K, pad; };
uint32_t qmm_unit(int type) {
    return type == ref::Q2_0 || type == ref::IQ3_S || type == ref::BF16 || type == ref::F32 ? 16u : 32u;
}

bool write_q_trace(const std::string& path, const float* data, size_t count, bool append,
                   std::string& err) {
    std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!out) {
        err = "gemma4: cannot open Q trace '" + path + "'";
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), (std::streamsize)(count * sizeof(float)));
    if (!out) {
        err = "gemma4: cannot write Q trace '" + path + "'";
        return false;
    }
    return true;
}

}  // namespace

struct Gemma4MetalEngine::Impl {
    gguf::File f;
    mtl::Context cx;
    mtl::Buffer W;  // resident: no-copy wrap of the GGUF; stream: the dense buffer
    const uint8_t* base = nullptr;  // weight bytes: f.map (resident) or W.ptr (stream)
    Gemma4Layout lay;
    strata::metal_engine::ExpertStream stream;
    bool streamed = false;
    int max_ctx = 8192;
    int pos = 0;
    uint64_t dense_bytes = 0;
    int q_trace_layer = -1;
    std::string q_trace_prefix;
    bool q_trace_started = false;

    int lib_g4 = -1;
    mtl::Pipeline p_rms, p_rms_plain, p_geglu, p_rope, p_attn_max, p_attn_sum, p_attn_head,
        p_add_scaled, p_logit_cap;
    // ---- Metal dispatch path (default; the CPU reference stays behind --cpu-ref) --
    // Batched GPU forward reusing the dtype-specific gemv kernels (Q8_0/Q5_0/Q4_K/F32)
    // and the single-row Gemma kernels above; only attn_batch/topk8/glue are new.
    // Micro-chunks of at most kT tokens; two command buffers per layer (A: attention
    // + shared FFN + router/topk; B: routed experts + combine), because the expert
    // set (GPU topk readback) and the arena slots (at_layer) are known only after A.
    static constexpr int kT = 32;
    bool use_gpu = true;
    int lib_gmv = -1;
    int lib_qmm = -1;
    mtl::Pipeline p_act_f16, p_q_gemm;
    std::map<int, mtl::Pipeline> p_q_dq;
    mtl::Pipeline p_xprep, p_attn_b, p_topk, p_copy, p_cvt, p_rscale, p_wadd, p_scale;
    std::map<std::pair<int, int>, mtl::Pipeline> p_gemv;  // (weight type, n_tok)
    // GPU window buffers (sized for kT tokens; shared storage, CPU-visible).
    mtl::Buffer b_xn16, b_qw16;
    mtl::Buffer b_hid[2], b_xn, b_moe, b_xprep, b_q, b_qr, b_kf, b_kr, b_vf, b_kstg, b_vstg,
        b_o, b_oproj, b_ao, b_tmp, b_rlog, b_ids, b_w, b_shg, b_shu, b_shh, b_shp, b_ymoe,
        b_exg, b_exu, b_exh, b_exd, b_wmask, b_last, b_logits;
    mtl::Buffer b_qtrace_x, b_qtrace_raw;
    std::vector<mtl::Buffer> gkv_k, gkv_v;  // per-layer GPU F16 KV rings
    int cur_hid = 0;

    // CPU state, sized once at open for 32-token chunks.
    std::vector<float> acc;                          // n_embd accumulator
    std::vector<float> row;                          // general scratch (rms outputs, router input)
    std::vector<float> shp;                          // shared-FFN post-norm output (2816)
    // CPU state, sized once at open for 32-token chunks.
    std::vector<std::vector<uint16_t>> kv_k, kv_v;  // per layer F16 rows
    std::vector<float> logits;                       // n_vocab, last row
    std::vector<float> hid, attn_out, moe_in;        // 32 * n_embd
    std::vector<float> qq, kk, vv, oo;               // 32 * heads * max_head_dim
    std::vector<float> rlog;                         // 32 * n_expert router logits
    std::vector<float> sh_g, sh_u, sh_h;             // 32 * ffn_shared
    std::vector<float> ex_g, ex_u, ex_h;             // ffn_exp (one token)
    std::vector<float> scores;                       // max_ctx attention scores
    std::vector<uint8_t> exp_bytes;                  // max expert slice (gate/up/down)
    std::vector<float> gate_w8;                      // top-8 weights per token (32 * 8)
    std::vector<int32_t> gate_id8;                   // top-8 ids per token (32 * 8)
    std::vector<uint64_t> exp_counts;                // n_layers * n_expert usage

    const uint8_t* wptr(const gguf::Tensor* t) const { return base + t->offset; }

    // Worker count for row-parallel loops (0/unknown -> serial).
    const unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());

    // Runs fn(b, e) over [0, n) in contiguous chunks on nthreads workers; the
    // caller joins here, so no task outlives the call.  fn must write disjoint
    // outputs per row and treat x/weights as read-only.
    template <typename Fn>
    void parallel_rows(int n, Fn fn) {
        if (nthreads <= 1 || n <= 1) { fn(0, n); return; }
        unsigned nw = nthreads;
        if (nw > (unsigned)n) nw = (unsigned)n;
        const int chunk = (n + (int)nw - 1) / (int)nw;
        std::vector<std::thread> th;
        th.reserve(nw - 1);
        for (unsigned i = 1; i < nw; ++i) {
            const int b = (int)i * chunk;
            const int e = std::min(b + chunk, n);
            if (b >= e) break;
            th.emplace_back([fn, b, e] { fn(b, e); });
        }
        fn(0, std::min(chunk, n));
        for (auto& t : th) t.join();
    }

    // out[j] = dot(row j of W, x) for a ggml-order [n_in, n_out] matrix.
    // Rows split across threads; each row's dequant uses thread-local scratch.
    void matvec(const gguf::Tensor* t, const float* x, float* out) {
        const int n_in = (int)t->shape[0], n_out = (int)t->shape[1];
        const size_t rb = ref::row_bytes(t->type, n_in);
        const uint8_t* w = wptr(t);
        if (t->type == ref::F32) {
            parallel_rows(n_out, [&](int b, int e) {
                for (int j = b; j < e; ++j)
                    out[j] = dot_f32((const float*)(w + (size_t)j * rb), x, n_in);
            });
            return;
        }
        parallel_rows(n_out, [&](int b, int e) {
            float* tmp = tmp_for((size_t)n_in);
            for (int j = b; j < e; ++j) {
                ref::dequant(t->type, w + (size_t)j * rb, tmp, (size_t)n_in);
                out[j] = dot_f32(tmp, x, n_in);
            }
        });
    }
    // One layer over a micro-chunk of T tokens starting at absolute position p0.
    // hidden[0..T) holds the layer inputs on entry and the outputs on return.
    bool layer_forward(float* hidden, int l, int T, int p0, int32_t* ids8, float* w8, std::string& err);
    // Metal dispatch path.
    const mtl::Pipeline& gemv_pipe(int type, int n_tok);
    void disp_gemv(std::vector<mtl::Dispatch>& ds, const gguf::Tensor* t,
                   const mtl::Buffer& wbuf, size_t woff, const mtl::Buffer& xp, size_t xoff,
                   const mtl::Buffer& out, size_t ooff, int T, uint32_t x_stride,
                   uint32_t y_stride, int n_out_o = -1);
    void disp_q_mm(std::vector<mtl::Dispatch>& ds, const gguf::Tensor* t, int T);
    bool open_gpu(std::string& err);
    bool fwd_gpu(const int32_t* ids, int n_tok, bool need_logits, bool use_q_mm,
                 const float*& logits_out, std::string& err);

    bool open_metal(std::string& err) {
        std::string why;
        lib_g4 = cx.compile_try({"gemma4.metal"}, "#define NO_GGML_COMMON 1\n", false, &why);
        if (lib_g4 < 0) { err = "gemma4 kernels do not compile: " + why; return false; }
        p_rms = cx.pipeline(lib_g4, "g4_rms_norm");
        p_rms_plain = cx.pipeline(lib_g4, "g4_rms_plain");
        p_geglu = cx.pipeline(lib_g4, "g4_geglu");
        p_rope = cx.pipeline(lib_g4, "g4_rope_neox");
        p_attn_max = cx.pipeline(lib_g4, "g4_attn_max");
        p_attn_sum = cx.pipeline(lib_g4, "g4_attn_sum");
        p_attn_head = cx.pipeline(lib_g4, "g4_attn_head");
        p_add_scaled = cx.pipeline(lib_g4, "g4_add_scaled");
        p_logit_cap = cx.pipeline(lib_g4, "g4_logit_cap");
        return true;
    }
};

// ---- Metal dispatch path definitions -------------------------------------------

static int ggxkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K:
        case ref::Q5_K: return 2;
        case ref::Q6_K:
        case ref::Q3_K:
        case ref::Q2_K: return 3;
        default: return 0;
    }
}

const mtl::Pipeline& Gemma4MetalEngine::Impl::gemv_pipe(int type, int n_tok) {
    Impl& m = *this;
    auto key = std::make_pair(type, n_tok);
    auto it = m.p_gemv.find(key);
    if (it == m.p_gemv.end()) {
        const std::string name = "gemv_" + std::to_string(type) + "_32_1_4_1";
        it = m.p_gemv.emplace(key, m.cx.pipeline(m.lib_gmv, name, mtl::Constants().i(0, n_tok))).first;
        mtl::require_fit(it->second, 128, name.c_str());
    }
    return it->second;
}

// Appends gemv dispatches for a (possibly fused-slice) matrix over T tokens in
// blocks of at most 8 (the kernels' NTOK limit).  n_out_o forces the row count
// for expert slices whose tensor shape covers more rows (fused gate/up).
void Gemma4MetalEngine::Impl::disp_gemv(std::vector<mtl::Dispatch>& ds, const gguf::Tensor* t,
                                         const mtl::Buffer& wbuf, size_t woff, const mtl::Buffer& xp,
                                         size_t xoff, const mtl::Buffer& out, size_t ooff, int T,
                                         uint32_t x_stride, uint32_t y_stride, int n_out_o) {
    Impl& m = *this;
    const uint32_t n_in = (uint32_t)t->shape[0];
    const uint32_t n_out = n_out_o >= 0 ? (uint32_t)n_out_o
                                        : (t->shape.size() > 1 ? (uint32_t)t->shape[1] : 1u);
    const uint32_t rb = (uint32_t)ref::row_bytes(t->type, (int)n_in);
    const uint32_t plane = (uint32_t)T * n_in;  // floats per prepared-x plane
    const uint32_t k = (uint32_t)ggxkind(t->type);
    for (int b = 0; b < T; b += 8) {
        const int nb = std::min(8, T - b);
        GemvArgsA ga{n_in, n_out, (uint32_t)nb, rb, x_stride, y_stride};
        mtl::Dispatch d;
        d.p = &m.gemv_pipe(t->type, nb);
        d.args = {mtl::Arg::B(wbuf, woff),
                  mtl::Arg::B(xp, xoff + ((size_t)k * plane + (size_t)b * x_stride) * 4),
                  mtl::Arg::B(xp, xoff + ((size_t)4 * plane + (size_t)b * (n_in / 16)) * 4),
                  mtl::Arg::B(out, ooff + (size_t)b * y_stride * 4), mtl::Arg::V(ga)};
        d.grid[0] = (n_out + 3) / 4;
        d.tg[0] = 128;
        ds.push_back(std::move(d));
    }
}
void Gemma4MetalEngine::Impl::disp_q_mm(std::vector<mtl::Dispatch>& ds, const gguf::Tensor* t, int T) {
    Impl& m = *this;
    const uint32_t n_in = (uint32_t)t->shape[0];
    const uint32_t n_out = (uint32_t)t->shape[1];
    const uint32_t n_act = (uint32_t)T * n_in;
    const uint32_t unit = qmm_unit(t->type);
    const uint32_t row_bytes = (uint32_t)ref::row_bytes(t->type, (int)n_in);
    DqArgsQ da{n_in, n_out, row_bytes, 0};
    GemmArgsQ ga{T, (int32_t)n_out, (int32_t)n_in, 0};

    mtl::Dispatch d_act;
    d_act.p = &m.p_act_f16;
    d_act.args = {mtl::Arg::B(m.b_xn), mtl::Arg::B(m.b_xn16), mtl::Arg::V(n_act)};
    d_act.grid[0] = (n_act + 255) / 256; d_act.tg[0] = 256;
    ds.push_back(std::move(d_act));

    mtl::Dispatch d_dq;
    d_dq.p = &m.p_q_dq.at(t->type);
    d_dq.args = {mtl::Arg::B(m.W, t->offset), mtl::Arg::B(m.b_qw16), mtl::Arg::V(da)};
    d_dq.grid[0] = (n_in / unit + 63) / 64; d_dq.grid[1] = n_out; d_dq.tg[0] = 64;
    ds.push_back(std::move(d_dq));

    mtl::Dispatch d_mm;
    d_mm.p = &m.p_q_gemm;
    d_mm.args = {mtl::Arg::B(m.b_xn16), mtl::Arg::B(m.b_qw16), mtl::Arg::B(m.b_q), mtl::Arg::V(ga)};
    d_mm.grid[0] = (n_out + 63) / 64; d_mm.grid[1] = ((uint32_t)T + 63) / 64; d_mm.tg[0] = 128;
    ds.push_back(std::move(d_mm));
}


bool Gemma4MetalEngine::Impl::open_gpu(std::string& err) {
    Impl& m = *this;
    std::string why;
    lib_gmv = cx.compile_try({"quant.metal", "units.metal", "gemv.metal"},
                             "#define GEMV_TYPES GV_SET(0) GV_SET(6) GV_SET(8) GV_SET(12)\n",
                             false, &why);
    if (lib_gmv < 0) { err = "gemma4 gemv kernels do not compile: " + why; return false; }
    lib_qmm = cx.compile_try({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal"},
                             "", false, &why);
    if (lib_qmm < 0) { err = "gemma4 dense-MM kernels do not compile: " + why; return false; }
    p_act_f16 = cx.pipeline(lib_qmm, "act_f16");
    p_q_gemm = cx.pipeline(lib_qmm, "gemm_f16_64_64_4");
    mtl::require_fit(p_act_f16, 256, "act_f16");
    mtl::require_fit(p_q_gemm, 128, "gemm_f16_64_64_4");
    p_xprep = cx.pipeline(lib_gmv, "xprep");
    mtl::require_fit(p_xprep, 256, "xprep");
    p_attn_b = cx.pipeline(lib_g4, "g4_attn_batch");
    mtl::require_fit(p_attn_b, 32, "g4_attn_batch");
    p_topk = cx.pipeline(lib_g4, "g4_topk8");
    mtl::require_fit(p_topk, 32, "g4_topk8");
    p_copy = cx.pipeline(lib_g4, "g4_copy");
    mtl::require_fit(p_copy, 256, "g4_copy");
    p_cvt = cx.pipeline(lib_g4, "g4_cvt_f16");
    mtl::require_fit(p_cvt, 256, "g4_cvt_f16");
    p_rscale = cx.pipeline(lib_g4, "g4_router_scale");
    mtl::require_fit(p_rscale, 256, "g4_router_scale");
    p_wadd = cx.pipeline(lib_g4, "g4_weighted_add");
    mtl::require_fit(p_wadd, 256, "g4_weighted_add");
    p_scale = cx.pipeline(lib_g4, "g4_scale");
    mtl::require_fit(p_scale, 256, "g4_scale");
    // Every matvec target must be a gemv-covered dtype.
    for (int l = 0; l < (int)m.lay.layers.size(); ++l) {
        const Gemma4Layer& ll = m.lay.layers[(size_t)l];
        const Gemma4Dense& d = ll.dense;
        const gguf::Tensor* ts[] = {d.attn_q, d.attn_k, d.attn_v, d.attn_output, d.ffn_gate,
                                    d.ffn_up, d.ffn_down, d.ffn_gate_inp, ll.gate_up, ll.down,
                                    m.lay.token_embd};
        for (const gguf::Tensor* t : ts) {
            if (t == nullptr) continue;
            if (t->type != ref::F32 && t->type != ref::Q5_0 && t->type != ref::Q8_0 &&
                t->type != ref::Q4_K) {
                err = "gemma4: tensor '" + t->name + "' has a dtype with no Metal gemv kernel";
                return false;
            }
        }
    }
    size_t max_q_elems = 0;
    for (const Gemma4Layer& ll : m.lay.layers) {
        const gguf::Tensor* q = ll.dense.attn_q;
        if (q == nullptr) continue;
        const size_t n_in = (size_t)q->shape[0], n_out = (size_t)q->shape[1];
        max_q_elems = std::max(max_q_elems, n_in * n_out);
        if (m.p_q_dq.count(q->type) == 0) {
            const std::string name = "dq_f16_" + std::to_string(q->type);
            mtl::Pipeline p = m.cx.pipeline(m.lib_qmm, name);
            mtl::require_fit(p, 64, name.c_str());
            m.p_q_dq.emplace(q->type, std::move(p));
        }
    }
    if (max_q_elems == 0) { err = "gemma4: no query weights for dense-MM"; return false; }
    const uint64_t qmm_scratch_bytes = 2ull * ((size_t)kT * kEmb + max_q_elems);
    const int T = kT;
    auto F = [&](size_t n) { return m.cx.alloc(n * 4); };
    b_hid[0] = F((size_t)T * kEmb);
    b_hid[1] = F((size_t)T * kEmb);
    auto FX = [&](int n) { return m.cx.alloc(((size_t)4 * T * n + (size_t)T * n / 16) * 4); };
    b_xn16 = m.cx.alloc(2ull * (size_t)T * kEmb);
    b_qw16 = m.cx.alloc(2ull * max_q_elems);
    b_xn = FX(kEmb);
    b_moe = FX(kEmb);
    b_xprep = FX(kEmb);
    b_shh = FX(kFfnShared);
    b_exh = FX(kFfnExp);
    b_q = F((size_t)T * kHeads * 512);
    if (!m.q_trace_prefix.empty()) {
        b_qtrace_x = F((size_t)T * kEmb);
        b_qtrace_raw = F((size_t)T * kHeads * 512);
    }
    b_qr = F((size_t)T * kHeads * 512);
    b_kf = F((size_t)T * 8 * 512);
    b_kr = F((size_t)T * 8 * 512);
    b_vf = F((size_t)T * 8 * 512);
    b_kstg = m.cx.alloc((size_t)T * 8 * 512 * 2);
    b_vstg = m.cx.alloc((size_t)T * 8 * 512 * 2);
    b_o = F((size_t)T * kHeads * 512);
    b_oproj = F((size_t)T * kEmb);
    b_ao = F((size_t)T * kEmb);
    b_tmp = F((size_t)T * kEmb);
    b_shp = F((size_t)T * kEmb);
    b_ymoe = F((size_t)T * kEmb);
    b_exd = F((size_t)T * kEmb);
    b_rlog = F((size_t)T * kExperts);
    b_ids = m.cx.alloc((size_t)T * kTopK * 4);
    b_w = F((size_t)T * kTopK);
    b_wmask = F(128u * kT);
    b_shg = F((size_t)T * kFfnShared);
    b_shu = F((size_t)T * kFfnShared);
    b_exg = F((size_t)T * kFfnExp);
    b_exu = F((size_t)T * kFfnExp);
    b_last = F(kEmb);
    b_logits = F(kVocab);
    gkv_k.resize((size_t)kLayers);
    gkv_v.resize((size_t)kLayers);
    uint64_t kv_total = 0;
    for (int l = 0; l < kLayers; ++l) {
        const Gemma4Layer& ll = m.lay.layers[(size_t)l];
        const size_t rows = ll.is_swa ? (size_t)kSwaWindow : (size_t)m.max_ctx;
        const size_t n = rows * ll.n_head_kv * ll.head_dim;
        gkv_k[(size_t)l] = m.cx.alloc(n * 2);
        gkv_v[(size_t)l] = m.cx.alloc(n * 2);
        kv_total += 2 * n * 2;
    }
    if (kv_total + qmm_scratch_bytes + (64ull << 20) > m.cx.recommended_working_set()) {
        err = "gemma4: GPU KV rings and Q projection scratch do not fit the working set; rerun with smaller --max-context";
        return false;
    }
    return true;
}
bool Gemma4MetalEngine::Impl::fwd_gpu(const int32_t* ids, int n_tok, bool need_logits,
                                       bool use_q_mm, const float*& logits_out, std::string& err) {
    Impl& m = *this;
    logits_out = nullptr;
    const int T = n_tok;
    const int p0 = m.pos;
    // Embed on the CPU (gather + sqrt scale); everything else runs on Metal.
    float* hid0 = m.b_hid[m.cur_hid].as<float>();
    const size_t erb = ref::row_bytes(m.lay.token_embd->type, kEmb);
    const uint8_t* emb = m.wptr(m.lay.token_embd);
    for (int i = 0; i < T; ++i) {
        float* h = hid0 + (size_t)i * kEmb;
        ref::dequant(m.lay.token_embd->type, emb + (size_t)ids[i] * erb, h, kEmb);
        for (int j = 0; j < kEmb; ++j) h[j] *= kEmbScale;
    }
    const uint32_t* smap = m.streamed ? m.stream.smap().as<uint32_t>() : nullptr;
    std::vector<mtl::Dispatch> ds;
    ds.reserve(8192);
    std::vector<int32_t> union_e;
    union_e.reserve(128);
    const float eps = 1e-6f;
    auto push_norm = [&](const mtl::Pipeline& p, const mtl::Buffer& x, size_t xo,
                         const mtl::Buffer& w, size_t wo, const mtl::Buffer& y, size_t yo,
                         uint32_t n) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(w, wo), mtl::Arg::B(y, yo), mtl::Arg::V(n),
                  mtl::Arg::V(eps)};
        d.grid[0] = 1;
        d.tg[0] = 256;
        d.tg_mem = 256 * 4;
        ds.push_back(std::move(d));
    };
    auto push_plain = [&](const mtl::Buffer& x, size_t xo, const mtl::Buffer& y, size_t yo,
                          uint32_t n) {
        mtl::Dispatch d;
        d.p = &m.p_rms_plain;
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(y, yo), mtl::Arg::V(n), mtl::Arg::V(eps)};
        d.grid[0] = 1;
        d.tg[0] = 256;
        d.tg_mem = 256 * 4;
        ds.push_back(std::move(d));
    };
    auto push_flat = [&](const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t n) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = std::move(args);
        d.grid[0] = (n + 255) / 256;
        d.tg[0] = 256;
        ds.push_back(std::move(d));
    };
    auto push_rope = [&](const mtl::Buffer& x, size_t xo, const mtl::Buffer& y, size_t yo,
                         uint32_t hd, uint32_t n_rot, float base, int pos, uint32_t has,
                         const mtl::Buffer& fb, size_t fo) {
        mtl::Dispatch d;
        d.p = &m.p_rope;
        const int32_t ip = pos;
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(y, yo), mtl::Arg::V(hd), mtl::Arg::V(n_rot),
                  mtl::Arg::V(base), mtl::Arg::V(ip), mtl::Arg::V(has), mtl::Arg::B(fb, fo)};
        d.grid[0] = (hd + 255) / 256;
        d.tg[0] = 256;
        ds.push_back(std::move(d));
    };
    for (int l = 0; l < kLayers; ++l) {
        const Gemma4Layer& ll = m.lay.layers[(size_t)l];
        const Gemma4Dense& d = ll.dense;
        const int hd = (int)ll.head_dim, hkv = (int)ll.n_head_kv;
        const uint32_t n_rot = ll.is_swa ? (uint32_t)hd : ll.head_dim;
        const float base = (float)ll.rope_base;
        const bool has_f = !ll.is_swa && m.lay.rope_freqs != nullptr;
        // ---- Phase A: attention, shared FFN, router ----
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_hid[m.cur_hid], ((size_t)t * kEmb) * 4, m.W,
                      d.attn_norm->offset, m.b_xn, ((size_t)t * kEmb) * 4, kEmb);
        if (use_q_mm) {
            disp_q_mm(ds, d.attn_q, T);
        } else {
            disp_gemv(ds, d.attn_q, m.W, d.attn_q->offset, m.b_xn, 0, m.b_q, 0, T, kEmb,
                      (uint32_t)(kHeads * hd));
        }
        if (m.q_trace_layer == l) {
            const uint32_t nx = (uint32_t)(T * kEmb);
            const uint32_t nq = (uint32_t)(T * kHeads * hd);
            push_flat(m.p_copy, {mtl::Arg::B(m.b_xn), mtl::Arg::B(m.b_qtrace_x),
                                 mtl::Arg::V(nx)}, nx);
            push_flat(m.p_copy, {mtl::Arg::B(m.b_q), mtl::Arg::B(m.b_qtrace_raw),
                                 mtl::Arg::V(nq)}, nq);
        }
        disp_gemv(ds, d.attn_k, m.W, d.attn_k->offset, m.b_xn, 0, m.b_kf, 0, T, kEmb,
                  (uint32_t)(hkv * hd));
        if (d.attn_v != nullptr)
            disp_gemv(ds, d.attn_v, m.W, d.attn_v->offset, m.b_xn, 0, m.b_vf, 0, T, kEmb,
                      (uint32_t)(hkv * hd));
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < kHeads; ++h)
                push_norm(m.p_rms, m.b_q, (((size_t)t * kHeads + h) * hd) * 4, m.W,
                          d.attn_q_norm->offset, m.b_q, (((size_t)t * kHeads + h) * hd) * 4,
                          (uint32_t)hd);
        if (d.attn_v == nullptr)
            push_flat(m.p_copy,
                      {mtl::Arg::B(m.b_kf), mtl::Arg::B(m.b_vf),
                       mtl::Arg::V((uint32_t)(T * hkv * hd))},
                      (uint32_t)(T * hkv * hd));
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < hkv; ++h) {
                const size_t o = (((size_t)t * hkv + h) * hd) * 4;
                push_norm(m.p_rms, m.b_kf, o, m.W, d.attn_k_norm->offset, m.b_kf, o,
                          (uint32_t)hd);
                push_plain(m.b_vf, o, m.b_vf, o, (uint32_t)hd);
            }
        for (int t = 0; t < T; ++t) {
            const int pos = p0 + t;
            for (int h = 0; h < kHeads; ++h)
                push_rope(m.b_q, (((size_t)t * kHeads + h) * hd) * 4, m.b_qr,
                           (((size_t)t * kHeads + h) * hd) * 4, (uint32_t)hd, n_rot, base, pos,
                           has_f ? 1u : 0u, m.W,
                           has_f ? m.lay.rope_freqs->offset : 0);
            for (int h = 0; h < hkv; ++h)
                push_rope(m.b_kf, (((size_t)t * hkv + h) * hd) * 4, m.b_kr,
                           (((size_t)t * hkv + h) * hd) * 4, (uint32_t)hd, n_rot, base, pos,
                           has_f ? 1u : 0u, m.W,
                           has_f ? m.lay.rope_freqs->offset : 0);
        }
        push_flat(m.p_cvt,
                  {mtl::Arg::B(m.b_kr), mtl::Arg::B(m.b_kstg),
                   mtl::Arg::V((uint32_t)(T * hkv * hd))},
                  (uint32_t)(T * hkv * hd));
        push_flat(m.p_cvt,
                  {mtl::Arg::B(m.b_vf), mtl::Arg::B(m.b_vstg),
                   mtl::Arg::V((uint32_t)(T * hkv * hd))},
                  (uint32_t)(T * hkv * hd));
        {
            G4AttnBatchA aa{(uint32_t)T, (uint32_t)kHeads, (uint32_t)hkv, (uint32_t)hd, p0,
                            ll.is_swa ? 1u : 0u, ll.is_swa ? (uint32_t)kSwaWindow : (uint32_t)m.max_ctx,
                            (uint32_t)(hkv * hd)};
            mtl::Dispatch da;
            da.p = &m.p_attn_b;
            da.args = {mtl::Arg::B(m.b_qr), mtl::Arg::B(m.b_kstg), mtl::Arg::B(m.b_vstg),
                       mtl::Arg::B(m.gkv_k[(size_t)l]), mtl::Arg::B(m.gkv_v[(size_t)l]),
                       mtl::Arg::B(m.b_o), mtl::Arg::V(aa)};
            da.grid[0] = (uint32_t)(T * kHeads);
            da.tg[0] = 32;
            ds.push_back(std::move(da));
        }
        disp_gemv(ds, d.attn_output, m.W, d.attn_output->offset, m.b_o, 0, m.b_oproj, 0, T,
                  (uint32_t)(kHeads * hd), kEmb);
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_oproj, ((size_t)t * kEmb) * 4, m.W,
                      d.post_attention_norm->offset, m.b_tmp, ((size_t)t * kEmb) * 4, kEmb);
        push_flat(m.p_add_scaled,
                  {mtl::Arg::B(m.b_hid[m.cur_hid]), mtl::Arg::B(m.b_tmp), mtl::Arg::B(m.b_ao),
                   mtl::Arg::V(1.0f), mtl::Arg::V((uint32_t)(T * kEmb))},
                  (uint32_t)(T * kEmb));
        // shared expert
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_ao, ((size_t)t * kEmb) * 4, m.W, d.ffn_norm->offset,
                      m.b_xn, ((size_t)t * kEmb) * 4, kEmb);
        disp_gemv(ds, d.ffn_gate, m.W, d.ffn_gate->offset, m.b_xn, 0, m.b_shg, 0, T, kEmb,
                  kFfnShared);
        disp_gemv(ds, d.ffn_up, m.W, d.ffn_up->offset, m.b_xn, 0, m.b_shu, 0, T, kEmb,
                  kFfnShared);
        push_flat(m.p_geglu,
                  {mtl::Arg::B(m.b_shg), mtl::Arg::B(m.b_shu), mtl::Arg::B(m.b_shh),
                   mtl::Arg::V((uint32_t)(T * kFfnShared))},
                  (uint32_t)(T * kFfnShared));
        disp_gemv(ds, d.ffn_down, m.W, d.ffn_down->offset, m.b_shh, 0, m.b_tmp, 0, T,
                  kFfnShared, kEmb);
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_tmp, ((size_t)t * kEmb) * 4, m.W,
                      d.post_ffw_norm_1->offset, m.b_shp, ((size_t)t * kEmb) * 4, kEmb);
        // Routed experts use the pre_ffw_norm_2-weighted norm of ao; the router
        // uses the unweighted RMS times gate_inp scale (b_xn is dead by now).
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_ao, ((size_t)t * kEmb) * 4, m.W,
                      d.pre_ffw_norm_2->offset, m.b_moe, ((size_t)t * kEmb) * 4, kEmb);
        {
            mtl::Dispatch dx;
            dx.p = &m.p_xprep;
            dx.args = {mtl::Arg::B(m.b_moe), mtl::Arg::B(m.b_xprep), mtl::Arg::V(kEmb),
                       mtl::Arg::V((uint32_t)T)};
            dx.grid[0] = ((uint32_t)(kEmb / 16 * T) + 255) / 256;
            dx.tg[0] = 256;
            ds.push_back(std::move(dx));
        }
        for (int t = 0; t < T; ++t)
            push_plain(m.b_ao, ((size_t)t * kEmb) * 4, m.b_xn, ((size_t)t * kEmb) * 4, kEmb);
        {
            const float r = 1.0f / kEmbScale;
            mtl::Dispatch dr;
            dr.p = &m.p_rscale;
            dr.args = {mtl::Arg::B(m.b_xn), mtl::Arg::B(m.W, d.ffn_gate_inp_scale->offset),
                       mtl::Arg::B(m.b_xn), mtl::Arg::V((uint32_t)T), mtl::Arg::V(kEmb),
                       mtl::Arg::V(r)};
            dr.grid[0] = ((uint32_t)(T * kEmb) + 255) / 256;
            dr.tg[0] = 256;
            ds.push_back(std::move(dr));
        }
        disp_gemv(ds, d.ffn_gate_inp, m.W, d.ffn_gate_inp->offset, m.b_xn, 0, m.b_rlog, 0, T,
                  kEmb, kExperts);
        {
            G4TopkA ta{(uint32_t)T, (uint32_t)kExperts, (uint32_t)kTopK};
            mtl::Dispatch dt;
            dt.p = &m.p_topk;
            dt.args = {mtl::Arg::B(m.b_rlog), mtl::Arg::B(m.b_ids), mtl::Arg::B(m.b_w),
                       mtl::Arg::V(ta)};
            dt.grid[0] = (uint32_t)T;
            dt.tg[0] = 32;
            ds.push_back(std::move(dt));
        }
        m.cx.run(ds);
        ds.clear();
        const int32_t* gids = m.b_ids.as<int32_t>();
        const float* gw = m.b_w.as<float>();
        union_e.clear();
        bool seen[128] = {};
        for (int i = 0; i < T * kTopK; ++i) {
            const int e = gids[i];
            if (e < 0 || e >= kExperts) { err = "gemma4: router produced an out-of-range expert"; return false; }
            if (!seen[e]) { seen[e] = true; union_e.push_back(e); }
        }
        std::sort(union_e.begin(), union_e.end());
        float* wm = m.b_wmask.as<float>();
        const float* dscale = (const float*)m.wptr(d.ffn_down_exps_scale);
        for (size_t ui = 0; ui < union_e.size(); ++ui)
            for (int t = 0; t < T; ++t) {
                float w = 0.0f;
                for (int j = 0; j < kTopK; ++j)
                    if (gids[(size_t)t * kTopK + j] == union_e[ui]) {
                        // Router weight times the expert's learned down scale.
                        w = gw[(size_t)t * kTopK + j] * dscale[union_e[ui]];
                        break;
                    }
                wm[ui * (size_t)T + t] = w;
            }
        for (int i = 0; i < T * kTopK; ++i) m.exp_counts[(size_t)l * kExperts + gids[i]]++;
        if (m.streamed) m.stream.at_layer(l, T, kTopK, gids, nullptr);
        {
            const size_t k_stride = (size_t)hkv * hd;
            uint16_t* Kr = m.gkv_k[(size_t)l].as<uint16_t>();
            uint16_t* Vr = m.gkv_v[(size_t)l].as<uint16_t>();
            const uint16_t* Ks = m.b_kstg.as<uint16_t>();
            const uint16_t* Vs = m.b_vstg.as<uint16_t>();
            const size_t ring = ll.is_swa ? (size_t)kSwaWindow : (size_t)m.max_ctx;
            for (int t = 0; t < T; ++t) {
                const size_t slot = ((size_t)(p0 + t) % ring) * k_stride;
                std::memcpy(Kr + slot, Ks + (size_t)t * k_stride, k_stride * 2);
                std::memcpy(Vr + slot, Vs + (size_t)t * k_stride, k_stride * 2);
            }
        }
        // ---- Phase B: routed experts (masked over T) + combine ----
        std::memset(m.b_ymoe.ptr, 0, (size_t)T * kEmb * 4);
        for (size_t ui = 0; ui < union_e.size(); ++ui) {
            const int e = union_e[ui];
            const mtl::Buffer* eb;
            size_t goff, uoff, doff;
            if (!m.streamed) {
                eb = &m.W;
                goff = ll.gate_offset((uint32_t)e);
                uoff = goff + ll.gate_bytes;
                doff = ll.down_offset((uint32_t)e);
            } else {
                const uint32_t v = smap[(size_t)l * 512 + e];
                const uint32_t c = v >> 28, page = v & 0x0FFFFFFFu;
                eb = &m.stream.chunk((int)c);
                const size_t slot = (size_t)page * 16384;
                goff = slot;
                uoff = slot + ll.gate_bytes;
                doff = slot + ll.gate_bytes + ll.up_bytes;
            }
            disp_gemv(ds, ll.gate_up, *eb, goff, m.b_xprep, 0, m.b_exg, 0, T, kEmb, kFfnExp,
                      (int)kFfnExp);
            disp_gemv(ds, ll.gate_up, *eb, uoff, m.b_xprep, 0, m.b_exu, 0, T, kEmb, kFfnExp,
                      (int)kFfnExp);
            push_flat(m.p_geglu,
                      {mtl::Arg::B(m.b_exg), mtl::Arg::B(m.b_exu), mtl::Arg::B(m.b_exh),
                       mtl::Arg::V((uint32_t)(T * kFfnExp))},
                      (uint32_t)(T * kFfnExp));
            disp_gemv(ds, ll.down, *eb, doff, m.b_exh, 0, m.b_exd, 0, T, kFfnExp, kEmb, -1);
            push_flat(m.p_wadd,
                      {mtl::Arg::B(m.b_ymoe), mtl::Arg::B(m.b_exd),
                       mtl::Arg::B(m.b_wmask, ui * (size_t)T * 4), mtl::Arg::V((uint32_t)T),
                       mtl::Arg::V(kEmb)},
                      (uint32_t)(T * kEmb));
        }
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_ymoe, ((size_t)t * kEmb) * 4, m.W,
                      d.post_ffw_norm_2->offset, m.b_ymoe, ((size_t)t * kEmb) * 4, kEmb);
        push_flat(m.p_add_scaled,
                  {mtl::Arg::B(m.b_shp), mtl::Arg::B(m.b_ymoe), mtl::Arg::B(m.b_tmp),
                   mtl::Arg::V(1.0f), mtl::Arg::V((uint32_t)(T * kEmb))},
                  (uint32_t)(T * kEmb));
        for (int t = 0; t < T; ++t)
            push_norm(m.p_rms, m.b_tmp, ((size_t)t * kEmb) * 4, m.W, d.post_ffw_norm->offset,
                      m.b_tmp, ((size_t)t * kEmb) * 4, kEmb);
        {
            const int out = 1 - m.cur_hid;
            push_flat(m.p_add_scaled,
                      {mtl::Arg::B(m.b_ao), mtl::Arg::B(m.b_tmp), mtl::Arg::B(m.b_hid[out]),
                       mtl::Arg::V(1.0f), mtl::Arg::V((uint32_t)(T * kEmb))},
                      (uint32_t)(T * kEmb));
            const float lscale = *(const float*)m.wptr(d.layer_output_scale);
            mtl::Dispatch dl;
            dl.p = &m.p_scale;
            dl.args = {mtl::Arg::B(m.b_hid[out]), mtl::Arg::B(m.b_hid[out]),
                       mtl::Arg::V(lscale), mtl::Arg::V((uint32_t)(T * kEmb))};
            dl.grid[0] = ((uint32_t)(T * kEmb) + 255) / 256;
            dl.tg[0] = 256;
            ds.push_back(std::move(dl));
        }
        m.cx.run(ds);
        if (m.q_trace_layer == l) {
            const bool append = m.q_trace_started;
            const size_t nx = (size_t)T * kEmb;
            const size_t nq = (size_t)T * kHeads * hd;
            if (!write_q_trace(m.q_trace_prefix + ".attn_norm.f32",
                               m.b_qtrace_x.as<float>(), nx, append, err) ||
                !write_q_trace(m.q_trace_prefix + ".raw_q.f32",
                               m.b_qtrace_raw.as<float>(), nq, append, err) ||
                !write_q_trace(m.q_trace_prefix + ".qcur.f32",
                               m.b_qr.as<float>(), nq, append, err)) return false;
            const std::string meta_path = m.q_trace_prefix + ".meta";
            std::ofstream meta(meta_path, append ? std::ios::app : std::ios::trunc);
            if (!meta) { err = "gemma4: cannot open Q trace '" + meta_path + "'"; return false; }
            if (!append) meta << "layer " << l << " head_dim " << hd << " q_width " << kHeads * hd << '\n';
            meta << "chunk " << p0 << ' ' << T << '\n';
            if (!meta) { err = "gemma4: cannot write Q trace '" + meta_path + "'"; return false; }
            m.q_trace_started = true;
        }
        ds.clear();
        m.cur_hid = 1 - m.cur_hid;
    }
    m.pos += T;
    if (need_logits) {
        push_norm(m.p_rms, m.b_hid[m.cur_hid], ((size_t)(T - 1) * kEmb) * 4, m.W,
                  m.lay.output_norm->offset, m.b_last, 0, kEmb);
        disp_gemv(ds, m.lay.token_embd, m.W, m.lay.token_embd->offset, m.b_last, 0, m.b_logits,
                  0, 1, kEmb, kVocab);
        push_flat(m.p_logit_cap,
                  {mtl::Arg::B(m.b_logits), mtl::Arg::B(m.b_logits), mtl::Arg::V(kSoftcap),
                   mtl::Arg::V((uint32_t)kVocab)},
                  (uint32_t)kVocab);
        m.cx.run(ds);
        ds.clear();
        logits_out = m.b_logits.as<float>();
    }
    return true;
}

Gemma4MetalEngine::Gemma4MetalEngine() = default;
Gemma4MetalEngine::~Gemma4MetalEngine() = default;

bool Gemma4MetalEngine::open(const std::string& gguf_path, const Options& opt, std::string& err) {
    impl_ = std::make_unique<Impl>();
    Impl& m = *impl_;
    m.max_ctx = opt.ctx <= 0 ? 8192 : opt.ctx;
    m.q_trace_layer = opt.q_trace_layer;
    m.q_trace_prefix = opt.q_trace_prefix;
    if (m.max_ctx < 1 || m.max_ctx > 262144) {
        err = "gemma4: --max-context must be 1..262144";
        return false;
    }

    if (!m.f.open(gguf_path, err)) return false;
    if (!Gemma4Layout::parse(m.f, m.lay, err)) {
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return false;
    }
    if ((m.q_trace_layer >= 0) != !m.q_trace_prefix.empty() || m.q_trace_layer < -1) {
        err = "gemma4: --q-trace-layer and --q-trace-prefix must be set together";
        return false;
    }
    if (m.q_trace_layer >= 0 &&
        (m.q_trace_layer >= (int)m.lay.layers.size() || opt.cpu_ref)) {
        err = opt.cpu_ref ? "gemma4: Q tracing requires the Metal forward path"
                          : "gemma4: Q trace layer is outside the model";
        return false;
    }
    // Quantized payloads may be any block-known type (dequantized generically);
    // norms, scales, the router and rope factors must be F32.
    for (int l = 0; l < (int)m.lay.layers.size(); ++l) {
        const Gemma4Dense& d = m.lay.layers[(size_t)l].dense;
        const gguf::Tensor* f32s[] = {d.attn_norm, d.attn_q_norm, d.attn_k_norm,
                                     d.post_attention_norm, d.ffn_norm, d.post_ffw_norm,
                                     d.pre_ffw_norm_2, d.post_ffw_norm_1, d.post_ffw_norm_2,
                                     d.ffn_gate_inp, d.ffn_gate_inp_scale, d.ffn_down_exps_scale,
                                     d.layer_output_scale, m.lay.output_norm};
        for (const gguf::Tensor* t : f32s)
            if (!t || t->type != ref::F32) {
                err = "gemma4 layout: tensor '" + std::string(t ? t->name : "?") +
                      "' must be F32";
                std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
                return false;
            }
        const Gemma4Layer& ll = m.lay.layers[(size_t)l];
        const gguf::Tensor* qs[] = {d.attn_q, d.attn_k, d.attn_output, d.ffn_gate, d.ffn_up,
                                    d.ffn_down, ll.gate_up, ll.down, m.lay.token_embd};
        for (const gguf::Tensor* t : qs)
            if (!t || !ref::block_known(t->type)) {
                err = "gemma4 layout: tensor '" + std::string(t ? t->name : "?") +
                      "' has an unknown block type";
                std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
                return false;
            }
        if (d.attn_v != nullptr && !ref::block_known(d.attn_v->type)) {
            err = "gemma4 layout: tensor '" + d.attn_v->name + "' has an unknown block type";
            std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
            return false;
        }
    }
    if (m.lay.rope_freqs == nullptr || m.lay.rope_freqs->type != ref::F32) {
        err = "gemma4 layout: tensor 'rope_freqs.weight' must be F32";
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return false;
    }

    const char* env_s = std::getenv("STRATA_METAL_STREAM");
    if (opt.stream || opt.arena_gb > 0.0)
        m.streamed = true;
    else if (env_s && std::string(env_s) == "1")
        m.streamed = true;
    else if (env_s && std::string(env_s) == "0")
        m.streamed = false;
    else
        m.streamed = strata::metal_engine::ExpertStream::wanted(m.f, m.cx);
    if (const char* fe = std::getenv("STRATA_METAL_STREAM_FAKE"); fe && std::string(fe) != "0") {
        err = "metal stream: STRATA_METAL_STREAM_FAKE is refused for gemma4 (timing only, wrong answers)";
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return false;
    }

    // KV geometry: sliding layers a 1024-row ring, full layers max_ctx rows, F16.
    m.kv_k.resize((size_t)kLayers);
    m.kv_v.resize((size_t)kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const Gemma4Layer& ll = m.lay.layers[(size_t)l];
        const size_t rows = ll.is_swa ? (size_t)kSwaWindow : (size_t)m.max_ctx;
        m.kv_k[(size_t)l].assign(rows * ll.n_head_kv * ll.head_dim, 0);
        m.kv_v[(size_t)l].assign(rows * ll.n_head_kv * ll.head_dim, 0);
    }

    if (m.streamed) {
        if (!m.stream.open(m.f, kLayers, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
            return false;
        }
        std::string prof = opt.profile_path;
        if (prof.empty()) {
            if (const char* e = std::getenv("STRATA_METAL_EXPERT_PROFILE")) prof = e;
        }
        if (!prof.empty()) {
            // Strict validation first: a Qwen profile (40/256) is refused here,
            // before the arena falls back to layer-interleaved.
            std::vector<std::pair<uint16_t, uint16_t>> pairs;
            if (!load_expert_profile(prof, kLayers, kExperts, pairs, err)) {
                std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
                return false;
            }
        }
        if (!m.stream.load_dense(m.f, m.cx, {}, m.W, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
            return false;
        }
        m.dense_bytes = m.W.bytes;
        m.base = m.W.as<uint8_t>();
        if (m.f.map && m.f.map_bytes > 0) {
            ::munmap(m.f.map, m.f.map_bytes);
            m.f.map = nullptr;
            m.f.map_bytes = 0;
        }
        uint64_t budget = 0;
        if (opt.arena_gb > 0.0) {
            budget = (uint64_t)(opt.arena_gb * (double)(1ULL << 30));
        } else {
            uint64_t phys = 0;
            size_t plen = sizeof(phys);
            sysctlbyname("hw.memsize", &phys, &plen, nullptr, 0);
            strata::metal_engine::ArenaMem am;
            am.phys = (double)phys;
            am.working_set = (double)m.cx.recommended_working_set();
            am.allocated = (double)m.cx.allocated();
            vm_statistics64_data_t vs{};
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) ==
                KERN_SUCCESS) {
                const double pg = (double)vm_page_size;
                am.available = strata::metal_engine::arena_avail(
                    vs.free_count * pg, vs.purgeable_count * pg, vs.inactive_count * pg,
                    vs.speculative_count * pg, vs.external_page_count * pg);
            } else {
                am.available = (double)phys - (double)m.cx.allocated();
            }
            if (const char* e = std::getenv("STRATA_METAL_ARENA_GB")) am.arena_gb = std::atof(e);
            if (const char* e = std::getenv("STRATA_METAL_KEEP_FREE_GB")) am.keep_gb = std::atof(e);
            budget = (uint64_t)strata::metal_engine::arena_budget(am);
        }
        if (!m.stream.make_arena(m.cx, budget, prof, kMinSlots, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
            return false;
        }
        m.stream.reset_stats();  // the request's delta, without the preload
    } else {
        size_t max_span = 0;
        for (const auto& kv : m.f.tensors) max_span = std::max(max_span, (size_t)kv.second.bytes);
        m.W = m.cx.wrap(m.f.map, m.f.map_bytes, max_span);
        m.base = (const uint8_t*)m.f.map;
        m.dense_bytes = m.f.file_bytes;
        // The resident footprint must fit the GPU working set; otherwise stream.
        const uint64_t kv_bytes = [&] {
            uint64_t b = 0;
            for (int l = 0; l < kLayers; ++l) {
                const Gemma4Layer& ll = m.lay.layers[(size_t)l];
                const uint64_t rows = ll.is_swa ? (uint64_t)kSwaWindow : (uint64_t)m.max_ctx;
                b += 2ull * rows * ll.n_head_kv * ll.head_dim * 2ull;
            }
            return b;
        }();
        const uint64_t need = (uint64_t)m.f.file_bytes + kv_bytes + (32 << 20);
        if (need > m.cx.recommended_working_set()) {
            err = "gemma4: resident footprint does not fit the working set; rerun with --stream";
            std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
            return false;
        }
    }

    m.use_gpu = !opt.cpu_ref;
    if (!m.open_metal(err)) {
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return false;
    }
    if (m.use_gpu && !m.open_gpu(err)) {
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return false;
    }

    m.logits.assign((size_t)kVocab, 0.0f);
    m.hid.assign(32u * kEmb, 0.0f);
    m.attn_out.assign(32u * kEmb, 0.0f);
    m.moe_in.assign(32u * kEmb, 0.0f);
    m.qq.assign(32u * kHeads * 512u, 0.0f);
    m.kk.assign(32u * 8u * 512u, 0.0f);
    m.vv.assign(32u * 8u * 512u, 0.0f);
    m.oo.assign(32u * kHeads * 512u, 0.0f);
    m.rlog.assign(32u * kExperts, 0.0f);
    m.sh_g.assign(32u * kFfnShared, 0.0f);
    m.sh_u.assign(32u * kFfnShared, 0.0f);
    m.sh_h.assign(32u * kFfnShared, 0.0f);
    m.ex_g.assign(kFfnExp, 0.0f);
    m.ex_u.assign(kFfnExp, 0.0f);
    m.ex_h.assign(kFfnExp, 0.0f);
    m.acc.assign(kEmb, 0.0f);
    m.row.assign(8192, 0.0f);
    m.shp.assign(kEmb, 0.0f);
    m.scores.assign((size_t)m.max_ctx, 0.0f);
    size_t max_exp = 0;
    for (int l = 0; l < kLayers; ++l) max_exp = std::max(max_exp, (size_t)m.lay.layers[(size_t)l].slot_bytes);
    m.exp_bytes.assign(max_exp, 0);
    m.gate_w8.assign(32u * kTopK, 0.0f);
    m.gate_id8.assign(32u * kTopK, 0);
    m.exp_counts.assign((size_t)kLayers * kExperts, 0);
    if (!opt.silent) {
        std::fprintf(stderr, "strata-gemma4-metal: %s (30 layers, hidden 2816, 128 experts top-8, %.2f GiB, mode=%s+%s) ready\n",
                     m.cx.device_name().c_str(), m.f.file_bytes / double(1 << 30),
                     m.streamed ? "stream" : "resident", m.use_gpu ? "metal" : "cpu-ref");
    }
    return true;
}

void Gemma4MetalEngine::reset() {
    if (!impl_) return;
    impl_->pos = 0;
    impl_->cur_hid = 0;
}

int Gemma4MetalEngine::pos() const { return impl_ ? impl_->pos : 0; }
int64_t Gemma4MetalEngine::n_vocab() const { return impl_ ? (int64_t)impl_->lay.n_vocab : 0; }
int64_t Gemma4MetalEngine::n_embd() const { return impl_ ? (int64_t)impl_->lay.n_embd : 0; }

StreamStats Gemma4MetalEngine::stream_stats() const {
    StreamStats s;
    if (!impl_) return s;
    const Impl& m = *impl_;
    s.streamed = m.streamed;
    s.using_contig = m.stream.using_contig();
    s.dense_bytes = m.dense_bytes;
    s.arena_bytes = m.stream.arena_used_bytes();
    s.reads = m.stream.reads();
    s.hits = m.stream.hits();
    s.misses = m.stream.misses();
    s.pre_hits = m.stream.pre_hits();
    s.pre_issued = m.stream.pre_issued();
    s.bytes_read = m.stream.bytes_read();
    return s;
}

bool Gemma4MetalEngine::save_expert_profile(const std::string& path, std::string& err) {
    if (!impl_) { err = "engine is not open"; return false; }
    Impl& m = *impl_;
    std::vector<std::pair<uint16_t, uint16_t>> pairs;
    pairs.reserve((size_t)kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) pairs.emplace_back((uint16_t)l, (uint16_t)e);
    std::sort(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) {
        const uint64_t ca = m.exp_counts[(size_t)a.first * kExperts + a.second];
        const uint64_t cb = m.exp_counts[(size_t)b.first * kExperts + b.second];
        if (ca != cb) return ca > cb;
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    return ::strata::metal_gemma4::save_expert_profile(path, pairs, err);
}

// One layer over a micro-chunk of T tokens starting at absolute position p0.
// hidden[0..T) holds the layer inputs on entry and the outputs on return.
bool Gemma4MetalEngine::Impl::layer_forward(float* hidden, int l, int T, int p0,
                                            int32_t* ids8, float* w8, std::string& err) {
    Impl& m = *this;
    const Gemma4Layer& ll = m.lay.layers[(size_t)l];
    const Gemma4Dense& d = ll.dense;
    const int hd = (int)ll.head_dim, hkv = (int)ll.n_head_kv;
    const int gqa = kHeads / hkv;
    const int n_rot = ll.is_swa ? hd : (int)ll.head_dim;  // full: 512, sliding: 256
    const float base = (float)ll.rope_base;
    const float* factors =
        (!ll.is_swa && m.lay.rope_freqs) ? (const float*)(m.base + m.lay.rope_freqs->offset) : nullptr;
    const float* gscale = (const float*)(m.base + d.ffn_gate_inp_scale->offset);
    const float rscale = 1.0f / kEmbScale;

    // Pass 1: attention and the router selects.
    for (int t = 0; t < T; ++t) {
        const float* x = hidden + (size_t)t * kEmb;
        float* xa = m.attn_out.data() + (size_t)t * kEmb;  // borrow as xn buffer
        rms_norm(x, (const float*)m.wptr(d.attn_norm), xa, kEmb);

        float* q = m.qq.data() + (size_t)t * kHeads * 512;
        float* k = m.kk.data() + (size_t)t * 8 * 512;
        float* v = m.vv.data() + (size_t)t * 8 * 512;
        m.matvec(d.attn_q, xa, q);
        // Q reshape [hd, heads]: q head h at q + h*hd; per-head learned norm.
        const float* qn_w = (const float*)m.wptr(d.attn_q_norm);
        for (int h = 0; h < kHeads; ++h) {
            float* qh = q + (size_t)h * hd;
            rms_norm(qh, qn_w, qh, hd);
        }
        m.matvec(d.attn_k, xa, k);
        // Sliding layers project V separately (attn_v.weight); full layers have
        // no attn_v.weight and reuse the raw K projection as V (llama: wv ? mm : Kcur).
        if (d.attn_v != nullptr) m.matvec(d.attn_v, xa, v);
        const float* kn_w = (const float*)m.wptr(d.attn_k_norm);
        for (int h = 0; h < hkv; ++h) {
            float* kh = k + (size_t)h * hd;
            float* vh = v + (size_t)h * hd;
            if (d.attn_v == nullptr) {
                for (int i = 0; i < hd; ++i) vh[i] = kh[i];
            }
            rms_norm(kh, kn_w, kh, hd);
            rms_plain(vh, vh, hd);
        }
        for (int h = 0; h < kHeads; ++h) rope_neox(q + (size_t)h * hd, hd, n_rot, base, p0 + t, factors);
        for (int h = 0; h < hkv; ++h) rope_neox(k + (size_t)h * hd, hd, n_rot, base, p0 + t, factors);

        // KV append (F16), sliding layers through the 1024-row ring.
        const int p = p0 + t;
        uint16_t* K = m.kv_k[(size_t)l].data();
        uint16_t* V = m.kv_v[(size_t)l].data();
        const size_t slot = ll.is_swa ? (size_t)p % kSwaWindow : (size_t)p;
        for (int h = 0; h < hkv; ++h) {
            uint16_t* kr = K + (slot * hkv + h) * hd;
            uint16_t* vr = V + (slot * hkv + h) * hd;
            const float* ks = k + (size_t)h * hd;
            const float* vs = v + (size_t)h * hd;
            for (int i = 0; i < hd; ++i) {
                kr[i] = ref::f32_to_f16(ks[i]);
                vr[i] = ref::f32_to_f16(vs[i]);
            }
        }

        // Causal GQA, scale 1.0: sliding layers see [p-1023, p], full [0, p].
        float* o = m.oo.data() + (size_t)t * kHeads * 512;
        const int klo = ll.is_swa ? std::max(0, p - (kSwaWindow - 1)) : 0;
        for (int h = 0; h < kHeads; ++h) {
            const int kh = h / gqa;
            const float* qh = q + (size_t)h * hd;
            float* oh = o + (size_t)h * hd;
            float mx = -1e30f;
            for (int s = klo; s <= p; ++s) {
                const size_t ss = ll.is_swa ? (size_t)s % kSwaWindow : (size_t)s;
                const uint16_t* kr = K + (ss * hkv + kh) * hd;
                float sc = 0.0f;
                for (int i = 0; i < hd; ++i) sc += qh[i] * ref::f16_to_f32(kr[i]);
                m.scores[(size_t)(s - klo)] = sc;
                mx = std::max(mx, sc);
            }
            double sum = 0.0;
            const int n = p - klo + 1;
            for (int i = 0; i < n; ++i) { m.scores[(size_t)i] = std::exp(m.scores[(size_t)i] - mx); sum += m.scores[(size_t)i]; }
            const float inv = (float)(1.0 / sum);
            for (int i = 0; i < hd; ++i) oh[i] = 0.0f;
            for (int s = klo; s <= p; ++s) {
                const float w = m.scores[(size_t)(s - klo)] * inv;
                const size_t ss = ll.is_swa ? (size_t)s % kSwaWindow : (size_t)s;
                const uint16_t* vr = V + (ss * hkv + kh) * hd;
                for (int i = 0; i < hd; ++i) oh[i] += w * ref::f16_to_f32(vr[i]);
            }
        }
        // O projection over the 16*hd concat.
        for (int h = 0; h < kHeads; ++h)
            for (int i = 0; i < hd; ++i) m.row[(size_t)h * hd + i] = o[(size_t)h * hd + i];
        m.matvec(d.attn_output, m.row.data(), xa);  // reuse xa as o_proj
        float* ao = m.attn_out.data() + (size_t)t * kEmb;
        rms_norm(xa, (const float*)m.wptr(d.post_attention_norm), m.row.data(), kEmb);
        for (int i = 0; i < kEmb; ++i) ao[i] = x[i] + m.row[i];
        float* mi = m.moe_in.data() + (size_t)t * kEmb;
        rms_plain(ao, m.row.data(), kEmb);
        for (int i = 0; i < kEmb; ++i) m.row[i] *= gscale[i] * rscale;
        float* rl = m.rlog.data() + (size_t)t * kExperts;
        m.matvec(d.ffn_gate_inp, m.row.data(), rl);
        // Top-8 of 128, softmax over the selected, renormalized.
        int32_t* top = ids8 + (size_t)t * kTopK;
        float* wgt = w8 + (size_t)t * kTopK;
        for (int j = 0; j < kTopK; ++j) { top[j] = -1; wgt[j] = -1e30f; }
        for (int e = 0; e < kExperts; ++e) {
            int at = 0;
            while (at < kTopK && rl[e] <= wgt[at]) ++at;
            if (at == kTopK) continue;
            for (int j = kTopK - 1; j > at; --j) { wgt[j] = wgt[j - 1]; top[j] = top[j - 1]; }
            wgt[at] = rl[e];
            top[at] = e;
        }
        softmax_inplace(wgt, kTopK);
        rms_norm(ao, (const float*)m.wptr(d.pre_ffw_norm_2), mi, kEmb);
    }
    // Pass 2: shared + routed FFNs.
    for (int t = 0; t < T; ++t) {
        const float* ao = m.attn_out.data() + (size_t)t * kEmb;
        const float* mi = m.moe_in.data() + (size_t)t * kEmb;
        float* hidt = hidden + (size_t)t * kEmb;
        // Shared expert, width 2112: GELU-tanh(gate) * up, then down.
        float* sg = m.sh_g.data() + (size_t)t * kFfnShared;
        float* su = m.sh_u.data() + (size_t)t * kFfnShared;
        float* sh = m.sh_h.data() + (size_t)t * kFfnShared;
        rms_norm(ao, (const float*)m.wptr(d.ffn_norm), m.row.data(), kEmb);
        m.matvec(d.ffn_gate, m.row.data(), sg);
        m.matvec(d.ffn_up, m.row.data(), su);
        for (int i = 0; i < kFfnShared; ++i) sh[i] = gelu_tanh(sg[i]) * su[i];
        m.matvec(d.ffn_down, sh, m.acc.data());
        rms_norm(m.acc.data(), (const float*)m.wptr(d.post_ffw_norm_1), m.row.data(), kEmb);

        // Routed experts over the fused gate/up payload and the down payload.
        const int32_t* top = ids8 + (size_t)t * kTopK;
        const float* wgt = w8 + (size_t)t * kTopK;
        const float* dscale = (const float*)m.wptr(d.ffn_down_exps_scale);
        float* ymoe = m.acc.data();  // reuse after copying shared out
        for (int i = 0; i < kEmb; ++i) m.shp[i] = m.row[i];
        for (int i = 0; i < kEmb; ++i) ymoe[i] = 0.0f;
        const uint8_t* gbase = nullptr;
        const uint8_t* dbase = nullptr;
        uint64_t gstride = 0, dstride = 0;
        if (!m.streamed) {
            gbase = m.base + ll.gate_up->offset;
            dbase = m.base + ll.down->offset;
            gstride = ll.fused_stride;
            dstride = ll.down_stride;
        }
        for (int j = 0; j < kTopK; ++j) {
            const int e = top[j];
            m.exp_counts[(size_t)l * kExperts + e]++;
            const uint8_t* gp;
            const uint8_t* up;
            const uint8_t* dp;
            if (m.streamed) {
                uint8_t* eb = m.exp_bytes.data();
                const uint64_t goff = ll.gate_up->offset + (uint64_t)e * ll.fused_stride;
                const uint64_t doff = ll.down->offset + (uint64_t)e * ll.down_stride;
                if (!m.stream.read(eb, ll.gate_bytes, goff) ||
                    !m.stream.read(eb + ll.gate_bytes, ll.up_bytes, goff + ll.gate_bytes) ||
                    !m.stream.read(eb + ll.gate_bytes + ll.up_bytes, ll.down_stride, doff)) {
                    err = "gemma4: SSD read of layer " + std::to_string(l) + " expert " +
                          std::to_string(e) + " failed";
                    return false;
                }
                gp = eb;
                up = eb + ll.gate_bytes;
                dp = eb + ll.gate_bytes + ll.up_bytes;
            } else {
                gp = gbase + (uint64_t)e * gstride;
                up = gp + ll.gate_bytes;
                dp = dbase + (uint64_t)e * dstride;
            }
            const size_t grb = ref::row_bytes(ll.gate_up->type, kEmb);
            parallel_rows(kFfnExp, [&](int b, int e2) {
                float* tmp = tmp_for(kEmb);
                for (int r = b; r < e2; ++r) {
                    ref::dequant(ll.gate_up->type, gp + (size_t)r * grb, tmp, kEmb);
                    m.ex_g[r] = dot_f32(tmp, mi, kEmb);
                    ref::dequant(ll.gate_up->type, up + (size_t)r * grb, tmp, kEmb);
                    m.ex_u[r] = dot_f32(tmp, mi, kEmb);
                }
            });
            for (int i = 0; i < kFfnExp; ++i) m.ex_h[i] = gelu_tanh(m.ex_g[i]) * m.ex_u[i];
            const size_t drb = ref::row_bytes(ll.down->type, kFfnExp);
            const float w = wgt[j] * dscale[e];
            parallel_rows(kEmb, [&](int b, int e2) {
                float* tmp = tmp_for(kFfnExp);
                for (int o = b; o < e2; ++o) {
                    ref::dequant(ll.down->type, dp + (size_t)o * drb, tmp, kFfnExp);
                    ymoe[o] += w * dot_f32(tmp, m.ex_h.data(), kFfnExp);
                }
            });
        }
        rms_norm(ymoe, (const float*)m.wptr(d.post_ffw_norm_2), ymoe, kEmb);
        const float lscale = *(const float*)m.wptr(d.layer_output_scale);
        for (int i = 0; i < kEmb; ++i) m.row[i] = m.shp[i] + ymoe[i];
        rms_norm(m.row.data(), (const float*)m.wptr(d.post_ffw_norm), m.row.data(), kEmb);
        for (int i = 0; i < kEmb; ++i) hidt[i] = (ao[i] + m.row[i]) * lscale;
    }
    return true;
}

bool Gemma4MetalEngine::forward_chunk(const int32_t* ids, int n_tok, bool need_logits, bool use_q_mm,
                                     const float*& logits_out, std::string& err) {
    logits_out = nullptr;
    if (!impl_) { err = "engine is not open"; return false; }
    Impl& m = *impl_;
    if (n_tok <= 0 || n_tok > 32) { err = "n_tok must be 1..32"; return false; }
    if (m.pos + n_tok > m.max_ctx) { err = "context limit reached"; return false; }
    for (int i = 0; i < n_tok; ++i)
        if (ids[i] < 0 || ids[i] >= kVocab) { err = "token id outside vocabulary"; return false; }
    if (m.use_gpu) return m.fwd_gpu(ids, n_tok, need_logits, use_q_mm, logits_out, err);

    const int mc = m.streamed ? kChunkStream : kChunkResident;
    // Embed the whole call first (token_embd rows, sqrt-scaled).
    const size_t erb = ref::row_bytes(m.lay.token_embd->type, kEmb);
    const uint8_t* emb = m.wptr(m.lay.token_embd);
    for (int i = 0; i < n_tok; ++i) {
        float* h = m.hid.data() + (size_t)i * kEmb;
        ref::dequant(m.lay.token_embd->type, emb + (size_t)ids[i] * erb, h, kEmb);
        for (int j = 0; j < kEmb; ++j) h[j] *= kEmbScale;
    }

    int done = 0;
    std::vector<int32_t> ids8;
    ids8.resize(32u * kTopK);
    while (done < n_tok) {
        const int T = std::min(mc, n_tok - done);
        const int p0 = m.pos + done;
        float* hidden = m.hid.data() + (size_t)done * kEmb;
        for (int l = 0; l < kLayers; ++l) {
            if (!m.layer_forward(hidden, l, T, p0, ids8.data(), m.gate_w8.data(), err)) return false;
            if (m.streamed) {
                // Decode windows (T <= 8): no speculative prefetch on Gemma.
                m.stream.at_layer(l, T, kTopK, ids8.data(), nullptr);
            }
        }
        done += T;
    }
    m.pos += n_tok;

    if (need_logits) {
        const float* h = m.hid.data() + (size_t)(n_tok - 1) * kEmb;
        rms_norm(h, (const float*)m.wptr(m.lay.output_norm), m.row.data(), kEmb);
        m.matvec(m.lay.token_embd, m.row.data(), m.logits.data());
        for (int i = 0; i < kVocab; ++i) m.logits[(size_t)i] = kSoftcap * std::tanh(m.logits[(size_t)i] / kSoftcap);
        logits_out = m.logits.data();
    }
    return true;
}

}  // namespace strata::metal_gemma4
