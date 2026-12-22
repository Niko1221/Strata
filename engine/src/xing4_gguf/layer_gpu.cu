#include "strata/xing4_gguf/layer_gpu.hpp"

#include "strata/xing4_gguf/attention.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "strata/xing4_gguf/ihc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

struct StageAcc {
    double attn = 0.0;
    double ffn = 0.0;
    double tail = 0.0;
    double pre = 0.0, proj = 0.0, absorb = 0.0, attn_core = 0.0, out = 0.0;   // level 2: inside the attention half
    double ffn_hc = 0.0, moe = 0.0;                                          // level 2: inside the ffn half
    double moe_host = 0.0;                                                   // level 2: the same call's host time
    long long layers = 0;
};

std::mutex g_stage_mu;
StageAcc g_stage_acc;

bool stage_prof_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_STAGE_PROFILE");
        return e != nullptr && *e != 0 && *e != '0';
    }();
    return v;
}

/// STRATA_XING4_STAGE_PROFILE=2: also time the attention half's steps (pre/norm, projections, absorb, the latent
/// attention, and the output projection with the hyper-connection post).  Level 1 keeps the attn/ffn/tail split.
bool stage_prof_fine() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_STAGE_PROFILE");
        return e == nullptr ? 0 : std::atoi(e);
    }();
    return v >= 2;
}

using xing4_0::MatIn;
using xing4_0::mat_staged;
using xing4_0::mla_absorb;
using xing4_0::mla_absorb_scratch_bytes;
using xing4_0::mla_attention;
using xing4_0::mla_attention_scratch_bytes;
using xing4_0::mla_project;
using xing4_0::mla_project_scratch_bytes;
using xing4_0::MlaProjected;
using xing4_0::own::act_size;

std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

/// XING4_DEBUG_LAYER=<dir>: the router's chosen experts and weights, one pair per (token, rank).
void debug_dump_i32(const char* dir, const char* tag, int il, int nt, const int32_t* src, std::size_t n, void* stream) {
    if (dir == nullptr || il < 0) return;
    std::vector<int32_t> host(n);
    if (cudaMemcpyAsync(host.data(), src, n * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess)
        return;
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    char name[256];
    std::snprintf(name, sizeof(name), "%s/%s_%02d_nt%d.bin", dir, tag, il, nt);
    if (FILE* f = std::fopen(name, "wb"); f != nullptr) {
        std::fwrite(host.data(), sizeof(int32_t), host.size(), f);
        std::fclose(f);
    }
}

/// XING4_DEBUG_LAYER=<dir>: write an intermediate [rows, width] block, named by hook, block and token count.
void debug_dump(const char* dir, const char* tag, int il, int nt, const float* src, std::size_t n, void* stream) {
    if (dir == nullptr || il < 0) return;
    std::vector<float> host(n);
    if (cudaMemcpyAsync(host.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess)
        return;
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    char name[256];
    std::snprintf(name, sizeof(name), "%s/%s_%02d_nt%d.bin", dir, tag, il, nt);
    if (FILE* f = std::fopen(name, "wb"); f != nullptr) {
        std::fwrite(host.data(), sizeof(float), host.size(), f);
        std::fclose(f);
    }
}

/// STRATA_XING4_MLA_PRE=1: prompt attention in the unabsorbed form - expand the latent cache to per-head
/// k_nope / v and score 192 + 128 per pair instead of the absorbed 576 + 512. Decode and non-dense visibility
/// keep the absorbed path. STRATA_XING4_MLA_PRE_MIN_TOK is the shortest prompt that takes it (default 32).
bool mla_pre_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_MLA_PRE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

int mla_pre_min_tok() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_MLA_PRE_MIN_TOK");
        return e != nullptr ? std::atoi(e) : 32;
    }();
    return v;
}

struct Layout {
    std::size_t hc_scratch = 0, mixes = 0, pre = 0, post = 0, comb = 0, collapsed = 0, y = 0, tmp_streams = 0;
    std::size_t proj = 0, absorb = 0, absorbed = 0, attn = 0, kqv = 0, q8_kqv = 0;
    std::size_t ffn_scratch = 0, total = 0;
};

Layout layout_of(const LayerGpuShape& s) {
    Layout l;
    std::size_t off = 0;
    auto bytes = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n; return at; };
    auto floats = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n * sizeof(float); return at; };
    const std::size_t n = (std::size_t) s.n_tok;
    const std::size_t d = (std::size_t) s.n_embd;
    const std::size_t h = (std::size_t) s.hc;
    const int qk = s.qk_nope + s.qk_rope;
    // hc_pre and the FFN run one after another, so one region sized for the larger of the two keeps the
    // per-chunk footprint down without changing any arithmetic. The projection scratch must stay separate:
    // `q8_cur` (the quantized projection input) lives at the start of the hc scratch, and a projection output
    // written over it corrupts the remaining matmuls in the same `mla_project` call.
    const std::size_t hc_bytes = hc_scratch_bytes((int) (h * d), s.n_tok);
    const std::size_t proj_bytes = mla_project_scratch_bytes(s.n_embd, s.q_lora, s.kv_lora, qk, s.qk_rope,
                                                               s.n_head, s.n_tok);
    const std::size_t ffn_bytes = s.n_expert == 0
                                      ? dense_mlp_scratch_bytes(s.n_tok, s.n_embd, s.n_ff)
                                      : standard_moe_scratch_bytes(s.n_tok, s.n_embd, s.n_ff, s.n_expert, s.top_k,
                                                                   s.n_shared_ff);
    l.hc_scratch = bytes(std::max(hc_bytes, ffn_bytes));
    l.mixes = floats(n * (2 * h + h * h));
    l.pre = floats(n * h);
    l.post = floats(n * h);
    l.comb = floats(n * h * h);
    l.collapsed = floats(n * d);
    l.y = floats(n * d);
    l.tmp_streams = floats(n * h * d);
    l.proj = bytes(proj_bytes);
    if (!s.mla_prefill_unabsorbed) {
        l.absorb = bytes(mla_absorb_scratch_bytes(s.qk_nope, s.n_tok, s.n_head));
        l.absorbed = floats((std::size_t) s.kv_lora * n * (std::size_t) s.n_head);
    }
    // The attention launch picks its split count from the RESERVED stride (mla_attention's kv_stride), so the
    // grid does not move as a sequence grows.  Size the split buffers from the same number: with the live
    // length here, a call whose reserve is longer than its prompt sizes split=1 (no part/pmd reserved) and
    // then writes part/pmd past this scratch.
    const int n_kv = s.kv_stride > 0 ? s.kv_stride : (s.n_kv > 0 ? s.n_kv : s.n_tok);
    if (!s.mla_prefill_unabsorbed)
        l.attn = bytes(mla_attention_scratch_bytes(s.kv_lora, s.v_head, s.n_head, s.n_tok, n_kv));
    l.kqv = floats((std::size_t) s.v_head * (std::size_t) s.n_head * n);
    l.q8_kqv = bytes(act_size(s.v_head * s.n_head, s.n_tok));
    l.ffn_scratch = l.hc_scratch;
    l.total = align16(off);
    return l;
}

bool valid_shape(const LayerGpuShape& s) {
    return s.n_tok > 0 && s.n_embd > 0 && s.hc > 0 && s.n_head > 0 && s.q_lora > 0 && s.kv_lora > 0 &&
           s.qk_nope > 0 && s.qk_rope > 0 && s.v_head > 0 && s.n_ff > 0 &&
           (s.n_expert == 0 || (s.n_expert > 0 && s.top_k > 0 && s.top_k <= s.n_expert));
}

}  // namespace

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
/// One captured attention half.  Every pointer and scalar the kernels baked in is in the key: a new cache, a
/// different scratch or stream, or another token count has to be captured again rather than replayed wrong.
struct LayerGpuGraphs {
    struct Slot {
        cudaGraphExec_t exec = nullptr;
        const void* qa = nullptr;
        const float* cur = nullptr;
        const void* cmpr = nullptr;
        const void* pe = nullptr;
        const int32_t* pos = nullptr;
        const int32_t* kvpos = nullptr;
        const int32_t* nkv = nullptr;
        void* scratch = nullptr;
        void* stream = nullptr;
        int kv_format = 0;
        int n_tok = 0;
    };
    std::vector<Slot> slots;
    bool disabled = false;
};
#else
struct LayerGpuGraphs {
    bool disabled = true;
};
#endif

LayerGpuGraphs* layer_gpu_graphs_new() {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return nullptr;
#else
    try {
        return new LayerGpuGraphs();
    } catch (...) {
        return nullptr;
    }
#endif
}

void layer_gpu_graphs_free(LayerGpuGraphs* graphs) {
    if (graphs == nullptr) return;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    for (auto& s : graphs->slots)
        if (s.exec != nullptr) cudaGraphExecDestroy(s.exec);
#endif
    delete graphs;
}

std::size_t layer_gpu_scratch_bytes(const LayerGpuShape& shape) {
    if (!valid_shape(shape)) return 0;
    return layout_of(shape).total;
}

bool layer_forward(const float* streams, const int32_t* positions, const int32_t* kv_pos, const void* kv_cmpr,
                   const void* k_pe, int kv_format, int n_kv, int kv_stride, const LayerGpuWeights& w,
                   const LayerGpuShape& s, float* out_streams, int32_t* ids, float* topk_weights, void* scratch,
                   void* stream, xing4_0::MatCtx* mc, bool kv_pos_dense, const int32_t* d_n_kv,
                   LayerGpuGraphs* graphs) {
    if (!valid_shape(s) || streams == nullptr || positions == nullptr || kv_pos == nullptr ||
        (kv_cmpr == nullptr) != (k_pe == nullptr) || out_streams == nullptr || scratch == nullptr ||
        stream == nullptr ||
        w.attn_hc_fn == nullptr || w.attn_hc_base == nullptr || w.attn_hc_scale == nullptr || w.attn_norm == nullptr ||
        w.q_a_weight == nullptr || w.q_a_norm == nullptr || w.q_b_weight == nullptr || w.kv_a_weight == nullptr ||
        w.kv_a_norm == nullptr || w.k_b_weight == nullptr || w.v_b_weight == nullptr || w.o_weight == nullptr ||
        w.ffn_hc_fn == nullptr || w.ffn_hc_base == nullptr || w.ffn_hc_scale == nullptr || w.ffn_norm == nullptr)
        return false;
    if (s.n_expert > 0 && (ids == nullptr || topk_weights == nullptr || w.moe.router == nullptr ||
                           w.moe.expert_gate == nullptr || w.moe.expert_up == nullptr || w.moe.expert_down == nullptr))
        return false;
    if (s.n_expert == 0 && (w.dense_gate == nullptr || w.dense_up == nullptr || w.dense_down == nullptr))
        return false;
    if (!xing4_0::own::mmvq_supported(w.o_type)) return false;

    const Layout l = layout_of(s);
    // The quantized projection input (`q8_cur`) lives at the start of the hc scratch. If the projection scratch
    // ever aliases it again the projection overwrites its own input and the layer returns plausible-looking
    // garbage; refuse the shape instead of corrupting silently.
    const std::size_t q8_cur_need = act_size(s.n_embd, s.n_tok);
    if (l.proj < l.hc_scratch + q8_cur_need && l.hc_scratch < l.proj + mla_project_scratch_bytes(
            s.n_embd, s.q_lora, s.kv_lora, s.qk_nope + s.qk_rope, s.qk_rope, s.n_head, s.n_tok))
        return false;
    // The absorbed query and the attention head output are indexed by n_head, not by the hyper-connection
    // stream count. Refuse a layout that would let the attention latent or the Q8 image overlap either one.
    const std::size_t absorbed_need = (std::size_t) s.kv_lora * s.n_head * s.n_tok * sizeof(float);
    const std::size_t kqv_need = (std::size_t) s.v_head * s.n_head * s.n_tok * sizeof(float);
    if ((!s.mla_prefill_unabsorbed && l.absorbed + absorbed_need > l.attn) || l.kqv + kqv_need > l.q8_kqv)
        return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // A captured graph is not a place for event records or a blocking debug copy: those two switches keep the
    // eager path, and the graph path is advertised as throughput-only.
    const bool sp = graphs == nullptr && stage_prof_on();
    const bool spf = sp && stage_prof_fine();
    cudaEvent_t sev[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t sfine[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    if (sp) {
        for (int i = 0; i < 4; ++i) cudaEventCreate(&sev[i]);
        cudaEventRecord(sev[0], static_cast<cudaStream_t>(stream));
        if (spf) {
            for (int i = 0; i < 8; ++i) cudaEventCreate(&sfine[i]);
            cudaEventRecord(sfine[0], static_cast<cudaStream_t>(stream));
        }
    }
#endif
    char* base = static_cast<char*>(scratch);
    auto p = [&](std::size_t off) { return base + off; };
    auto f = [&](std::size_t off) { return reinterpret_cast<float*>(base + off); };
    const int n = s.n_tok, hc = s.hc, d = s.n_embd;
    double tmoe_host = 0.0;                       // host wall time of the routed-expert call, for the fine profile
    float* pre = f(l.pre);
    float* post = f(l.post);
    float* comb = f(l.comb);
    float* mixes = f(l.mixes);
    float* collapsed = f(l.collapsed);
    float* y = f(l.y);
    float* tmp = f(l.tmp_streams);

    const char* debug_dir = graphs == nullptr ? std::getenv("XING4_DEBUG_LAYER") : nullptr;
    bool attn_done = false;
    bool capture_now = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    auto graph_launch = [&](cudaGraphExec_t ex) {
        return cudaGraphLaunch(ex, static_cast<cudaStream_t>(stream)) == cudaSuccess;
    };
    auto finish_capture = [&]() -> bool {
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &g);
        cudaGraphExec_t ex = nullptr;
        if (e == cudaSuccess && g != nullptr) e = cudaGraphInstantiate(&ex, g, 0ULL);
        if (g != nullptr) cudaGraphDestroy(g);
        if (e != cudaSuccess || ex == nullptr) {
            if (ex != nullptr) cudaGraphExecDestroy(ex);
            (void) cudaGetLastError();
            if (graphs != nullptr) graphs->disabled = true;
            return false;
        }
        auto& slot = graphs->slots[(std::size_t) s.layer_index];
        if (slot.exec != nullptr) cudaGraphExecDestroy(slot.exec);
        slot.exec = ex;
        slot.qa = w.q_a_weight;
        slot.cur = streams;
        slot.cmpr = kv_cmpr;
        slot.pe = k_pe;
        slot.pos = positions;
        slot.kvpos = kv_pos;
        slot.nkv = d_n_kv;
        slot.scratch = scratch;
        slot.stream = stream;
        slot.kv_format = kv_format;
        slot.n_tok = n;
        if (!graph_launch(ex)) {
            (void) cudaGetLastError();
            graphs->disabled = true;
            return false;
        }
        return true;
    };
#endif
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (graphs != nullptr && !graphs->disabled && d_n_kv != nullptr && n == 1 && mc == nullptr &&
        kv_cmpr != nullptr && k_pe != nullptr) {
        if (graphs->slots.size() <= (std::size_t) s.layer_index)
            graphs->slots.resize((std::size_t) s.layer_index + 1);
        auto& slot = graphs->slots[(std::size_t) s.layer_index];
        const bool same = slot.exec != nullptr && slot.qa == w.q_a_weight && slot.cur == streams &&
                          slot.cmpr == kv_cmpr && slot.pe == k_pe && slot.pos == positions &&
                          slot.kvpos == kv_pos && slot.nkv == d_n_kv && slot.scratch == scratch &&
                          slot.stream == stream && slot.kv_format == kv_format && slot.n_tok == n;
        if (same) {
            if (graph_launch(slot.exec))
                attn_done = true;
            else {
                (void) cudaGetLastError();
                graphs->disabled = true;
            }
        } else {
            capture_now = true;
        }
    }
#endif
    while (!attn_done) {
        const bool capturing = capture_now;
        capture_now = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (capturing && cudaStreamBeginCapture(static_cast<cudaStream_t>(stream),
                                                cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            if (graphs != nullptr) graphs->disabled = true;
            continue;   // the eager pass below
        }
#endif
    hc_pre_streams(streams, w.attn_hc_fn, w.attn_hc_fn_type, w.attn_hc_scale, w.attn_hc_base, d, hc, n,
                   2 * hc + hc * hc, s.rms_eps, s.sinkhorn_iters, s.hc_eps, s.clamp_min, s.clamp_max,
                   p(l.hc_scratch), mixes, pre, post, comb, collapsed, stream, mc);
    xing4_0::own::rms_norm_weighted_wide(collapsed, w.attn_norm, n, d, s.rms_eps, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[1], static_cast<cudaStream_t>(stream));
#endif
    debug_dump(debug_dir, "attn_in", s.layer_index, n, collapsed, (std::size_t) n * d, stream);

    const std::size_t q8_cur_bytes = act_size(d, n);
    void* q8_cur = p(l.hc_scratch);  // the hc scratch is dead after the norm; keep one allocation per half
    xing4_0::own::quantize_act(collapsed, q8_cur, d, n, stream);
    const MatIn cur_in = mat_staged(mc, collapsed, q8_cur, d, n, stream);
    MlaProjected pj{};
    mla_project(collapsed, w.q_a_weight, w.q_a_type, w.q_a_norm, w.q_b_weight, w.q_b_type, w.kv_a_weight,
                w.kv_a_type, w.kv_a_norm, d, s.q_lora, s.kv_lora, s.qk_nope + s.qk_rope, s.qk_rope, s.n_head, n,
                positions, s.rms_eps, s.rope_base, p(l.proj), pj, cur_in, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[2], static_cast<cudaStream_t>(stream));
#endif
    const bool pre_attn = mla_pre_on() && n >= mla_pre_min_tok() && kv_pos_dense && kv_cmpr != nullptr &&
                          k_pe != nullptr && mc != nullptr && s.qk_nope == 128 && s.qk_rope == 64 &&
                          s.v_head == 128 && s.n_head % 8 == 0;
    if (s.mla_prefill_unabsorbed && !pre_attn)
        throw std::runtime_error("xing4 layer_forward: strict unabsorbed attention is not usable for this shape");
    if (!pre_attn)
        mla_absorb(pj.q, w.k_b_weight, w.k_b_type, s.qk_nope + s.qk_rope, s.qk_nope, s.kv_lora, s.n_head, n,
                   f(l.absorbed), p(l.absorb), stream, nullptr, mc);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[3], static_cast<cudaStream_t>(stream));
#endif
    // A layer that owns its KV projection has to land it in the cache before attention reads the cache:
    // without a cache the projection of THIS chunk is the whole visible prefix.
    const void* use_cmpr = pj.kv_cmpr;
    const void* use_pe = pj.k_pe;
    int use_n_kv = n;
    if (kv_cmpr != nullptr && k_pe != nullptr) {
        std::string err;
        // The first token's absolute position is this chunk's start slot; `kv_pos` stays the per-slot
        // position array attention masks with (it is [n_kv], not just this chunk).
        if (!xing4_0::kv_cache_append_rows(const_cast<void*>(kv_cmpr), const_cast<void*>(k_pe), kv_format,
                                             s.kv_lora, s.qk_rope, positions, 0, pj.kv_cmpr, pj.k_pe, n, err, stream))
            throw std::runtime_error("xing4 layer_forward: " + err);
        use_cmpr = kv_cmpr;
        use_pe = k_pe;
        use_n_kv = n_kv;
    }
    const float kq = s.kq_scale > 0.0f ? s.kq_scale : 1.0f / std::sqrt((float) (s.qk_nope + s.qk_rope));
    bool pre_done = false;
    if (pre_attn)
        pre_done = mla_prefill_attention(use_cmpr, use_pe, kv_format, w.k_b_weight, w.k_b_type, w.v_b_weight,
                                         w.v_b_type, s.kv_lora, s.qk_rope, s.qk_nope, s.v_head, s.n_head, n,
                                         use_n_kv, pj.q, pj.q_pe, kq, f(l.kqv), stream, mc);
    if (!pre_done) {
        if (s.mla_prefill_unabsorbed)
            throw std::runtime_error("xing4 layer_forward: strict unabsorbed attention failed; absorbed scratch "
                                     "was not reserved");
        if (pre_attn)
            mla_absorb(pj.q, w.k_b_weight, w.k_b_type, s.qk_nope + s.qk_rope, s.qk_nope, s.kv_lora, s.n_head, n,
                       f(l.absorbed), p(l.absorb), stream, nullptr, mc);
        mla_attention(f(l.absorbed), pj.q_pe, use_cmpr, use_pe, kv_format, nullptr, w.v_b_weight, w.v_b_type,
                      s.kv_lora, s.qk_rope, s.v_head, s.n_head, n, use_n_kv, positions, kv_pos, 0, kq, f(l.kqv),
                      p(l.attn), stream, s.kv_stride, d_n_kv, nullptr, 0, 0, nullptr, kv_pos_dense);
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[4], static_cast<cudaStream_t>(stream));
#endif
    xing4_0::own::quantize_act(f(l.kqv), p(l.q8_kqv), s.v_head * s.n_head, n, stream);
    const MatIn o_in = mat_staged(mc, f(l.kqv), p(l.q8_kqv), s.v_head * s.n_head, n, stream, kSiteWO);
    mat_apply(o_in, w.o_type, w.o_weight, y, s.v_head * s.n_head, d, n, stream, kSiteWO);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[5], static_cast<cudaStream_t>(stream));
#endif
    debug_dump(debug_dir, "attn_out", s.layer_index, n, y, (std::size_t) n * d, stream);
    hc_post_streams(post, comb, y, streams, hc, d, n, tmp, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (capturing && !finish_capture())
            continue;   // the kernels above were recorded, not run: give the eager pass its turn
#endif
        attn_done = true;
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (sp) cudaEventRecord(sev[1], static_cast<cudaStream_t>(stream));
#endif

    hc_pre_streams(tmp, w.ffn_hc_fn, w.ffn_hc_fn_type, w.ffn_hc_scale, w.ffn_hc_base, d, hc, n, 2 * hc + hc * hc,
                   s.rms_eps, s.sinkhorn_iters, s.hc_eps, s.clamp_min, s.clamp_max,
                   p(l.hc_scratch), mixes, pre, post, comb, collapsed, stream, mc);
    xing4_0::own::rms_norm_weighted_wide(collapsed, w.ffn_norm, n, d, s.rms_eps, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[6], static_cast<cudaStream_t>(stream));
#endif
    debug_dump(debug_dir, "ffn_in", s.layer_index, n, collapsed, (std::size_t) n * d, stream);
    if (s.n_expert == 0) {
        dense_mlp(collapsed, w.dense_gate, w.dense_type, w.dense_up, w.dense_type, w.dense_down, w.dense_type, n,
                  d, s.n_ff, y, p(l.ffn_scratch), stream);
    } else {
        standard_moe_debug(debug_dir == nullptr ? nullptr : std::getenv("XING4_DEBUG_MOE"), s.layer_index);
        const auto t_moe_host = std::chrono::steady_clock::now();
        standard_moe(collapsed, w.moe, n, d, s.n_ff, s.n_expert, s.top_k, s.n_shared_ff, s.routed_scale, ids,
                     topk_weights, y, p(l.ffn_scratch), stream, s.moe_stage);
        tmoe_host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_moe_host).count();
        debug_dump_i32(debug_dir, "moe_ids", s.layer_index, n, ids, (std::size_t) n * s.top_k, stream);
        debug_dump(debug_dir, "moe_w", s.layer_index, n, topk_weights, (std::size_t) n * s.top_k, stream);
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (spf) cudaEventRecord(sfine[7], static_cast<cudaStream_t>(stream));
#endif
    debug_dump(debug_dir, "ffn_out", s.layer_index, n, y, (std::size_t) n * d, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (sp) cudaEventRecord(sev[2], static_cast<cudaStream_t>(stream));
#endif
    hc_post_streams(post, comb, y, tmp, hc, d, n, out_streams, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (sp) {
        cudaEventRecord(sev[3], static_cast<cudaStream_t>(stream));
        cudaEventSynchronize(sev[3]);
        float at = 0.f, ff = 0.f, tl = 0.f;
        cudaEventElapsedTime(&at, sev[0], sev[1]);
        cudaEventElapsedTime(&ff, sev[1], sev[2]);
        cudaEventElapsedTime(&tl, sev[2], sev[3]);
        float tpre = 0.f, tproj = 0.f, tabs = 0.f, tcore = 0.f, tout = 0.f;
        float tfhc = 0.f, tmoe = 0.f;
        if (spf) {
            cudaEventSynchronize(sfine[5]);
            cudaEventElapsedTime(&tpre, sfine[0], sfine[1]);
            cudaEventElapsedTime(&tproj, sfine[1], sfine[2]);
            cudaEventElapsedTime(&tabs, sfine[2], sfine[3]);
            cudaEventElapsedTime(&tcore, sfine[3], sfine[4]);
            cudaEventElapsedTime(&tout, sfine[4], sfine[5]);
            cudaEventSynchronize(sfine[7]);
            cudaEventElapsedTime(&tfhc, sev[1], sfine[6]);
            cudaEventElapsedTime(&tmoe, sfine[6], sfine[7]);
        }
        {
            std::lock_guard<std::mutex> lk(g_stage_mu);
            g_stage_acc.attn += at;
            g_stage_acc.ffn += ff;
            g_stage_acc.tail += tl;
            g_stage_acc.pre += tpre;
            g_stage_acc.proj += tproj;
            g_stage_acc.absorb += tabs;
            g_stage_acc.attn_core += tcore;
            g_stage_acc.out += tout;
            g_stage_acc.ffn_hc += tfhc;
            g_stage_acc.moe += tmoe;
            g_stage_acc.moe_host += tmoe_host;
            ++g_stage_acc.layers;
        }
        for (int i = 0; i < 4; ++i) cudaEventDestroy(sev[i]);
        for (int i = 0; i < 8; ++i)
            if (sfine[i] != nullptr) cudaEventDestroy(sfine[i]);
    }
#endif
    return cudaGetLastError() == cudaSuccess;
}

void layer_stage_dump() {
    if (!stage_prof_on()) return;
    StageAcc a;
    {
        std::lock_guard<std::mutex> lk(g_stage_mu);
        a = g_stage_acc;
        g_stage_acc = StageAcc{};
    }
    if (a.layers == 0) return;
    std::fprintf(stderr,
                 "xing4_0 layer stage: %lld layers, attn %.1f ms (%.2f/layer), ffn %.1f ms (%.2f/layer), "
                 "tail %.1f ms (%.2f/layer)\n",
                 a.layers, a.attn, a.attn / static_cast<double>(a.layers), a.ffn,
                 a.ffn / static_cast<double>(a.layers), a.tail, a.tail / static_cast<double>(a.layers));
    if (stage_prof_fine())
        std::fprintf(stderr,
                     "xing4_0 attn fine: pre %.1f ms, project %.1f ms, absorb %.1f ms, latent-attn %.1f ms, "
                     "out+hc %.1f ms\n",
                     a.pre, a.proj, a.absorb, a.attn_core, a.out);
    if (stage_prof_fine())
        std::fprintf(stderr, "xing4_0 ffn fine: hc+norm %.1f ms, experts %.1f ms (host %.1f ms)\n", a.ffn_hc,
                     a.moe, a.moe_host);
}

}  // namespace strata::xing4_0
