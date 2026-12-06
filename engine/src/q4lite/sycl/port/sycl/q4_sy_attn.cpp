// src/q4lite/sycl/q4_sy_attn.cpp - SYCL QSA attention + sparse indexer mixer for Qwen4-35B-A3B,
// dispatching to engine/sycl QSA kernels (including Xe2 ESIMD & XMX prompt attention on B70).
#include "../q4_attn.hpp"
#include "../q4_stageprof.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "sycl/ling32_sy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

// State symbols queried by engine/sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp (b60_layout_state.hpp)
namespace strata::kernels {
namespace {
bool g_b60_packed = false;
bool g_b60_actor = false;
}
bool b60_weights_packed() { return g_b60_packed; }
void b60_set_weights_packed(bool v) { g_b60_packed = v; }
bool b60_main_actor() { return g_b60_actor; }
void b60_set_main_actor(bool v) { g_b60_actor = v; }
}  // namespace strata::kernels

namespace strata::ling32::gpu {
int moe_is_xe2(cudaStream_t s);
}

namespace strata::q4lite {

namespace K = strata::kernels;
namespace sy = strata::ling32::gpu::sy;

namespace {

constexpr float kEps = 1e-6f;
constexpr int kTail = 3;

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }
inline void* qptr(cudaStream_t s) { return &strata::sy::queue_of(s); }

float* g_cos = nullptr;
float* g_sin = nullptr;

bool shape_ok(const AttnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.nh != g.n_head || s.nkv != g.n_head_kv || s.hd != g.head_dim || s.n_rot != g.n_rot || s.ixh != g.idx_q_heads || s.ixd != g.idx_key_dim ||
        s.ixb != g.idx_block || s.ix_budget != g.idx_top_k) {
        err = "attn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}

bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

void launch_fill_pos(int32_t* pos, int rows, int per, int pos0, cudaStream_t st) {
    if (rows <= 0) return;
    sy::launch(st, (rows + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < rows) pos[i] = pos0 + i / per;
    });
}

void launch_split_idx(const float* idx, float* qi, float* raw, int N, int qw, int kw, cudaStream_t st) {
    const size_t total = static_cast<size_t>(N) * (qw + kw);
    if (!total) return;
    sy::launch(st, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const size_t t = i / (qw + kw);
        const int c = static_cast<int>(i % (qw + kw));
        const float v = idx[i];
        if (c < qw) qi[t * qw + c] = v;
        else raw[t * kw + (c - qw)] = v;
    });
}

void launch_kv_append_batch(uint16_t* kp, uint16_t* vp, const float* k, const float* v, int N, int pos0, int nkv, int hd, cudaStream_t st) {
    const size_t total = static_cast<size_t>(N) * nkv * hd;
    if (!total) return;
    sy::launch(st, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const size_t t = i / (static_cast<size_t>(nkv) * hd);
        const int r = static_cast<int>(i % (static_cast<size_t>(nkv) * hd));
        const int h = r / hd, d = r % hd;
        const size_t cell = static_cast<size_t>(pos0) + t;
        const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
        kp[row * hd + d] = sy::f2h(k[i]);
        vp[row * hd + d] = sy::f2h(v[i]);
    });
}

void upload_steps(const AttnShape& s, AttnScratch& sc, int N, int pos0, cudaStream_t st) {
    if (N <= 0) return;
    int32_t* steps = sc.steps;
    const int budget = s.ix_budget, ixb = s.ixb;
    sy::launch(st, (N + 127) / 128, 128, 0, [=](sy::Blk b, char*) {
        const int t = b.bid() * b.bdim() + b.tid();
        if (t >= N) return;
        const int n_kv = pos0 + t + 1;
        int32_t* r = steps + static_cast<size_t>(t) * K::kStepCount;
        r[K::kStepPos] = pos0 + t;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / ixb;
        r[K::kStepWidth] = sycl::min(n_kv, budget + n_kv % ixb);
    });
}

K::QsaAttnPools pools_of(const AttnState& st) {
    K::QsaAttnPools p;
    p.k_pool = st.k_pool;
    p.v_pool = st.v_pool;
    p.page_table = st.page_table;
    return p;
}

void indexer_append(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* raw, int N, int p0, const AttnOptions& opt,
                    cudaStream_t stream) {
    const K::QsaShapes q = qshapes(s);
    const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
    void* qs = qptr(stream);
    if (opt.ix_native) {
        K::native_qsa_indexer_append_batch(raw, N, p0, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), qs);
    } else {
        upload_steps(s, sc, N, p0, stream);
        for (int t = 0; t < N; ++t)
            K::indexer_key_append(raw + static_cast<size_t>(t) * s.ixd, sc.steps + static_cast<size_t>(t) * K::kStepCount + K::kStepPos, 0, w.ixk_g, kEps, ib, q, g_cos, g_sin, qs);
    }
}

}  // namespace

size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    const size_t pages = static_cast<size_t>(max_ctx) / 4;
    return 2 * al16(pages * s.nkv * 4 * s.hd * 2) + al16(pages * 4) + al16(static_cast<size_t>(kTail) * s.ixd * 4) +
           al16(static_cast<size_t>(s.ixd) * 4) + al16((pages + 1) * s.ixd * 4) + 16;
}

bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& o) {
    if (!base || max_ctx % 4 != 0 || max_ctx < 8) return false;
    const size_t pages = static_cast<size_t>(max_ctx) / 4;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.max_ctx = max_ctx;
    o.k_pool = reinterpret_cast<uint16_t*>(p); p += al16(pages * s.nkv * 4 * s.hd * 2);
    o.v_pool = reinterpret_cast<uint16_t*>(p); p += al16(pages * s.nkv * 4 * s.hd * 2);
    o.page_table = reinterpret_cast<int32_t*>(p); p += al16(pages * 4);
    o.ix_tail = reinterpret_cast<float*>(p);   p += al16(static_cast<size_t>(kTail) * s.ixd * 4);
    o.ix_dead = reinterpret_cast<float*>(p);   p += al16(static_cast<size_t>(s.ixd) * 4);
    o.ix_pooled = reinterpret_cast<float*>(p); p += al16((pages + 1) * s.ixd * 4);
    o.ix_block_pos = reinterpret_cast<int32_t*>(p);
    std::vector<int32_t> tab(pages);
    for (size_t i = 0; i < pages; ++i) tab[i] = static_cast<int32_t>(i);
    return cudaMemcpy(o.page_table, tab.data(), pages * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream) {
    const size_t pages = static_cast<size_t>(st.max_ctx) / 4;
    cudaMemsetAsync(st.ix_tail, 0, static_cast<size_t>(kTail) * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_dead, 0, static_cast<size_t>(s.ixd) * 4, stream);
    cudaMemsetAsync(st.ix_pooled, 0, (pages + 1) * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_block_pos, 0, 4, stream);
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    const K::QsaShapes q = qshapes(s);
    const int cap = static_cast<int>(K::qsa_selection_width(K::kTopkMaxCells, q));
    const int max_blocks = max_ctx / 4 + 2;
    const size_t attn_scr = static_cast<size_t>(32) * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    return 2 * al16(static_cast<size_t>(max_n) * s.q_width() * 4) + al16(static_cast<size_t>(max_n) * s.kv_width() * 4) +
           al16(static_cast<size_t>(max_n) * s.ixh * s.ixd * 4) + al16(static_cast<size_t>(max_n) * s.ixd * 4) +
           al16(static_cast<size_t>(max_n) * s.nh * 4) + al16(static_cast<size_t>(max_n) * K::kStepCount * 4) +
           al16(static_cast<size_t>(256) * max_blocks * 4) + al16(static_cast<size_t>(max_n) * cap * 4) + al16(attn_scr) + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = static_cast<int>(K::qsa_selection_width(K::kTopkMaxCells, q));
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = 256;
    o.attn_batch = 32;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.q = reinterpret_cast<float*>(p);      p += al16(static_cast<size_t>(max_n) * s.q_width() * 4);
    o.attn = reinterpret_cast<float*>(p);   p += al16(static_cast<size_t>(max_n) * s.q_width() * 4);
    o.k = reinterpret_cast<float*>(p);      p += al16(static_cast<size_t>(max_n) * s.kv_width() * 4);
    o.qi = reinterpret_cast<float*>(p);     p += al16(static_cast<size_t>(max_n) * s.ixh * s.ixd * 4);
    o.raw = reinterpret_cast<float*>(p);    p += al16(static_cast<size_t>(max_n) * s.ixd * 4);
    o.pos = reinterpret_cast<int32_t*>(p);  p += al16(static_cast<size_t>(max_n) * s.nh * 4);
    o.steps = reinterpret_cast<int32_t*>(p); p += al16(static_cast<size_t>(max_n) * K::kStepCount * 4);
    o.sel_scores = reinterpret_cast<float*>(p); p += al16(static_cast<size_t>(256) * o.max_blocks * 4);
    o.sel_ids = reinterpret_cast<int32_t*>(p);  p += al16(static_cast<size_t>(max_n) * o.cap * 4);
    o.attn_scratch = reinterpret_cast<float*>(p);
    return true;
}

void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st) {
    if (n <= 0) return;
    sy::launch(st, (n + 127) / 128, 128, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < n) out[i] = 1.0f + w[i];
    });
}

bool attn_global_init(const AttnShape& s, int max_pos, std::string& err) {
    if (!shape_ok(s, err)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_ROPE_TABLE", "1");
#else
    setenv("STRATA_ROPE_TABLE", "1", 1);
#endif
    if (g_cos) attn_global_release();
    const int pairs = s.n_rot / 2;
    std::vector<float> hc(static_cast<size_t>(max_pos) * pairs), hs(static_cast<size_t>(max_pos) * pairs);
    K::build_rope_table(s.n_rot, K::rope_scaling(), max_pos, hc.data(), hs.data());
    if (cudaMalloc(&g_cos, hc.size() * 4) != cudaSuccess || cudaMalloc(&g_sin, hs.size() * 4) != cudaSuccess) {
        err = "attn_global_init: cudaMalloc failed";
        return false;
    }
    cudaMemcpy(g_cos, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g_sin, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    K::rope_table_set(g_cos, g_sin, max_pos, K::rope_scaling());
    return true;
}

void attn_global_release() {
    if (g_cos) K::rope_table_release(g_cos);
    cudaFree(g_cos);
    cudaFree(g_sin);
    g_cos = g_sin = nullptr;
}

size_t attn_verify_bytes(const AttnShape& s) {
    return al16(static_cast<size_t>(kTail) * s.ixd * 4) + al16(static_cast<size_t>(kAttnVerifyMax) * s.ixd * 4);
}
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& o) {
    if (!base) return false;
    o.tail_save = static_cast<float*>(base);
    o.raw = reinterpret_cast<float*>(static_cast<uint8_t*>(base) + al16(static_cast<size_t>(kTail) * s.ixd * 4));
    o.n = 0;
    return true;
}

bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt, AttnVerifyBuf* vb) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) { err = "attn_run: N out of range of the scratch"; return false; }
    if (pos0 < 0 || pos0 + N > st.max_ctx) { err = "attn_run: context exceeds max_ctx"; return false; }
    if (vb && N > kAttnVerifyMax) { err = "attn_run: a verify window holds at most 16 tokens"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    void* qs = qptr(stream);
    try {
        launch_fill_pos(sc.pos, N * s.nh, s.nh, pos0, stream);
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, N * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, qs);
        launch_fill_pos(sc.pos, N * s.nkv, s.nkv, pos0, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, N * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, qs);
        launch_split_idx(idx_qk, sc.qi, sc.raw, N, qw, s.ixd, stream);
        launch_fill_pos(sc.pos, N * s.ixh, s.ixh, pos0, stream);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, N * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), sc.pos, qs);

        launch_kv_append_batch(st.k_pool, st.v_pool, sc.k, v_proj, N, pos0, s.nkv, s.hd, stream);

        if (vb) {
            cudaMemcpyAsync(vb->tail_save, st.ix_tail, static_cast<size_t>(kTail) * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(vb->raw, sc.raw, static_cast<size_t>(N) * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            vb->n = N;
            vb->pos0 = pos0;
        }
        sp_mark(N, stream, "qsa_norm_rope_kv");
        indexer_append(s, w, st, sc, sc.raw, N, pos0, opt, stream);
        sp_mark(N, stream, "qsa_indexer_append");

        upload_steps(s, sc, N, pos0, stream);
        std::vector<int32_t> nbid(N);
        for (int t = 0; t < N; ++t) nbid[t] = (pos0 + t + 1) / s.ixb;
        for (int t0 = 0; t0 < N; t0 += sc.sel_batch) {
            const int nb = std::min(sc.sel_batch, N - t0);
            const int32_t* steps0 = sc.steps + static_cast<size_t>(t0) * K::kStepCount;
            const int64_t active = static_cast<int64_t>(nbid[t0 + nb - 1]) + 1;
            const float* qi0 = sc.qi + static_cast<size_t>(t0) * qw;
            if (!(opt.score_tc && K::qsa_block_scores_tc(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, qs, active)))
                K::qsa_block_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, qs, active);
            K::qsa_block_topk(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, q, sc.sel_ids + static_cast<size_t>(t0) * sc.cap, qs, active);
        }

        sp_mark(N, stream, "qsa_select_scores_topk");
        const K::QsaAttnPools pools = pools_of(st);
        // The port keeps FP16 KV pools, which the int8 ESIMD prompt attention refuses; the XMX kernel takes them. It is off by default in
        // the shared kernel file (slower than its fallback on other parts), so on Xe2 turn it on here unless the owner set the variable:
        // STRATA_Q4_PROMPT_XMX=0 restores the old fallback, STRATA_PROMPT_ATTN_XMX=32 picks 32-cell chunks.
        {
            static const bool once = [stream] {
                const char* off = std::getenv("STRATA_Q4_PROMPT_XMX");
                if (std::getenv("STRATA_PROMPT_ATTN_XMX") == nullptr && !(off && off[0] == '0') && strata::ling32::gpu::moe_is_xe2(stream) != 0) {
#ifdef _WIN32
                    _putenv_s("STRATA_PROMPT_ATTN_XMX", "1");
#else
                    setenv("STRATA_PROMPT_ATTN_XMX", "1", 0);
#endif
                }
                return true;
            }();
            (void) once;
        }
        bool done = false;
        if (opt.prompt_tc && N >= 8)
            done = K::qsa_prompt_attn_batch(sc.q, pools, sc.sel_ids, sc.steps, sc.cap, q, sc.attn, N, qs);
        if (!done) {
            for (int t0 = 0; t0 < N; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, N - t0);
                K::qsa_decode_attn_batch(sc.q + static_cast<size_t>(t0) * s.q_width(), pools, sc.sel_ids + static_cast<size_t>(t0) * sc.cap,
                                         sc.steps + static_cast<size_t>(t0) * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                         sc.attn + static_cast<size_t>(t0) * s.q_width(), nb, qs);
            }
        }

        sp_mark(N, stream, "qsa_attention");
        K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, qs);
        sp_mark(N, stream, "qsa_gate_apply");
    } catch (const std::exception& e) {
        err = std::string("attn_run: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_run");
}

bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err,
                   const AttnOptions& opt) {
    if (n_keep < 0 || n_keep > vb.n) { err = "attn_rollback: n_keep out of range"; return false; }
    try {
        cudaMemcpyAsync(st.ix_tail, vb.tail_save, static_cast<size_t>(kTail) * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        if (n_keep > 0) indexer_append(s, w, st, sc, vb.raw, n_keep, vb.pos0, opt, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_rollback: ") + e.what();
        return false;
    }
    vb.n = 0;
    return launch_ok(err, "attn_rollback");
}

}  // namespace strata::q4lite
