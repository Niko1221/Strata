// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"

#include "q4_glue.hpp"
#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_loop.hpp"
#include "q4_mixers.hpp"
#include "q4_moe.hpp"
#include "q4_stageprof.hpp"
#include "q4_vision.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), (n ? n : 1) * sizeof(T)), what, err);
}

struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
};

void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx,
                const void* d_act_in, bool act_q8, float* d_gu, void* d_act_mid, float* d_ye, cudaStream_t s) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;
    if (!act_q8 && use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_in),
                               0.0f, false, d_gu, d_ye, ms.ctr, m.d_slab_ptrs, s);
    } else if (!act_q8 && grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_in), d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_mid, false, s, m.d_slab_ptrs);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_mid), d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_in, act_q8, d_gu, s, m.d_slab_ptrs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_mid, act_q8, s, m.d_slab_ptrs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_mid, act_q8, d_ye, s, m.d_slab_ptrs);
    }
}

}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr;
    std::unique_ptr<Mixers> mix;
    strata::kernels::PleTable* ple = nullptr;
    const LoopAdapter* loop = nullptr;

    PleHash hash;
    int32_t ple_ctx[2] = {};
    int32_t ple_ctx_save[2] = {};
    bool after_think = false;
    bool after_think_save = false;
    bool verify_pending = false;
    int pos_save = 0;
    std::vector<int> ids_verify;

    // Device buffers
    int* d_ids = nullptr;
    int* d_top1 = nullptr;
    int* ridx = nullptr;
    int32_t* d_mrope = nullptr;

    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr;
    float *gu = nullptr, *act = nullptr, *ye = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr;
    float *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_hist_save = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;
    L::Q8Blk *q8_hd = nullptr, *q8_moe = nullptr;

    // Loop buffers (allocated only when loop_passes >= 2)
    float *loop_entry12 = nullptr, *loop_exit = nullptr, *loop_mixed = nullptr;
    float *loop_rmix = nullptr, *loop_rlora = nullptr, *loop_dy = nullptr, *d_loop_omega = nullptr;
    float* loop_omega_pinned = nullptr;
    bool loop_bypass = false;

    // Optional DFlash2 block-input tap capture
    int tap_slot[64] = {};
    int n_taps = 0;
    float* d_taps = nullptr;

    // Pinned host staging for zero-sync async PLE H2D
    float* ple_pinned = nullptr;
    std::vector<uint32_t> ple_rows;

    MoeScratch moe;
    bool has_ple = false;
    int V = 0;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err, const LoopAdapter* loop) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    if (!loop || !loop->loaded()) opt.loop_passes = 0;
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    L::g_tc_min_n = opt.moe_tc_min_n;
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    I.loop = (opt.loop_passes >= 2) ? loop : nullptr;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;

    const size_t M = static_cast<size_t>(opt.max_tokens), D = c.D, HD = c.hcD();
    const size_t max_q8_cols = std::max({HD, D, static_cast<size_t>(c.ple_dim)});
    bool ok =
        dalloc(&I.d_ids, M, "ids", err) &&
        dalloc(&I.d_top1, M, "top1", err) &&
        dalloc(&I.h, M * HD, "h", err) &&
        dalloc(&I.hn, M * HD, "hn", err) &&
        dalloc(&I.u, M * HD, "u", err) &&
        dalloc(&I.x, M * D, "x", err) &&
        dalloc(&I.y, M * D, "y", err) &&
        dalloc(&I.t, M * c.hc_rank, "t", err) &&
        dalloc(&I.raw, M * c.hc, "raw", err) &&
        dalloc(&I.xr, M * D, "xr", err) &&
        dalloc(&I.rlog, M * c.n_exp, "rlog", err) &&
        dalloc(&I.rw, M * c.top_k, "rw", err) &&
        dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
        dalloc(&I.sh_g, M * c.I_shared, "sh_g", err) &&
        dalloc(&I.sh_u, M * c.I_shared, "sh_u", err) &&
        dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) &&
        dalloc(&I.sh_y, M * D, "sh_y", err) &&
        dalloc(&I.sg, M, "sg", err) &&
        dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) &&
        dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) &&
        dalloc(&I.ye, M * c.top_k * D, "ye", err) &&
        dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) &&
        dalloc(&I.xlast, static_cast<size_t>(opt.logits_rows) * D, "xlast", err) &&
        dalloc(&I.rot, M * HD, "rot", err) &&
        dalloc(&I.trot, M * c.hc_rank, "trot", err) &&
        dalloc(&I.shr, M * c.I_shared, "shr", err) &&
        dalloc(&I.q8_hd, M * (max_q8_cols / 64), "q8_hd", err) &&
        dalloc(&I.q8_moe, M * c.top_k * (c.I_moe / 64), "q8_moe", err);
    if (!ok) return false;

    I.has_ple = false;
    for (const Layer& l : model.layers) I.has_ple = I.has_ple || l.ple.present;
    if (I.has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        const size_t hist_len = HD * (c.ple_conv_k - 1) * c.ngram;
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) &&
             dalloc(&I.ple_embr, M * pe, "ple_embr", err) &&
             dalloc(&I.ple_key, M * HD, "ple_key", err) &&
             dalloc(&I.ple_kn, M * HD, "ple_kn", err) &&
             dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
             dalloc(&I.ple_val, M * D, "ple_val", err) &&
             dalloc(&I.ple_gv, M * HD, "ple_gv", err) &&
             dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, hist_len, "ple_hist", err) &&
             dalloc(&I.ple_hist_save, hist_len, "ple_hist_save", err) &&
             dalloc(&I.ple_tmp, hist_len, "ple_tmp", err) &&
             cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.ple_pinned), M * pe * sizeof(float)), "ple_pinned", err);
        if (!ok) return false;
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }

    if (I.loop) {
        ok = dalloc(&I.loop_entry12, M * HD, "loop_entry12", err) &&
             dalloc(&I.loop_exit, M * HD, "loop_exit", err) &&
             dalloc(&I.loop_mixed, M * HD, "loop_mixed", err) &&
             dalloc(&I.loop_rmix, M * LoopAdapter::kRankMix, "loop_rmix", err) &&
             dalloc(&I.loop_rlora, M * LoopAdapter::kRankLora, "loop_rlora", err) &&
             dalloc(&I.loop_dy, M * D, "loop_dy", err) &&
             dalloc(&I.d_loop_omega, 12 * M, "loop_omega", err) &&
             cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.loop_omega_pinned), 12 * M * sizeof(float)), "loop_omega_pinned", err);
        if (!ok) return false;
    }

    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }

    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    reset();
    return true;
}

void Q4Engine::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    clear_mrope_table();
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    gpu::grouped_free(I.moe.gw);
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_g, &I.sh_u, &I.sh_a, &I.sh_y, &I.sg,
                    &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val, &I.ple_gv, &I.ple_gvn,
                    &I.ple_hist, &I.ple_hist_save, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr,
                    &I.loop_entry12, &I.loop_exit, &I.loop_mixed, &I.loop_rmix, &I.loop_rlora, &I.loop_dy, &I.d_loop_omega};
    for (float** q : fp) if (*q) { cudaFree(*q); *q = nullptr; }
    if (I.q8_hd) { cudaFree(I.q8_hd); I.q8_hd = nullptr; }
    if (I.q8_moe) { cudaFree(I.q8_moe); I.q8_moe = nullptr; }
    if (I.d_taps) { cudaFree(I.d_taps); I.d_taps = nullptr; }
    I.n_taps = 0;
    if (I.ple_pinned) { cudaFreeHost(I.ple_pinned); I.ple_pinned = nullptr; }
    if (I.loop_omega_pinned) { cudaFreeHost(I.loop_omega_pinned); I.loop_omega_pinned = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_top1) { cudaFree(I.d_top1); I.d_top1 = nullptr; }
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    m_ = nullptr;
}

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.verify_pending = false;
    I.after_think = false;
    I.ids_verify.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    if (I.ple_hist && m_) {
        cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    }
    if (I.mix) I.mix->reset();
    cudaStreamSynchronize(I.s);
}

bool Q4Engine::set_mrope_table(const int32_t* h_tab_3d, int cells, std::string& err) {
    Impl& I = *p_;
    clear_mrope_table();
    if (!h_tab_3d || cells <= 0) return true;
    if (!dalloc(&I.d_mrope, static_cast<size_t>(cells) * 3, "mrope_table", err)) return false;
    if (!cu_ok(cudaMemcpy(I.d_mrope, h_tab_3d, static_cast<size_t>(cells) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice), "mrope H2D", err)) return false;
    strata::kernels::mrope_table_set(I.d_mrope);
    return true;
}

void Q4Engine::clear_mrope_table() {
    if (!p_) return;
    strata::kernels::mrope_table_set(nullptr);
    if (p_->d_mrope) { cudaFree(p_->d_mrope); p_->d_mrope = nullptr; }
}

void Q4Engine::set_loop_bypass(bool bypass) {
    if (p_) p_->loop_bypass = bypass;
}

bool Q4Engine::loop_bypass() const {
    return p_ ? p_->loop_bypass : false;
}

bool Q4Engine::enable_taps(const std::vector<int>& layers, std::string& err) {
    if (!p_ || !m_) { err = "enable_taps: engine not initialized"; return false; }
    Impl& I = *p_;
    if (I.d_taps) { cudaFree(I.d_taps); I.d_taps = nullptr; }
    for (int i = 0; i < 64; ++i) I.tap_slot[i] = -1;
    I.n_taps = 0;
    if (layers.empty()) return true;
    I.n_taps = static_cast<int>(layers.size());
    for (int i = 0; i < I.n_taps; ++i) {
        if (layers[i] < 0 || layers[i] >= 64) { err = "enable_taps: layer out of range"; I.n_taps = 0; return false; }
        I.tap_slot[layers[i]] = i;
    }
    const size_t w = static_cast<size_t>(I.n_taps) * static_cast<size_t>(m_->cfg.D);
    if (!dalloc(&I.d_taps, static_cast<size_t>(opt.max_tokens) * w, "d_taps", err)) {
        I.n_taps = 0;
        return false;
    }
    return true;
}

const float* Q4Engine::taps_dev() const { return p_ ? p_->d_taps : nullptr; }
int Q4Engine::taps_width() const { return (p_ && m_) ? (p_->n_taps * m_->cfg.D) : 0; }
cudaStream_t Q4Engine::stream() const { return p_ ? p_->s : nullptr; }

size_t Q4Engine::estimate_runtime_vram_bytes(const Q4Cfg& c, const EngineOptions& o) {
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const int max_tokens = std::max(o.max_tokens, 16);
    const int logits_rows = o.logits_rows > 0 ? o.logits_rows : max_tokens;
    const int max_ctx = ((o.max_ctx + 3) / 4) * 4;
    const size_t M = static_cast<size_t>(max_tokens), D = c.D, HD = c.hcD();

    size_t eng_b = M * (8 + 4 * (4 * HD + 3 * D + 2 * c.hc_rank + c.hc + c.n_exp + c.top_k + 4 * c.I_shared + 1 +
                                 c.top_k * (3 * c.I_moe + D) + c.ple_dim * 2 + 5 * HD + D)) +
                   static_cast<size_t>(logits_rows) * (c.V + D) * 4 +
                   HD * (c.ple_conv_k - 1) * c.ngram * 12 +
                   (64ull << 20);
    if (o.loop_passes >= 2) eng_b += M * (4 * HD + D + 256) * 4;

    GdnShape gs{};
    gs.hk = c.gdn_kheads; gs.hv = c.gdn_vheads; gs.S = c.gdn_kdim; gs.conv_k = c.conv_k;
    AttnShape as{};
    as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
    as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;

    const int extra_passes = std::max(0, std::min(o.loop_passes - 1, 2));
    const int total_slots = c.n_layers + extra_passes * 16;
    int n_g = 0, n_a = 0;
    for (int sl = 0; sl < total_slots; ++sl) {
        const int il = sl < c.n_layers ? sl : (12 + ((sl - c.n_layers) % 16));
        (c.is_full[il] ? n_a : n_g)++;
    }
    const size_t max_rot_cols = static_cast<size_t>(std::max(c.val_dim(), c.q_dim()));
    const size_t proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs.hv * 4) + al(M * c.val_dim() * 4) +
                        al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) + al(M * as.ix_width() * 4) + al(M * c.q_dim() * 4) +
                        al(M * max_rot_cols * 4) + al(M * (max_rot_cols / 64) * 72);
    const size_t per_gdn = al(gdn_state_bytes(gs)) + al(gdn_hist_bytes(gs)) + al(static_cast<size_t>(gs.hv) * 4) + al(gdn_verify_bytes(gs));
    const size_t per_attn = al(attn_state_bytes(as, max_ctx)) + al(static_cast<size_t>(2 * as.hd + 2 * as.ixd) * 4) + al(attn_verify_bytes(as));
    const size_t mix_b = proj + al(gdn_scratch_bytes(gs, max_tokens)) + al(attn_scratch_bytes(as, max_tokens, max_ctx)) +
                         per_gdn * n_g + per_attn * n_a;
    return eng_b + mix_b;
}

void Q4Engine::checkpoint() {
    Impl& I = *p_;
    I.verify_pending = true;
    I.pos_save = pos_;
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    I.after_think_save = I.after_think;
    if (I.ple_hist && I.ple_hist_save && m_) {
        const size_t bytes = sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram;
        cudaMemcpyAsync(I.ple_hist_save, I.ple_hist, bytes, cudaMemcpyDeviceToDevice, I.s);
    }
    if (I.mix) I.mix->checkpoint();
}

bool Q4Engine::rollback(int n_keep, std::string& err) {
    Impl& I = *p_;
    if (!I.verify_pending) return true;
    if (n_keep < 0 || n_keep > static_cast<int>(I.ids_verify.size())) {
        err = "Q4Engine::rollback: n_keep out of range";
        return false;
    }
    const Q4Cfg& c = m_->cfg;
    if (I.ple_hist && I.ple_hist_save && I.ple) {
        const size_t bytes = sizeof(float) * c.hcD() * (c.ple_conv_k - 1) * c.ngram;
        cudaMemcpyAsync(I.ple_hist, I.ple_hist_save, bytes, cudaMemcpyDeviceToDevice, I.s);
        if (n_keep > 0) {
            gpu::ple_hist_advance(I.ple_gvn, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);
        }
    }
    I.ple_ctx[0] = I.ple_ctx_save[0];
    I.ple_ctx[1] = I.ple_ctx_save[1];
    I.after_think = I.after_think_save;
    for (int i = 0; i < n_keep; ++i) {
        const int tok = I.ids_verify[static_cast<size_t>(i)];
        I.ple_ctx[0] = I.ple_ctx[1];
        I.ple_ctx[1] = tok;
        if (tok == LoopAdapter::kThinkCloseId) I.after_think = true;
    }
    pos_ = I.pos_save + n_keep;
    I.verify_pending = false;
    if (!I.mix->rollback(I.pos_save, n_keep, err)) return false;
    return true;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

const float* Q4Engine::device_last_streams() const { return p_->h; }

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err) {
    return forward_impl(ids, N, nullptr, 0, 0, n_logits, logits, nullptr, err);
}

bool Q4Engine::forward_multimodal(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                                  int n_logits, std::vector<float>* logits, std::string& err) {
    return forward_impl(ids, N, spans, n_spans, chunk_start, n_logits, logits, nullptr, err);
}

bool Q4Engine::forward_top1(const int* ids, int N, std::vector<int>& out_top1, std::string& err) {
    return forward_impl(ids, N, nullptr, 0, 0, N, nullptr, &out_top1, err);
}

bool Q4Engine::forward_impl(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                            int n_logits, std::vector<float>* logits, std::vector<int>* top1_out, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }

    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    const bool use_q8 = opt.act_q8 && (opt.moe_tc_min_n <= 0 || N < opt.moe_tc_min_n);
    cudaStream_t s = I.s;

    if (I.verify_pending) I.ids_verify.assign(ids, ids + N);

    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };

    // Gather PLE rows into pinned host memory up front so the entire 40-layer GPU pass runs asynchronously without a mid-loop stream sync!
    if (I.has_ple && I.ple) {
        I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
        if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_pinned, err)) {
            err = "PLE gather: " + err;
            return false;
        }
        if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_pinned, static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err))
            return false;
    }

    if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
    if (!m_->embed.p) { err = "embed_tokens is not on the device"; return false; }
    sp_begin(N, s);
    L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, s);
    L::fwht128(I.x, I.xr, N, D, s);   // un-rotate embedding rows to plain domain

    // Inject multimodal visual embeddings for any <|image_pad|> span overlapping [chunk_start, chunk_start + N)
    if (spans && n_spans > 0) {
        for (size_t si = 0; si < n_spans; ++si) {
            const Q4VisionSpan& sp = spans[si];
            const int ov0 = std::max(chunk_start, sp.start_pos);
            const int ov1 = std::min(chunk_start + N, sp.start_pos + sp.n_tokens);
            if (ov1 > ov0) {
                const float* src = sp.embeds.data() + static_cast<size_t>(ov0 - sp.start_pos) * D;
                float* dst = I.xr + static_cast<size_t>(ov0 - chunk_start) * D;
                if (!cu_ok(cudaMemcpyAsync(dst, src, static_cast<size_t>(ov1 - ov0) * D * sizeof(float), cudaMemcpyHostToDevice, s), "vision embed H2D", err))
                    return false;
            }
        }
    }

    gpu::hc_repeat(I.xr, N, c.hc, D, I.h, s);
    sp_mark(N, s, "embed");
    capture(-1, "embed", I.x, D);

    // Helper running one layer `il` (optionally on loop pass `pass` with LoRA pair `lora` and per-token attenuation `d_omega`)
    auto run_layer = [&](int il, int pass, const LoopLoraPair* lora, const float* d_omega) -> bool {
        const Layer& Ly = m_->layers[il];
        if (pass == 0 && opt.capture) capture(il, "h_in", I.h, HD);

        if (pass == 0 && Ly.ple.present && I.ple) {
            if (use_q8) {
                L::quant_q8(I.ple_emb, I.q8_hd, N, c.ple_dim, true, s);
                gemv_dense(Ly.ple.key, I.q8_hd, true, N, I.ple_key, HD, s);
                gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, s);
                gemv_dense(Ly.ple.value, I.q8_hd, true, N, I.ple_val, D, s);
            } else {
                L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, s);
                gemv_dense(Ly.ple.key, I.ple_embr, false, N, I.ple_key, HD, s);
                gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, s);
                gemv_dense(Ly.ple.value, I.ple_embr, false, N, I.ple_val, D, s);
            }
            gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, s);
            gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, s);
            gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, s);
            gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, s);
            if (opt.capture) capture(il, "after_ple", I.h, HD);
            sp_mark(N, s, "ple");
        }

        for (int sub = 0; sub < 2; ++sub) {
            const HcWeights& hw = sub == 0 ? Ly.hc_attn : Ly.hc_mlp;
            const bool fuse_rot = !opt.capture;
            if (fuse_rot) {
                gpu::hc_norm_rot(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, I.rot, I.q8_hd, use_q8, s);
                const void* hn_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.rot);
                gemv_dense(hw.down, hn_rot, use_q8, N, I.t, c.hc_rank, s);
                gemv_dense(hw.inject, hn_rot, use_q8, N, I.raw, c.hc, s);
                gpu::hc_down_act_rot(I.t, N, c.hc_rank, c.hc, I.trot, I.q8_hd, use_q8, s);
                const void* t_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.trot);
                gemv_dense(hw.up, t_rot, use_q8, N, I.u, HD, s);
                gpu::hc_mix_rot(I.u, I.hn, N, c.hc, D, I.x, I.xr, I.q8_hd, use_q8, s);
            } else {
                gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
                if (use_q8) {
                    L::quant_q8(I.hn, I.q8_hd, N, HD, true, s);
                    gemv_dense(hw.down, I.q8_hd, true, N, I.t, c.hc_rank, s);
                    gemv_dense(hw.inject, I.q8_hd, true, N, I.raw, c.hc, s);
                    gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                    L::quant_q8(I.t, I.q8_hd, N, c.hc_rank, true, s);
                    gemv_dense(hw.up, I.q8_hd, true, N, I.u, HD, s);
                } else {
                    L::fwht128(I.hn, I.rot, N, HD, s);
                    gemv_dense(hw.down, I.rot, false, N, I.t, c.hc_rank, s);
                    gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                    L::fwht128(I.t, I.trot, N, c.hc_rank, s);
                    gemv_dense(hw.up, I.trot, false, N, I.u, HD, s);
                    gemv_dense(hw.inject, I.rot, false, N, I.raw, c.hc, s);
                }
                gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
            }
            if (pass == 0 && sub == 0 && I.d_taps && il < 64 && I.tap_slot[il] >= 0) {
                gpu::df2_capture_tap(I.x, I.d_taps, N, D, I.n_taps, I.tap_slot[il], s);
            }
            if (pass == 0 && opt.capture) capture(il, sub == 0 ? "attn_x" : "mlp_x", I.x, D);
            sp_mark(N, s, "hc_mix");

            if (sub == 0) {
                const void* act_rot = nullptr;
                if (fuse_rot) {
                    act_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.xr);
                } else if (use_q8) {
                    L::quant_q8(I.x, I.q8_hd, N, D, true, s);
                    act_rot = I.q8_hd;
                } else {
                    L::fwht128(I.x, I.xr, N, D, s);
                    act_rot = I.xr;
                }
                const bool okm = Ly.is_full ? I.mix->attn(il, I.x, act_rot, use_q8, N, pos_, I.y, s, err, pass)
                                            : I.mix->gdn(il, I.x, act_rot, use_q8, N, pos_, I.y, s, err, pass);
                if (!okm) return false;
                sp_mark(N, s, Ly.is_full ? "qsa_out_proj" : "gdn_out_proj");
                if (lora) I.loop->apply_lora_attn(*lora, I.x, d_omega, N, I.y, I.loop_rlora, I.loop_dy, s);
                if (pass == 0 && opt.capture) capture(il, "mixer_y", I.y, D);
            } else {
                const MoeLayer& e = Ly.moe;
                gpu::gemv2_f32(e.gate, c.n_exp, I.rlog, e.sh_gate_w, 1, I.sg, D, I.x, N, s);
                gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, s);
                sp_mark(N, s, "moe_router");

                if (use_q8) {
                    if (!fuse_rot) L::quant_q8(I.x, I.q8_hd, N, D, true, s);
                    gemv_dense(e.sh_gate, I.q8_hd, true, N, I.sh_g, c.I_shared, s);
                    gemv_dense(e.sh_up, I.q8_hd, true, N, I.sh_u, c.I_shared, s);
                    gpu::swiglu_f32(I.sh_g, I.sh_u, N * c.I_shared, I.sh_a, s);
                    sp_mark(N, s, "moe_shared_gu");
                    moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.q8_hd, true, I.gu, I.q8_moe, I.ye, s);
                    sp_mark(N, s, "moe_experts");
                    L::quant_q8(I.sh_a, I.q8_hd, N, c.I_shared, true, s);
                    gemv_dense(e.sh_down, I.q8_hd, true, N, I.sh_y, D, s);
                    sp_mark(N, s, "moe_shared_down");
                } else {
                    if (!fuse_rot) L::fwht128(I.x, I.xr, N, D, s);
                    if (!e.sh_gate.p || !e.sh_up.p || (opt.moe_tc_min_n > 0 && N >= opt.moe_tc_min_n)) {
                        gemv_dense(e.sh_gate, I.xr, false, N, I.sh_g, c.I_shared, s);
                        gemv_dense(e.sh_up, I.xr, false, N, I.sh_u, c.I_shared, s);
                        gpu::swiglu_f32(I.sh_g, I.sh_u, N * c.I_shared, I.sh_a, s);
                    } else {
                        L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s);
                    }
                    L::fwht128(I.sh_a, I.shr, N, c.I_shared, s);
                    gemv_dense(e.sh_down, I.shr, false, N, I.sh_y, D, s);
                    sp_mark(N, s, "moe_shared");
                    moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, false, I.gu, I.act, I.ye, s);
                    sp_mark(N, s, "moe_experts");
                }
                gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, s);
                sp_mark(N, s, "moe_merge");
                if (lora) I.loop->apply_lora_mlp(*lora, I.x, d_omega, N, I.y, I.loop_rlora, I.loop_dy, s);
                if (pass == 0 && opt.capture) {
                    capture(il, "moe_y", I.y, D);
                    cudaStreamSynchronize(s);
                    std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
                    std::vector<float> rwv(ri.size());
                    cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
                    cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    std::vector<float> rf(ri.begin(), ri.end());
                    cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
                    cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
                }
            }
            gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, s);
            sp_mark(N, s, "hc_inject");
            if (pass == 0 && opt.capture) capture(il, sub == 0 ? "h_attn" : "h_out", I.h, HD);
        }
        return true;
    };

    if (!I.loop || I.loop_bypass) {
        // Standard 40-layer pass (zero loop overhead)
        for (int il = 0; il < c.n_layers; ++il) {
            if (!run_layer(il, 0, nullptr, nullptr)) return false;
        }
    } else {
        // Dual-Coda Recurrent Loop Adapter (L0..11 stem -> L12..27 pass 0 -> L12..27 extra passes -> L28..39 dual coda)
        for (int il = 0; il < LoopAdapter::kCoreStart; ++il) {
            if (!run_layer(il, 0, nullptr, nullptr)) return false;
        }
        if (!cu_ok(cudaMemcpyAsync(I.loop_entry12, I.h, static_cast<size_t>(N) * HD * sizeof(float), cudaMemcpyDeviceToDevice, s), "loop save entry12", err))
            return false;
        for (int il = LoopAdapter::kCoreStart; il < LoopAdapter::kCoreEnd; ++il) {
            if (!run_layer(il, 0, nullptr, nullptr)) return false;
        }
        const int n_passes = std::min(opt.loop_passes, 3);
        for (int p_idx = 1; p_idx < n_passes; ++p_idx) {
            if (!cu_ok(cudaMemcpyAsync(I.loop_exit, I.h, static_cast<size_t>(N) * HD * sizeof(float), cudaMemcpyDeviceToDevice, s), "loop save exit", err) ||
                !cu_ok(cudaMemcpyAsync(I.h, I.loop_entry12, static_cast<size_t>(N) * HD * sizeof(float), cudaMemcpyDeviceToDevice, s), "loop reset R_p", err))
                return false;
            const int lora_slot = std::min(p_idx, 2) - 1;
            for (int il = LoopAdapter::kCoreStart; il < LoopAdapter::kCoreEnd; ++il) {
                I.loop->apply_mixer(il, I.h, I.loop_exit, N, c.eps, I.loop_mixed, I.hn, I.loop_rmix, s);
                std::swap(I.h, I.loop_mixed);
                if (!run_layer(il, p_idx, &I.loop->core_pass[lora_slot][il - LoopAdapter::kCoreStart], nullptr)) return false;
            }
        }
        // Build sticky post-</think> (248069) mask per token in [0..N)
        bool at_cur = I.after_think;
        std::vector<uint8_t> at_flags(static_cast<size_t>(N), 0);
        for (int i = 0; i < N; ++i) {
            if (ids[i] == LoopAdapter::kThinkCloseId) at_cur = true;
            at_flags[static_cast<size_t>(i)] = at_cur ? 1 : 0;
        }
        for (int c_idx = 0; c_idx < 12; ++c_idx) {
            const float om_val = I.loop->cd_omega[c_idx];
            float* dst = I.loop_omega_pinned + static_cast<size_t>(c_idx) * N;
            for (int i = 0; i < N; ++i) dst[i] = at_flags[static_cast<size_t>(i)] ? om_val : 1.0f;
        }
        if (!cu_ok(cudaMemcpyAsync(I.d_loop_omega, I.loop_omega_pinned, static_cast<size_t>(12) * N * sizeof(float), cudaMemcpyHostToDevice, s), "loop omega H2D", err))
            return false;
        for (int il = LoopAdapter::kCodaStart; il < LoopAdapter::kCodaEnd; ++il) {
            const int c_idx = il - LoopAdapter::kCodaStart;
            if (!run_layer(il, 0, &I.loop->coda[c_idx], I.d_loop_omega + static_cast<size_t>(c_idx) * N)) return false;
        }
    }

    // Final hyper-connection mixer + lm_head
    {
        const HcWeights& hw = m_->mixer;
        gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
        if (use_q8) {
            L::quant_q8(I.hn, I.q8_hd, N, HD, true, s);
            gemv_dense(hw.down, I.q8_hd, true, N, I.t, c.hc_rank, s);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
            L::quant_q8(I.t, I.q8_hd, N, c.hc_rank, true, s);
            gemv_dense(hw.up, I.q8_hd, true, N, I.u, HD, s);
        } else {
            L::fwht128(I.hn, I.rot, N, HD, s);
            gemv_dense(hw.down, I.rot, false, N, I.t, c.hc_rank, s);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
            L::fwht128(I.t, I.trot, N, c.hc_rank, s);
            gemv_dense(hw.up, I.trot, false, N, I.u, HD, s);
        }
        gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
        capture(c.n_layers, "mixer_out", I.x, D);
    }
    sp_mark(N, s, "final_mixer");

    if (n_logits > 0) {
        const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
        if (use_q8) {
            L::quant_q8(xl, I.q8_hd, n_logits, D, true, s);
            gemv_dense(m_->head, I.q8_hd, true, n_logits, I.lg, c.V, s);
        } else {
            L::fwht128(xl, I.xlast, n_logits, D, s);
            gemv_dense(m_->head, I.xlast, false, n_logits, I.lg, c.V, s);
        }
        if (top1_out) {
            top1_out->resize(static_cast<size_t>(n_logits));
            gpu::argmax_rows(I.lg, n_logits, c.V, I.d_top1, s);
            if (!cu_ok(cudaMemcpyAsync(top1_out->data(), I.d_top1, static_cast<size_t>(n_logits) * sizeof(int), cudaMemcpyDeviceToHost, s), "top1 D2H", err))
                return false;
        }
        if (logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err))
                return false;
        }
    }

    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    sp_mark(N, s, "head_and_top1");

    for (int i = 0; i < N; ++i) {
        I.ple_ctx[0] = I.ple_ctx[1];
        I.ple_ctx[1] = ids[i];
        if (ids[i] == LoopAdapter::kThinkCloseId) I.after_think = true;
    }
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite
