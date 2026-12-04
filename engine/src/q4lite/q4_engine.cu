// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_moe.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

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
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
};
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    if (N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, m.d_slab_ptrs, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, m.d_slab_ptrs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, m.d_slab_ptrs);
    }
}
}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr;
    std::unique_ptr<Mixers> mix;
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    std::vector<int32_t> ids_hist;     // all tokens fed so far (PLE needs only the last two; kept for debugging)
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    MoeScratch moe;
    std::vector<float> ple_host;
    std::vector<uint32_t> ple_rows;
    int V = 0;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) && dalloc(&I.hn, M * HD, "hn", err) && dalloc(&I.u, M * HD, "u", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.xr, M * D, "xr", err) && dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
              dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) && dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) && dalloc(&I.ye, M * c.top_k * D, "ye", err) &&
              dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(opt.logits_rows) * D, "xlast", err) &&
              dalloc(&I.rot, M * HD, "rot", err) && dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err);
    if (!ok) return false;
    bool has_ple = false;
    for (const Layer& l : model.layers) has_ple = has_ple || l.ple.present;
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_embr, M * pe, "ple_embr", err) && dalloc(&I.ple_key, M * HD, "ple_key", err) && dalloc(&I.ple_kn, M * HD, "ple_kn", err) && dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
             dalloc(&I.ple_val, M * D, "ple_val", err) && dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err);
        if (!ok) return false;
        I.ple_host.resize(M * pe);
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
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
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    gpu::grouped_free(I.moe.gw);
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr};
    for (float** p : fp) if (*p) { cudaFree(*p); *p = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    m_ = nullptr;
}

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.ids_hist.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    if (I.ple_hist) cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    if (I.mix) I.mix->reset();
    cudaStreamSynchronize(I.s);
}

std::string Q4Engine::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%
", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls
", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++prof_calls_;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, N * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
    // embedding -> the 4 branches
    if (!m_->embed.p) { err = "embed_tokens is not on the device (embed_on_host is not wired yet)"; return false; }
    L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, s);
    L::fwht128(I.x, I.xr, N, D, s);   // the embedding rows are stored in the FWHT-128 domain
    gpu::hc_repeat(I.xr, N, c.hc, D, I.h, s);
    capture(-1, "embed", I.x, D);
    sec("embed");

    for (int il = 0; il < c.n_layers; ++il) {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        // ---- PLE (adds the hashed n-gram embedding to every branch)
        if (Ly.ple.present && I.ple) {
            const int nh = c.ngram_heads * (c.ngram - 1);
            I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_host.data(), err)) { err = "PLE gather: " + err; return false; }
            (void)nh;
            if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
            cudaStreamSynchronize(s);   // the host buffer is reused by the next layer / call
            L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, s);
            L::gemv_sk(Ly.ple.key.p, Ly.ple.key.code, Ly.ple.key.rows, Ly.ple.key.cols, I.ple_embr, false, N, I.ple_key, HD, false, s);
            gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, s);
            L::gemv_sk(Ly.ple.value.p, Ly.ple.value.code, Ly.ple.value.rows, Ly.ple.value.cols, I.ple_embr, false, N, I.ple_val, D, false, s);
            gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, s);
            gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, s);
            gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, s);
            gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, s);
            capture(il, "after_ple", I.h, HD);
        }
        sec("ple");
        // ---- token mixer behind hc_attn
        for (int sub = 0; sub < 2; ++sub) {
            const HcWeights& hw = sub == 0 ? Ly.hc_attn : Ly.hc_mlp;
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
            L::fwht128(I.hn, I.rot, N, HD, s);
            L::gemv_sk(hw.down.p, hw.down.code, hw.down.rows, hw.down.cols, I.rot, false, N, I.t, c.hc_rank, false, s);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
            L::fwht128(I.t, I.trot, N, c.hc_rank, s);
            L::gemv_sk(hw.up.p, hw.up.code, hw.up.rows, hw.up.cols, I.trot, false, N, I.u, HD, false, s);
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
            L::gemv_sk(hw.inject.p, hw.inject.code, hw.inject.rows, hw.inject.cols, I.rot, false, N, I.raw, c.hc, false, s);
            sec("hc_pre");
            capture(il, sub == 0 ? "attn_x" : "mlp_x", I.x, D);
            if (sub == 0) {
                L::fwht128(I.x, I.xr, N, D, s);
                const bool okm = Ly.is_full ? I.mix->attn(il, I.x, I.xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, I.xr, N, pos_, I.y, s, err);
                if (!okm) return false;
                capture(il, "mixer_y", I.y, D);
                sec(Ly.is_full ? "attn" : "gdn");
            } else {
                const MoeLayer& e = Ly.moe;
                L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, s);
                gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, s);
                // shared expert
                L::fwht128(I.x, I.xr, N, D, s);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
                L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s);
                L::fwht128(I.sh_a, I.shr, N, c.I_shared, s);
                L::gemv_sk(e.sh_down.p, e.sh_down.code, e.sh_down.rows, e.sh_down.cols, I.shr, false, N, I.sh_y, D, false, s);
                L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s);   // BF16 tensors are plain (unrotated x)
                moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, s);
                sec("moe_route_shared");
                gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, s);
                if (opt.capture) {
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
            if (sub == 1) sec("moe_experts");
            gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, s);
            capture(il, sub == 0 ? "h_attn" : "h_out", I.h, HD);
        }
    }
    // ---- final hyper-connection mixer (no inject) and the head
    {
        const HcWeights& hw = m_->mixer;
        gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
        L::fwht128(I.hn, I.rot, N, HD, s);
        L::gemv_sk(hw.down.p, hw.down.code, hw.down.rows, hw.down.cols, I.rot, false, N, I.t, c.hc_rank, false, s);
        gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
        L::fwht128(I.t, I.trot, N, c.hc_rank, s);
        L::gemv_sk(hw.up.p, hw.up.code, hw.up.rows, hw.up.cols, I.trot, false, N, I.u, HD, false, s);
        gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
        capture(c.n_layers, "mixer_out", I.x, D);
    }
    sec("hc_final");
    if (n_logits > 0) {
        const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
        L::fwht128(xl, I.xlast, n_logits, D, s);
        L::gemv_sk(m_->head.p, m_->head.code, m_->head.rows, m_->head.cols, I.xlast, false, n_logits, I.lg, c.V, false, s);
        if (logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite
