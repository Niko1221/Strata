// src/q4lite/q4_mixers_fn.cu - the production Mixers of strata-q4-lite: GatedDeltaNet (q4_gdn) and QSA attention (q4_attn) layers at the q4_lite
// geometry, supporting speculative checkpoint/rollback, optional Q8_1 dp4a decode activations, and independent recurrent/KV slots for Loop passes.
#include "q4_attn.hpp"
#include "q4_stageprof.hpp"
#include "q4_gdn.hpp"
#include "q4_mixers.hpp"

#include "ling32_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace strata::q4lite {
namespace {

#define MX_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

class Q4Mixers final : public Mixers {
public:
    ~Q4Mixers() override { destroy(); }

    bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) override {
        destroy();
        m_ = &m;
        const Q4Cfg& c = m.cfg;
        MX_CK(cudaSetDevice(opt.device), err);
        gs_.hk = c.gdn_kheads; gs_.hv = c.gdn_vheads; gs_.S = c.gdn_kdim; gs_.conv_k = c.conv_k;
        as_.nh = c.n_head; as_.nkv = c.n_kv; as_.hd = c.head_dim; as_.n_rot = c.rope_dim;
        as_.ixh = c.ix_heads; as_.ixd = c.ix_dim; as_.ixb = c.ix_group; as_.ix_budget = c.ix_budget;
        maxn_ = std::max(opt.max_tokens, kGdnVerifyMax);
        max_ctx_ = (opt.max_ctx + 3) / 4 * 4;
        D_ = c.D;
        extra_passes_ = std::max(0, std::min(opt.loop_passes - 1, 2));
        if (!attn_global_init(as_, max_ctx_, err)) return false;
        global_ = true;

        const int nl = c.n_layers;
        const int total_slots = nl + extra_passes_ * 16;
        gdn_.assign(total_slots, {});
        attn_.assign(total_slots, {});
        pos_.assign(total_slots, 0);
        pending_n_.assign(total_slots, 0);

        auto slot_layer = [&](int slot) -> int {
            if (slot < nl) return slot;
            return 12 + ((slot - nl) % 16);
        };

        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t M = static_cast<size_t>(maxn_);
        const size_t max_rot_cols = static_cast<size_t>(std::max(c.val_dim(), c.q_dim()));
        const size_t proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) +
                            al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) + al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) +
                            al(M * max_rot_cols * 4) + al(M * (max_rot_cols / 64) * sizeof(strata::ling32::gpu::Q8Blk));
        const size_t gsc = al(gdn_scratch_bytes(gs_, maxn_)), asc = al(attn_scratch_bytes(as_, maxn_, max_ctx_));
        const size_t per_gdn = al(gdn_state_bytes(gs_)) + al(gdn_hist_bytes(gs_)) + al(static_cast<size_t>(gs_.hv) * 4) + al(gdn_verify_bytes(gs_));
        const size_t per_attn = al(attn_state_bytes(as_, max_ctx_)) + al(static_cast<size_t>(2 * as_.hd + 2 * as_.ixd) * 4) + al(attn_verify_bytes(as_));
        int n_g = 0, n_a = 0;
        for (int sl = 0; sl < total_slots; ++sl) (c.is_full[slot_layer(sl)] ? n_a : n_g)++;
        const size_t total = proj + gsc + asc + per_gdn * n_g + per_attn * n_a;
        MX_CK(cudaMalloc(&arena_, total), err);
        arena_bytes_ = total;
        uint8_t* p = static_cast<uint8_t*>(arena_);
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
        pj_qkv_ = static_cast<float*>(take(M * c.conv_dim() * 4));
        pj_z_   = static_cast<float*>(take(M * c.val_dim() * 4));
        pj_a_   = static_cast<float*>(take(M * gs_.hv * 4));
        pj_b_   = static_cast<float*>(take(M * gs_.hv * 4));
        pj_y_   = static_cast<float*>(take(M * c.val_dim() * 4));
        pj_q_   = static_cast<float*>(take(M * 2 * c.q_dim() * 4));
        pj_k_   = static_cast<float*>(take(M * c.kv_dim() * 4));
        pj_v_   = static_cast<float*>(take(M * c.kv_dim() * 4));
        pj_ix_  = static_cast<float*>(take(M * as_.ix_width() * 4));
        pj_o_   = static_cast<float*>(take(M * c.q_dim() * 4));
        pj_r_   = static_cast<float*>(take(M * max_rot_cols * 4));
        pj_q8_  = static_cast<strata::ling32::gpu::Q8Blk*>(take(M * (max_rot_cols / 64) * sizeof(strata::ling32::gpu::Q8Blk)));
        gdn_assign_scratch(take(gsc));
        if (!attn_scratch_assign(as_, maxn_, max_ctx_, take(asc), asc_)) { err = "attn scratch"; return false; }

        for (int sl = 0; sl < total_slots; ++sl) {
            const int il = slot_layer(sl);
            if (!c.is_full[il]) {
                G& g = gdn_[sl];
                g.st.S = static_cast<float*>(take(gdn_state_bytes(gs_)));
                g.st.hist = static_cast<float*>(take(gdn_hist_bytes(gs_)));
                float* ssm_a = static_cast<float*>(take(static_cast<size_t>(gs_.hv) * 4));
                const GdnLayer& L = m.layers[il].gdn;
                gdn_ssm_a_from_alog(L.A_log, ssm_a, gs_.hv, nullptr);
                g.w = GdnWeights{L.conv, ssm_a, L.dt_bias, L.norm};
                if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_)), g.vb)) { err = "gdn verify"; return false; }
            } else {
                A& a = attn_[sl];
                if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state"; return false; }
                float* gam = static_cast<float*>(take(static_cast<size_t>(2 * as_.hd + 2 * as_.ixd) * 4));
                const AttnLayer& L = m.layers[il].attn;
                attn_gamma_1pw(L.q_norm, gam, as_.hd, nullptr);
                attn_gamma_1pw(L.k_norm, gam + as_.hd, as_.hd, nullptr);
                attn_gamma_1pw(L.ix_q_ln, gam + 2 * as_.hd, as_.ixd, nullptr);
                attn_gamma_1pw(L.ix_k_ln, gam + 2 * as_.hd + as_.ixd, as_.ixd, nullptr);
                a.w = AttnWeights{gam, gam + as_.hd, gam + 2 * as_.hd, gam + 2 * as_.hd + as_.ixd};
                if (!attn_verify_assign(as_, take(attn_verify_bytes(as_)), a.vb)) { err = "attn verify"; return false; }
            }
        }
        MX_CK(cudaDeviceSynchronize(), err);
        reset();
        MX_CK(cudaDeviceSynchronize(), err);
        return true;
    }

    void destroy() override {
        if (arena_) { cudaDeviceSynchronize(); cudaFree(arena_); arena_ = nullptr; }
        if (global_) { attn_global_release(); global_ = false; }
    }

    void reset() override {
        if (!m_) return;
        for (size_t sl = 0; sl < gdn_.size(); ++sl) {
            if (gdn_[sl].st.S) { gdn_state_reset(gs_, gdn_[sl].st, nullptr); gdn_[sl].pending = false; gdn_[sl].vb.n = 0; }
            if (attn_[sl].st.k_pool) { attn_state_reset(as_, attn_[sl].st, nullptr); attn_[sl].vb.n = 0; attn_[sl].pending = false; }
            pos_[sl] = 0;
            pending_n_[sl] = 0;
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
    }

    int slot_of(int il, int pass) const {
        if (pass <= 0) return il;
        return m_->cfg.n_layers + (pass - 1) * 16 + (il - 12);
    }

    bool gdn(int il, const float* x, const void* act_rot, bool act_q8, int N, int pos0, float* y, cudaStream_t s, std::string& err, int pass) override {
        namespace L = strata::ling32::gpu;
        last_stream_ = s;
        const int sl = slot_of(il, pass);
        G& g = gdn_[sl];
        if (!g.st.S) { err = "gdn: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        if (g.pending) {
            if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
            pos_[sl] += pending_n_[sl];
            g.pending = false;
        }
        if (pos0 != pos_[sl]) { err = "gdn: position " + std::to_string(pos0) + " does not continue slot " + std::to_string(sl) + " at " + std::to_string(pos_[sl]); return false; }
        if (N < 1 || N > maxn_) { err = "gdn: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, act_rot, act_q8, N, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, act_rot, act_q8, N, pj_z_, c.val_dim(), s);
        gpu::gemv2_f32(W.a, gs_.hv, pj_a_, W.b, gs_.hv, pj_b_, D_, x, N, s);
        sp_mark(N, s, "gdn_proj_in");
        if (verify_mode_ && N <= kGdnVerifyMax) {
            if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            g.pending = true;
            pending_n_[sl] = N;
        } else {
            if (verify_mode_) { err = "gdn: a verify window holds at most 16 tokens"; return false; }
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            pos_[sl] = pos0 + N;
        }
        if (act_q8) {
            L::quant_q8(pj_y_, pj_q8_, N, c.val_dim(), true, s);
            gemv_dense(W.out, pj_q8_, true, N, y, D_, s);
        } else {
            L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, false, N, y, D_, s);
        }
        return true;
    }

    bool attn(int il, const float* x, const void* act_rot, bool act_q8, int N, int pos0, float* y, cudaStream_t s, std::string& err, int pass) override {
        namespace L = strata::ling32::gpu;
        last_stream_ = s;
        const int sl = slot_of(il, pass);
        A& a = attn_[sl];
        if (!a.st.k_pool) { err = "attn: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        if (a.pending) { a.pending = false; pos_[sl] += pending_n_[sl]; }
        if (pos0 != pos_[sl]) { err = "attn: position " + std::to_string(pos0) + " does not continue slot " + std::to_string(sl) + " at " + std::to_string(pos_[sl]); return false; }
        if (N < 1 || N > maxn_) { err = "attn: N out of range"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, act_rot, act_q8, N, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, act_rot, act_q8, N, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, act_rot, act_q8, N, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, act_rot, act_q8, N, pj_ix_, as_.ix_width(), s);
        sp_mark(N, s, "qsa_proj_in");
        const bool vm = verify_mode_ && N <= kAttnVerifyMax;
        if (verify_mode_ && !vm) { err = "attn: a verify window holds at most 16 tokens"; return false; }
        if (!attn_run(as_, a.w, a.st, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, N, pos0, pj_o_, s, err, opt_, vm ? &a.vb : nullptr)) return false;
        if (vm) { a.pending = true; pending_n_[sl] = N; } else pos_[sl] = pos0 + N;
        if (act_q8) {
            L::quant_q8(pj_o_, pj_q8_, N, c.q_dim(), true, s);
            gemv_dense(W.o, pj_q8_, true, N, y, D_, s);
        } else {
            L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, false, N, y, D_, s);
        }
        return true;
    }

    void checkpoint() override { verify_mode_ = true; }

    bool rollback(int pos0, int n_keep, std::string& err) override {
        for (size_t sl = 0; sl < gdn_.size(); ++sl) {
            G& g = gdn_[sl];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, last_stream_, err)) return false;
                g.pending = false;
                pos_[sl] = pos0 + n_keep;
            }
            A& a = attn_[sl];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, last_stream_, err, opt_)) return false;
                a.pending = false;
                pos_[sl] = pos0 + n_keep;
            }
        }
        verify_mode_ = false;
        return true;
    }

    size_t state_bytes() const override { return arena_bytes_; }

private:
    struct G { GdnWeights w; GdnState st; GdnVerifyBuf vb; bool pending = false; };
    struct A { AttnWeights w; AttnState st; AttnVerifyBuf vb; bool pending = false; };

    void gdn_assign_scratch(void* base) { gdn_scratch_assign(gs_, maxn_, base, gsc_); }

    const GpuModel* m_ = nullptr;
    GdnShape gs_;
    AttnShape as_;
    AttnOptions opt_;
    GdnScratch gsc_;
    AttnScratch asc_;
    std::vector<G> gdn_;
    std::vector<A> attn_;
    std::vector<int> pos_;
    std::vector<int> pending_n_;
    int maxn_ = 0, max_ctx_ = 0, D_ = 0, extra_passes_ = 0;
    bool verify_mode_ = false, global_ = false;
    cudaStream_t last_stream_ = nullptr;
    void* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    float *pj_qkv_ = nullptr, *pj_z_ = nullptr, *pj_a_ = nullptr, *pj_b_ = nullptr, *pj_y_ = nullptr, *pj_q_ = nullptr, *pj_k_ = nullptr, *pj_v_ = nullptr, *pj_ix_ = nullptr,
          *pj_o_ = nullptr, *pj_r_ = nullptr;
    strata::ling32::gpu::Q8Blk* pj_q8_ = nullptr;
};

}  // namespace

std::unique_ptr<Mixers> make_mixers() { return std::unique_ptr<Mixers>(new Q4Mixers()); }

}  // namespace strata::q4lite
