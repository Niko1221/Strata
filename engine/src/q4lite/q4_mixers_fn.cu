// src/q4lite/q4_mixers_fn.cu - the production Mixers of strata-q4-lite: GatedDeltaNet (q4_gdn) and QSA attention (q4_attn) layers on the Flash-Next kernels at the q4_lite
// geometry.  The projections are Ling's S_K GEMVs (float activations) / fp32 GEMVs on the GpuModel weights; everything between them is q4_gdn.cu / q4_attn.cu.
//
// Speculative verify (checkpoint / rollback): after checkpoint() the next forward of N <= 16 tokens runs every GDN layer in verify mode (outputs only, the recurrent
// state and the conv history are NOT written; the inputs are kept) and every attention layer with an undo record for the indexer's raw tail.  rollback(pos0, n_keep)
// then commits the first n_keep tokens (n_keep = N accepts the whole window).  A window that is not followed by rollback() is committed in full by the next forward.
#include "q4_attn.hpp"
#include "q4_arch_switches.hpp"
#include "q4_sgf.hpp"
#include "q4_batch_bw.hpp"
#include "q4_bw.hpp"
#include "q4_gdn.hpp"
#include "q4_halo.hpp"
#include "q4_r9700_pf.hpp"
#include "q4_mixers.hpp"
#include "q4_radix_arena.hpp"
#include "q4_router.hpp"
#include "q4_kv_elastic.hpp"
#include "q4_verify_bw.hpp"
#include "q4_r9700.hpp"
#include "q4_verify_r9700.hpp"

#include "ling32_kernels.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>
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
        MX_CK(cudaStreamCreate(&own_), err);
        gs_.hk = c.gdn_kheads; gs_.hv = c.gdn_vheads; gs_.S = c.gdn_kdim; gs_.conv_k = c.conv_k;
        as_.nh = c.n_head; as_.nkv = c.n_kv; as_.hd = c.head_dim; as_.n_rot = c.rope_dim;
        as_.ixh = c.ix_heads; as_.ixd = c.ix_dim; as_.ixb = c.ix_group; as_.ix_budget = c.ix_budget;
        maxn_ = std::max(opt.max_tokens, kGdnVerifyMax);
        max_ctx_ = (opt.max_ctx + 3) / 4 * 4;
        D_ = c.D;
        const int nl = c.n_layers;
        // the owner's Loop (opt.loop_passes >= 2): the core layers get T - 1 extra state slots, slot = il + pass * n_layers (set_pass picks the pass)
        T_ = std::max(1, opt.loop_passes);
        nl_ = nl;
        pass_ = 0;
        // --parallel: S_ batch slots, each with its own GDN / conv / KV state (state index = il + pass * nl + slot * nl * T_); the Loop runs with one slot
        S_ = T_ > 1 ? 1 : std::max(1, std::min(opt.slots, maxn_));
        slot_ = 0;
        base_ = 0;
        use_halo_ = halo_q4_on(opt.device);
        use_r9700_reuse_ = r9700_pf_on(opt.device) && r9700_pf_env_sub("STRATA_R9700_Q4_PF_REUSE", true);
        use_batched_ = use_halo_ && halo_q4_env_sub("STRATA_HALO_Q4_BATCH_MIXERS", true);
        use_gdn_bf16_ = (S_ >= 2) && gdn_bf16_enabled();
        use_radix_ = use_halo_ && halo_q4_env_sub("STRATA_HALO_Q4_PAGED_KV", true) && S_ >= 2 && opt.kv_elastic == nullptr;
        int n_g = 0, n_a = 0;
        for (int il = 0; il < nl; ++il) (c.is_full[il] ? n_a : n_g)++;
        int kv_fmt = opt.kv_format;
        if (halo_q4_fast(opt.device) && S_ >= 2 && opt.kv_elastic == nullptr) {
            kv_fmt = StrixRadixPagedArena::pick_kv_format_for_budget(as_, n_a, S_, max_ctx_, kv_fmt, opt.device);
        }
        if (!attn_set_kv_format(kv_fmt)) { err = "unknown --kv format"; return false; }
        if (!attn_global_init(as_, max_ctx_, err)) return false;
        global_ = true;
        gdn_.assign(nl * T_ * S_, {});
        attn_.assign(nl * T_ * S_, {});
        pos_.assign(nl * T_ * S_, 0);
        pending_n_.assign(nl * T_ * S_, 0);
        kes_.clear();
        kes_.push_back(opt.kv_elastic);
        for (KvElastic* k : opt.kv_elastic_more) kes_.push_back(k);
        if (S_ > 1 && opt.kv_elastic && static_cast<int>(kes_.size()) < S_) { err = "--parallel with elastic KV needs one KvElastic per slot"; return false; }
        // arena
        size_t total = 0;
        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t M = (size_t) maxn_;
        const size_t gdn_proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) + al(M * c.val_dim() * 4);
        const size_t attn_proj = al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) + al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) + al(M * c.val_dim() * 4);
        const size_t gsc = al(gdn_scratch_bytes(gs_, maxn_)), asc = al(attn_scratch_bytes(as_, maxn_, max_ctx_));
        const bool alias_mix = arch::scratch_alias_on();
        const size_t mix_union = alias_mix ? std::max(gdn_proj + gsc, attn_proj + asc) : 0;
        const size_t proj = alias_mix ? 0 : (al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) + al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) +
                            al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) + al(M * c.val_dim() * 4));
        max_ver_n_ = (opt.allow_wide_win && bw::wide_win_on(opt.device) && maxn_ >= kGdnVerifyWideMax) ? kGdnVerifyWideMax : kGdnVerifyMax;
        const size_t gdn_st_b = use_gdn_bf16_ ? gdn_state_bytes_bf16(gs_) : gdn_state_bytes(gs_);
        size_t per_gdn = al(gdn_st_b) + al(gdn_hist_bytes(gs_)) + al((size_t) gs_.hv * 4) + al(gdn_verify_bytes(gs_, max_ver_n_));
        ke_ = opt.kv_elastic;
        device_ = opt.device;
        elastic_ix_ = (ke_ != nullptr) && (bw::elastic_on(opt.device) || q4_elastic_ix_enabled());
        sgf_on_ = opt.sgf.enabled;
        sgf_cfg_ = opt.sgf;
        const int slot0_ctx = (sgf_on_ && !use_radix_ && !ke_) ? (sgf_cfg_.recall_cap > 0 ? 512 : 64) : max_ctx_;
        const int kv_init_eff = std::min(opt.kv_init_cells, max_ctx_);
        const size_t attn_st_b = use_radix_ ? attn_state_bytes_paged_meta(as_, max_ctx_)
                                            : (ke_ ? (elastic_ix_ ? attn_state_bytes_ext_ix(as_, max_ctx_) : attn_state_bytes_ext(as_, max_ctx_)) : attn_state_bytes(as_, max_ctx_));
        const size_t attn_st_b0 = (sgf_on_ && !use_radix_ && !ke_) ? attn_state_bytes(as_, slot0_ctx) : attn_st_b;
        size_t per_attn = al(attn_st_b) + al((size_t) (2 * as_.hd + 2 * as_.ixd) * 4) + al(attn_verify_bytes(as_, max_ver_n_));
        size_t per_attn_slot0 = al(attn_st_b0) + al((size_t) (2 * as_.hd + 2 * as_.ixd) * 4) + al(attn_verify_bytes(as_, max_ver_n_));
        int x_g = 0, x_a = 0;   // the Loop's extra slots
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) (c.is_full[il] ? x_a : x_g)++;
        // slots 1.. need no verify buffers (MTP runs in slot 0 only)
        const size_t per_gdn_nv = per_gdn - al(gdn_verify_bytes(gs_, max_ver_n_)), per_attn_nv = per_attn - al(attn_verify_bytes(as_, max_ver_n_));
        KW_ = (S_ > 1 && !use_batched_) ? std::min(8, S_) : 0;   // worker streams of the batched recurrences (0 when STRATA_HALO_Q4 single-stream batched path is active)
        const size_t wscr = static_cast<size_t>(KW_) * (al(gdn_scratch_bytes(gs_, 1)) + al(attn_scratch_bytes(as_, 1, max_ctx_)) + al(attn_decode_dev_bytes()));
        total = (alias_mix ? mix_union : (proj + gsc + asc)) + al(attn_decode_dev_bytes()) + al(attn_win_dev_bytes(as_)) + per_gdn * (n_g + x_g) + per_attn_slot0 * (n_a + x_a) +
                static_cast<size_t>(S_ - 1) * (per_gdn_nv * n_g + per_attn_nv * n_a) + wscr;
        MX_CK(cudaMalloc(&arena_, total), err);
        arena_bytes_ = total;
        if (use_radix_) {
            if (!radix_arena_.init(as_, n_a, S_, max_ctx_, kv_fmt, 0, err)) return false;
        }
        uint8_t* p = (uint8_t*) arena_;
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return (void*) r; };
        if (alias_mix) {
            // Phase 2 PR 2.4: GDN and QSA layers have strictly disjoint lifetimes -> alias projections & scratch in one union slab!
            uint8_t* ubase = (uint8_t*) take(mix_union);
            uint8_t* pg = ubase;
            auto take_g = [&](size_t b) { uint8_t* r = pg; pg += al(b); return (void*) r; };
            pj_qkv_ = (float*) take_g((size_t) maxn_ * c.conv_dim() * 4);
            pj_z_   = (float*) take_g((size_t) maxn_ * c.val_dim() * 4);
            pj_a_   = (float*) take_g((size_t) maxn_ * gs_.hv * 4);
            pj_b_   = (float*) take_g((size_t) maxn_ * gs_.hv * 4);
            pj_y_   = (float*) take_g((size_t) maxn_ * c.val_dim() * 4);
            pj_r_   = (float*) take_g((size_t) maxn_ * c.val_dim() * 4);
            gdn_assign_scratch(take_g(gsc));
            uint8_t* pa = ubase;
            auto take_a = [&](size_t b) { uint8_t* r = pa; pa += al(b); return (void*) r; };
            pj_q_   = (float*) take_a((size_t) maxn_ * 2 * c.q_dim() * 4);
            pj_k_   = (float*) take_a((size_t) maxn_ * c.kv_dim() * 4);
            pj_v_   = (float*) take_a((size_t) maxn_ * c.kv_dim() * 4);
            pj_ix_  = (float*) take_a((size_t) maxn_ * as_.ix_width() * 4);
            pj_o_   = (float*) take_a((size_t) maxn_ * c.q_dim() * 4);
            // attn also uses pj_r_ for fwht128(pj_o_, pj_r_) - place after pj_o_ inside QSA union slice (non-overlapping with pj_o_)
            if (!attn_scratch_assign(as_, maxn_, max_ctx_, take_a(asc), asc_)) { err = "attn scratch"; return false; }
            // Keep pj_r_ safely disjoint from pj_o_: reserve maxn_ * val_dim after pj_o_ in QSA layout as well
            // (pj_r_ in GDN layout starts at conv+val+2*hv+val = 8192+4096+64+4096 = 16448 floats; QSA pj_q+k+v+ix+o = 8192+512+512+640+4096 = 13952 floats < 16448!)
        } else {
            pj_qkv_ = (float*) take((size_t) maxn_ * c.conv_dim() * 4);
            pj_z_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            pj_a_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
            pj_b_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
            pj_y_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            pj_q_ = (float*) take((size_t) maxn_ * 2 * c.q_dim() * 4);
            pj_k_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
            pj_v_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
            pj_ix_ = (float*) take((size_t) maxn_ * as_.ix_width() * 4);
            pj_o_ = (float*) take((size_t) maxn_ * c.q_dim() * 4);
            pj_r_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            gdn_assign_scratch(take(gsc));
            if (!attn_scratch_assign(as_, maxn_, max_ctx_, take(asc), asc_)) { err = "attn scratch"; return false; }
        }
        if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), dec_)) { err = "attn decode buffers"; return false; }
        if (!attn_win_dev_assign(as_, take(attn_win_dev_bytes(as_)), win_)) { err = "attn window buffers"; return false; }
        wst_.assign(KW_, nullptr); wev_.assign(KW_, nullptr); wg_.assign(KW_, {}); wa_.assign(KW_, {}); wd_.assign(KW_, {});
        if (KW_ > 0) MX_CK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), err);
        for (int k = 0; k < KW_; ++k) {
            MX_CK(cudaStreamCreateWithFlags(&wst_[k], cudaStreamNonBlocking), err);
            MX_CK(cudaEventCreateWithFlags(&wev_[k], cudaEventDisableTiming), err);
            if (!gdn_scratch_assign(gs_, 1, take(gdn_scratch_bytes(gs_, 1)), wg_[k])) { err = "gdn worker scratch"; return false; }
            if (!attn_scratch_assign(as_, 1, max_ctx_, take(attn_scratch_bytes(as_, 1, max_ctx_)), wa_[k])) { err = "attn worker scratch"; return false; }
            if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), wd_[k])) { err = "attn worker decode buffers"; return false; }
        }
        int n_attn_seen = 0, np = 0;
        if (ke_) {   // Q4-ELASTIC: 2..5 virtual pools (K, V [, scales] [, elastic ix_pooled]) per attention layer, the first kv_init_cells mapped now
            KvPoolSpec sp[5];
            np = attn_kv_pool_specs_ext(as_, max_ctx_, sp, elastic_ix_);
            std::vector<KvElastic::Pool> pools;
            for (int a = 0; a < n_a + x_a; ++a)   // the Loop's extra attention slots are elastic too
                for (int j = 0; j < np; ++j) pools.push_back({sp[j].per_cell, sp[j].full, sp[j].extra});
            if (!ke_->init(pools, kv_init_eff, err)) return false;
            for (int k = 1; k < S_; ++k) {   // one KvElastic per extra slot: its own virtual pools, grown with that slot's context only
                std::vector<KvElastic::Pool> pk;
                for (int a = 0; a < n_a; ++a)
                    for (int j = 0; j < np; ++j) pk.push_back({sp[j].per_cell, sp[j].full, sp[j].extra});
                if (!kes_[k]->init(pk, kv_init_eff, err)) return false;
            }
        }
        gdn_l2_base_ = nullptr;
        gdn_l2_bytes_ = 0;
        l2_pin_stream_ = nullptr;
        auto assign_gdn_s = [&](GdnState& st) {
            if (use_gdn_bf16_) { st.S = nullptr; st.S_bf16 = (uint16_t*) take(gdn_st_b); }
            else { st.S = (float*) take(gdn_st_b); st.S_bf16 = nullptr; }
        };
        int n_attn_radix0 = 0;
        for (int il = 0; il < nl; ++il) {
            if (!c.is_full[il]) {
                G& g = gdn_[il];
                assign_gdn_s(g.st);
                if (g.st.S) {   // the Blackwell L2 window covers the f32 state (a BF16 state is the Strix Halo's)
                    if (!gdn_l2_base_) gdn_l2_base_ = g.st.S;
                    gdn_l2_bytes_ = static_cast<size_t>(reinterpret_cast<uint8_t*>(g.st.S) + gdn_state_bytes(gs_) - reinterpret_cast<uint8_t*>(gdn_l2_base_));
                }
                g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                float* ssm_a = (float*) take((size_t) gs_.hv * 4);
                const GdnLayer& L = m.layers[il].gdn;
                gdn_ssm_a_from_alog(L.A_log, ssm_a, gs_.hv, 0);
                g.w = GdnWeights{L.conv, ssm_a, L.dt_bias, L.norm};
                if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_, max_ver_n_)), g.vb, max_ver_n_)) { err = "gdn verify"; return false; }
            } else {
                A& a = attn_[il];
                if (radix_arena_.active()) {
                    if (!attn_state_assign_paged(as_, max_ctx_, take(attn_state_bytes_paged_meta(as_, max_ctx_)),
                                                 radix_arena_.layer_pools(n_attn_radix0), radix_arena_.n_pools_per_layer(),
                                                 radix_arena_.slot_page_table(0), a.st)) { err = "attn state (paged)"; return false; }
                    ++n_attn_radix0;
                } else if (ke_) {
                    uint8_t* pl[5];
                    for (int j = 0; j < np; ++j) pl[j] = ke_->pool(n_attn_seen * np + j);
                    const bool aok = elastic_ix_
                        ? attn_state_assign_ext_ix(as_, max_ctx_, take(attn_state_bytes_ext_ix(as_, max_ctx_)), pl, np, kv_init_eff, a.st)
                        : attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, a.st);
                    if (!aok) { err = "attn state"; return false; }
                    ++n_attn_seen;
                } else if (!attn_state_assign(as_, slot0_ctx, take(attn_state_bytes(as_, slot0_ctx)), a.st)) { err = "attn state"; return false; }
                float* gam = (float*) take((size_t) (2 * as_.hd + 2 * as_.ixd) * 4);
                const AttnLayer& L = m.layers[il].attn;
                attn_gamma_1pw(L.q_norm, gam, as_.hd, 0);
                attn_gamma_1pw(L.k_norm, gam + as_.hd, as_.hd, 0);
                attn_gamma_1pw(L.ix_q_ln, gam + 2 * as_.hd, as_.ixd, 0);
                attn_gamma_1pw(L.ix_k_ln, gam + 2 * as_.hd + as_.ixd, as_.ixd, 0);
                a.w = AttnWeights{gam, gam + as_.hd, gam + 2 * as_.hd, gam + 2 * as_.hd + as_.ixd};
                if (!attn_verify_assign(as_, take(attn_verify_bytes(as_, max_ver_n_)), a.vb, max_ver_n_)) { err = "attn verify"; return false; }
            }
        }
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) {
                const int sl = il + p * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    assign_gdn_s(g.st);
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                    if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_, max_ver_n_)), g.vb, max_ver_n_)) { err = "gdn verify"; return false; }
                } else {
                    A& a = attn_[sl];
                    if (ke_) {
                        uint8_t* pl[5];
                        for (int j = 0; j < np; ++j) pl[j] = ke_->pool(n_attn_seen * np + j);
                        const bool aok = elastic_ix_
                            ? attn_state_assign_ext_ix(as_, max_ctx_, take(attn_state_bytes_ext_ix(as_, max_ctx_)), pl, np, kv_init_eff, a.st)
                            : attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, a.st);
                        if (!aok) { err = "attn state"; return false; }
                        ++n_attn_seen;
                    } else if (!attn_state_assign(as_, slot0_ctx, take(attn_state_bytes(as_, slot0_ctx)), a.st)) { err = "attn state"; return false; }
                    a.w = attn_[il].w;
                    if (!attn_verify_assign(as_, take(attn_verify_bytes(as_, max_ver_n_)), a.vb, max_ver_n_)) { err = "attn verify"; return false; }
                }
            }
        for (int k = 1; k < S_; ++k) {   // the batch slots 1..S-1: the same layers again, no verify buffers (T_ == 1 here: no Loop)
            int n_seen = 0;
            for (int il = 0; il < nl; ++il) {
                const int sl = il + k * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    assign_gdn_s(g.st);
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                } else {
                    A& a = attn_[sl];
                    if (radix_arena_.active()) {
                        if (!attn_state_assign_paged(as_, max_ctx_, take(attn_state_bytes_paged_meta(as_, max_ctx_)),
                                                     radix_arena_.layer_pools(n_seen), radix_arena_.n_pools_per_layer(),
                                                     radix_arena_.slot_page_table(k), a.st)) { err = "attn state (slot paged)"; return false; }
                        ++n_seen;
                    } else if (ke_) {
                        uint8_t* pl[5];
                        for (int j = 0; j < np; ++j) pl[j] = kes_[k]->pool(n_seen * np + j);
                        const bool aok = elastic_ix_
                            ? attn_state_assign_ext_ix(as_, max_ctx_, take(attn_state_bytes_ext_ix(as_, max_ctx_)), pl, np, kv_init_eff, a.st)
                            : attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, a.st);
                        if (!aok) { err = "attn state (slot)"; return false; }
                        ++n_seen;
                    } else if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state (slot)"; return false; }
                    a.w = attn_[il].w;
                }
            }
        }
        if (sgf_on_) {
            sgf_.resize(nl);
            int first_sgf = -1;
            for (int il = 0; il < nl; ++il) {
                if (c.is_full[il]) {
                    if (!sgf_layer_init(sgf_[il], as_, sgf_cfg_, 1.0e7, own_, err)) return false;
                    if (first_sgf < 0) first_sgf = il;
                }
            }
            if (first_sgf >= 0) {
                cudaMemsetAsync(pj_q_, 0, (size_t)2 * c.q_dim() * 4, own_);
                cudaMemsetAsync(pj_k_, 0, (size_t)c.kv_dim() * 4, own_);
                cudaMemsetAsync(pj_v_, 0, (size_t)c.kv_dim() * 4, own_);
                if (!sgf_prepare_decode_step(sgf_[first_sgf], 0, own_, err) ||
                    !sgf_attn_decode_dev(sgf_[first_sgf], attn_[first_sgf].w, pj_q_, pj_k_, pj_v_, pj_o_, own_, err)) {
                    return false;
                }
                sgf_layer_reset(sgf_[first_sgf], own_);
            }
        }
        MX_CK(cudaDeviceSynchronize(), err);
        // Blackwell Stage 3: build static device pointer tables for single-stream graph-capturable batched serving (C1..C64)
        batch_dev_ok_ = false;
        if (S_ > 1 && T_ == 1 && bw::batch_graph_on(device_)) {
            const int kvf = attn_kv_format();
            const bool fmt_ok = (kvf == kKvFp16 || kvf == kKvInt8 || kvf == kKvFp8);
            if (fmt_ok) {
                std::vector<float*> h_gdn_S(static_cast<size_t>(nl_) * S_, nullptr);
                std::vector<float*> h_gdn_hist(static_cast<size_t>(nl_) * S_, nullptr);
                std::vector<AttnState> h_attn_st(static_cast<size_t>(nl_) * S_);
                for (int il = 0; il < nl_; ++il) {
                    for (int k = 0; k < S_; ++k) {
                        const int sl = il + k * nl_;
                        h_gdn_S[static_cast<size_t>(il) * S_ + k] = gdn_[sl].st.S;
                        h_gdn_hist[static_cast<size_t>(il) * S_ + k] = gdn_[sl].st.hist;
                        h_attn_st[static_cast<size_t>(il) * S_ + k] = attn_[sl].st;
                    }
                }
                const bool bok =
                    cudaMalloc(&d_gdn_S_tab_, h_gdn_S.size() * sizeof(float*)) == cudaSuccess &&
                    cudaMalloc(&d_gdn_hist_tab_, h_gdn_hist.size() * sizeof(float*)) == cudaSuccess &&
                    cudaMalloc(&d_attn_st_tab_, h_attn_st.size() * sizeof(AttnState)) == cudaSuccess &&
                    cudaMalloc(&d_bslot_, static_cast<size_t>(std::max(64, S_)) * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&d_bpos_, static_cast<size_t>(std::max(64, S_)) * sizeof(int32_t)) == cudaSuccess &&
                    cudaMemcpy(d_gdn_S_tab_, h_gdn_S.data(), h_gdn_S.size() * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(d_gdn_hist_tab_, h_gdn_hist.data(), h_gdn_hist.size() * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(d_attn_st_tab_, h_attn_st.data(), h_attn_st.size() * sizeof(AttnState), cudaMemcpyHostToDevice) == cudaSuccess;
                if (bok) {
                    batch_kv_fmt_ = kvf;
                    batch_dev_ok_ = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(0, 64, own_, err)) return false;
            MX_CK(cudaStreamSynchronize(own_), err);
        }
        // warm-up of the graph-capturable decode kernels (lazy attributes / statics must not first run inside a stream capture)
        {
            int first = -1;
            for (int il = 0; il < nl && first < 0; ++il) if (c.is_full[il]) first = il;
            if (first >= 0) {
                cudaMemset(pj_q_, 0, (size_t) 2 * c.q_dim() * 4); cudaMemset(pj_k_, 0, (size_t) c.kv_dim() * 4); cudaMemset(pj_v_, 0, (size_t) c.kv_dim() * 4);
                cudaMemset(pj_ix_, 0, (size_t) as_.ix_width() * 4);
                attn_decode_set_pos(as_, dec_, 0, own_);
                if (!attn_decode_dev(as_, attn_[first].w, attn_[first].st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, err)) {
                    std::fprintf(stderr, "q4lite: graph-capturable attention decode unavailable (%s): attention layers stay eager\n", err.c_str());
                    err.clear();
                    cudaGetLastError();
                    dec_ok_ = false;
                } else {
                    MX_CK(cudaDeviceSynchronize(), err);
                }
                // the window kernels (n = 2..4, 8, 12, 16), eagerly once: verify + commit of one GDN and one attention layer
                int gfirst = -1;
                for (int il = 0; il < nl && gfirst < 0; ++il) if (!c.is_full[il]) gfirst = il;
                const int32_t one = 1;
                cudaMemcpy(gsc_.keep, &one, 4, cudaMemcpyHostToDevice);
                cudaMemset(pj_qkv_, 0, (size_t) max_ver_n_ * c.conv_dim() * 4);
                cudaMemset(pj_z_, 0, (size_t) max_ver_n_ * c.val_dim() * 4);
                cudaMemset(pj_a_, 0, (size_t) max_ver_n_ * gs_.hv * 4);
                cudaMemset(pj_b_, 0, (size_t) max_ver_n_ * gs_.hv * 4);
                cudaMemset(pj_q_, 0, (size_t) max_ver_n_ * 2 * c.q_dim() * 4);
                cudaMemset(pj_k_, 0, (size_t) max_ver_n_ * c.kv_dim() * 4);
                cudaMemset(pj_v_, 0, (size_t) max_ver_n_ * c.kv_dim() * 4);
                cudaMemset(pj_ix_, 0, (size_t) max_ver_n_ * as_.ix_width() * 4);
                // REVIEW-NV M6a: n = 2..4 as in 0.1.75.1 (the MTP K=2 / 3 windows); 8, 12, 16 (and 32 / 64) only when STRATA_NV_Q4 is on for this card
                // or when DFlash2 was explicitly selected (`opt.warm_df2_windows`).  A failure above 4 turns off only the windows above 4.
                std::vector<int> warm_ns = {2, 3, 4};
                if (bw::enabled(device_) || r9700::enabled(device_) || opt.warm_df2_windows) {
                    for (int n : {8, 12, 16}) warm_ns.push_back(n);
                    if (bw::enabled(device_)) {
                        if (max_ver_n_ >= 32) warm_ns.push_back(32);
                        if (max_ver_n_ >= 64) warm_ns.push_back(64);
                    }
                }
                for (int n : warm_ns) {
                    if (!win_ok_ || (n > 4 && !win_wide_ok_)) break;
                    std::string e2;
                    attn_win_set_pos(as_, win_, 8, n, own_);
                    bool ok = attn_window_dev(as_, attn_[first].w, attn_[first].st, asc_, win_, attn_[first].vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, e2);
                    if (ok && gfirst >= 0) {
                        G& g = gdn_[gfirst];
                        ok = gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, own_, e2) &&
                             gdn_commit_dev(gs_, g.w, g.st, gsc_, g.vb, n, gsc_.keep, own_, e2);
                    }
                    if (ok) ok = attn_window_commit_dev(as_, attn_[first].w, attn_[first].st, win_, attn_[first].vb, n, gsc_.keep, own_, e2);
                    cudaDeviceSynchronize();
                    if (!ok || cudaGetLastError() != cudaSuccess) {
                        if (n > 4) {
                            std::fprintf(stderr, "q4lite: graph-capturable verify windows above 4 tokens unavailable (n=%d: %s); 2..4 stay\n", n, e2.c_str());
                            win_wide_ok_ = false;
                        } else {
                            std::fprintf(stderr, "q4lite: graph-capturable verify windows unavailable (%s)\n", e2.c_str());
                            win_ok_ = false;
                        }
                    }
                }
            }
        }
        reset();
        MX_CK(cudaDeviceSynchronize(), err);
        return true;
    }

    bool dec_ok_ = true;   // the device-position decode attention passed its warm-up
    bool win_ok_ = true;   // the window kernels (n = 2..4) passed their warm-up
    bool win_wide_ok_ = true;   // the window kernels above 4 tokens passed theirs (warmed only with STRATA_NV_Q4 on)
    void destroy() override {
        if (d_gdn_S_tab_) { cudaFree(d_gdn_S_tab_); d_gdn_S_tab_ = nullptr; }
        if (d_gdn_hist_tab_) { cudaFree(d_gdn_hist_tab_); d_gdn_hist_tab_ = nullptr; }
        if (d_attn_st_tab_) { cudaFree(d_attn_st_tab_); d_attn_st_tab_ = nullptr; }
        if (d_bslot_) { cudaFree(d_bslot_); d_bslot_ = nullptr; }
        if (d_bpos_) { cudaFree(d_bpos_); d_bpos_ = nullptr; }
        batch_dev_ok_ = false;
        for (auto& st : sgf_) sgf_layer_free(st);
        sgf_.clear();
        sgf_on_ = false;
        reh_active_ = false;
        sgf_sink_flags_ = nullptr;
        radix_arena_.destroy();
        if (arena_) { cudaDeviceSynchronize(); cudaFree(arena_); arena_ = nullptr; }
        pool_stop();
        if (own_) { cudaStreamDestroy(own_); own_ = nullptr; }
        for (cudaStream_t& w : wst_) if (w) { cudaStreamDestroy(w); w = nullptr; }
        for (cudaEvent_t& e : wev_) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
        if (global_) { attn_global_release(); global_ = false; }
    }

    void reset() override {
        if (!m_) return;
        for (size_t il = 0; il < gdn_.size(); ++il) {
            if (gdn_state_present(gdn_[il].st)) { gdn_state_reset(gs_, gdn_[il].st, 0); gdn_[il].pending = false; gdn_[il].vb.n = 0; }
            if (attn_state_present(attn_[il].st)) { attn_state_reset(as_, attn_[il].st, 0); attn_[il].vb.n = 0; }
            pos_[il] = 0;
        }
        if (sgf_on_) {
            for (int il = 0; il < nl_; ++il) {
                if (m_->cfg.is_full[il]) sgf_layer_reset(sgf_[il], 0);
            }
        }
        if (radix_arena_.active()) {
            for (int k = 0; k < S_; ++k) radix_arena_.release_slot(k, own_);
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
        for (KvElastic* k : kes_) if (k) k->shrink_to_initial();   // a new context: the KV chunks above the first cells go back to the experts
    }

    // ---- batch slots (--parallel): every slot has its own recurrent state, conv history, KV and indexer state
    int slots() const override { return S_; }
    void set_slot(int k) override { slot_ = std::max(0, std::min(k, S_ - 1)); base_ = slot_ * nl_ * T_; }
    void reset_slot(int k) override {
        if (!m_ || k < 0 || k >= S_) return;
        const int lo = k * nl_ * T_, hi = lo + nl_ * T_;
        for (int i = lo; i < hi; ++i) {
            if (gdn_state_present(gdn_[i].st)) { gdn_state_reset(gs_, gdn_[i].st, 0); gdn_[i].pending = false; gdn_[i].vb.n = 0; }
            if (attn_state_present(attn_[i].st)) { attn_state_reset(as_, attn_[i].st, 0); attn_[i].vb.n = 0; }
            pos_[i] = 0;
        }
        if (k == 0 && sgf_on_) {
            for (int il = 0; il < nl_; ++il) {
                if (m_->cfg.is_full[il]) sgf_layer_reset(sgf_[il], 0);
            }
        }
        if (radix_arena_.active()) radix_arena_.release_slot(k, own_);
        cudaDeviceSynchronize();
        if (k == 0) verify_mode_ = false;
        if (k < static_cast<int>(kes_.size()) && kes_[k]) kes_[k]->shrink_to_initial();
    }
    // Blackwell Stage 3: single-stream graph-capturable batched serving (C1..C64, Defect B8 fix)
    bool batch_graph_ok() const override { return batch_dev_ok_ && m_ != nullptr; }
    bool batch_prepare_dev(const int* slots_of, const int* pos_of, int B, cudaStream_t s, std::string& err) override {
        if (!batch_dev_ok_ || B < 1 || B > std::max(64, S_)) { err = "batch_prepare_dev: unavailable or B out of range"; return false; }
        if (cudaMemcpyAsync(d_bslot_, slots_of, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_bpos_, pos_of, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "batch_prepare_dev: H2D failed";
            return false;
        }
        return true;
    }
    bool gdn_batch_dev(int il, const float* x, const float* xr, int B, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (!batch_dev_ok_ || B < 1 || B > maxn_) { err = "gdn_batch_dev: out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, B, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, B, pj_z_, c.val_dim(), s);
        if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else if (B <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, B, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, B, pj_b_, s); }
        gpu::bw_gdn_batch_step(gs_, gdn_[il].w, d_gdn_S_tab_ + static_cast<size_t>(il) * S_,
                               d_gdn_hist_tab_ + static_cast<size_t>(il) * S_, d_bslot_, B,
                               pj_qkv_, pj_z_, pj_a_, pj_b_, gsc_.h, gsc_.gate, gsc_.beta, pj_y_, s);
        L::fwht128(pj_y_, pj_r_, B, c.val_dim(), s);
        gemv_dense(W.out, pj_r_, B, y, D_, s);
        return true;
    }
    bool attn_batch_dev(int il, const float* x, const float* xr, int B, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void)x;
        if (!batch_dev_ok_ || B < 1 || B > maxn_) { err = "attn_batch_dev: out of range"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, B, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, B, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, B, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, B, pj_ix_, as_.ix_width(), s);
        if (!gpu::bw_attn_batch_step(as_, attn_[il].w, d_attn_st_tab_ + static_cast<size_t>(il) * S_, batch_kv_fmt_, max_ctx_,
                                     asc_, d_bslot_, d_bpos_, B, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s)) {
            err = "attn_batch_dev: unsupported KV format";
            return false;
        }
        L::fwht128(pj_o_, pj_r_, B, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, B, y, D_, s);
        return true;
    }
    void batch_committed(const int* slots_of, const int* pos_of, int B) override {
        for (int r = 0; r < B; ++r) {
            const int base_r = slots_of[r] * nl_ * T_;
            for (int il = 0; il < nl_; ++il) pos_[il + base_r] = pos_of[r] + 1;
        }
    }

    // one decode token per row r of x [B][D]: row r belongs to slot slots[r] at position pos[r].  The projections run once over the B rows (the weights are read once);
    // only the recurrences / attention run per slot, on that slot's state (the kernels of the single-slot path, N = 1: the same arithmetic as a lone request)
    bool gdn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        if (batch_dev_ok_ && B >= 2 && B <= 64) {
            if (!batch_prepare_dev(slots_of, pos_of, B, s, err)) return false;
            if (!gdn_batch_dev(il, x, xr, B, y, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
            return true;
        }
        namespace L = strata::ling32::gpu;
        if (B < 1 || B > maxn_) { err = "gdn_batch: B out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, B, pj_qkv_, c.conv_dim(), s);
        if (!(use_halo_ && B >= 16 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n &&
              gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, B, pj_z_, c.val_dim(), s)))
            gemv_dense(W.z, xr, B, pj_z_, c.val_dim(), s);
        if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else if (B <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, B, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, B, pj_b_, s); }
        if (use_batched_ && B > 1) {
            std::vector<const GdnState*> sts(static_cast<size_t>(B));
            for (int r = 0; r < B; ++r) {
                const int sl = il + slots_of[r] * nl_ * T_;
                G& g = gdn_[sl];
                if (!gdn_state_present(g.st)) { err = "gdn_batch: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
                sts[static_cast<size_t>(r)] = &g.st;
            }
            if (!gdn_run_batch(gs_, gdn_[il].w, sts.data(), B, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, pj_y_, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
        } else if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                G& g = gdn_[sl];
                if (!gdn_state_present(g.st)) { e = "gdn_batch: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
                if (!gdn_run(gs_, g.w, g.st, k >= 0 ? wg_[k] : gsc_, pj_qkv_ + static_cast<size_t>(r) * c.conv_dim(), pj_z_ + static_cast<size_t>(r) * c.val_dim(), pj_a_ + static_cast<size_t>(r) * gs_.hv,
                             pj_b_ + static_cast<size_t>(r) * gs_.hv, 1, pj_y_ + static_cast<size_t>(r) * c.val_dim(), st, e)) return false;
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        if (!(use_halo_ && B >= 16 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n &&
              gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, B, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, B, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, B, y, D_, s);
        }
        return true;
    }
    bool attn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        if (batch_dev_ok_ && B >= 2 && B <= 64) {
            if (!batch_prepare_dev(slots_of, pos_of, B, s, err)) return false;
            if (!attn_batch_dev(il, x, xr, B, y, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
            return true;
        }
        namespace L = strata::ling32::gpu;
        (void) x;
        if (B < 1 || B > maxn_) { err = "attn_batch: B out of range"; return false; }
        if (radix_arena_.active()) {
            for (int r = 0; r < B; ++r) {
                if (!radix_arena_.ensure_slot_cells(slots_of[r], pos_of[r] + 1, s, err)) return false;
            }
        }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, B, pj_q_, 2 * c.q_dim(), s);
        const bool reuse_b = use_halo_ && B >= 16 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n;
        if (!(reuse_b && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, B, pj_k_, c.kv_dim(), s)))
            gemv_dense(W.k, xr, B, pj_k_, c.kv_dim(), s);
        if (!(reuse_b && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, B, pj_v_, c.kv_dim(), s)))
            gemv_dense(W.v, xr, B, pj_v_, c.kv_dim(), s);
        if (!(reuse_b && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, B, pj_ix_, as_.ix_width(), s)))
            gemv_dense(W.ix_qk, xr, B, pj_ix_, as_.ix_width(), s);
        if (use_batched_ && B > 1) {
            std::vector<const AttnState*> sts(static_cast<size_t>(B));
            for (int r = 0; r < B; ++r) {
                const int sl = il + slots_of[r] * nl_ * T_;
                A& a = attn_[sl];
                if (!attn_state_present(a.st)) { err = "attn_batch: layer " + std::to_string(il) + " is not an attention layer"; return false; }
                if (pos_of[r] != pos_[sl]) { err = "attn_batch: slot " + std::to_string(slots_of[r]) + " position " + std::to_string(pos_of[r]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
                sts[static_cast<size_t>(r)] = &a.st;
            }
            if (!attn_decode_batch_slots(as_, attn_[il].w, sts.data(), asc_, pj_q_, pj_k_, pj_v_, pj_ix_, B, pos_of, pj_o_, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
        } else if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                A& a = attn_[sl];
                if (!attn_state_present(a.st)) { e = "attn_batch: layer " + std::to_string(il) + " is not an attention layer"; return false; }
                if (pos_of[r] != pos_[sl]) { e = "attn_batch: slot " + std::to_string(slots_of[r]) + " position " + std::to_string(pos_of[r]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
                const float* qp = pj_q_ + static_cast<size_t>(r) * 2 * c.q_dim();
                const float* kp = pj_k_ + static_cast<size_t>(r) * c.kv_dim();
                const float* vp = pj_v_ + static_cast<size_t>(r) * c.kv_dim();
                const float* ip = pj_ix_ + static_cast<size_t>(r) * as_.ix_width();
                float* op = pj_o_ + static_cast<size_t>(r) * c.q_dim();
                if (dec_ok_) {   // the same kernels as the single request's graph decode (device position record per worker)
                    const AttnDecodeDev& dd = k >= 0 ? wd_[k] : dec_;
                    attn_decode_set_pos(as_, dd, pos_of[r], st);
                    if (!attn_decode_dev(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, dd, qp, kp, vp, ip, op, st, e)) return false;
                } else if (!attn_run(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, qp, kp, vp, ip, 1, pos_of[r], op, st, e, opt_, nullptr)) {
                    return false;
                }
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        if (!(reuse_b && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, B, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, B, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, B, y, D_, s);
        }
        return true;
    }

    bool gdn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (N < 1 || N > maxn_) { err = "gdn_seg: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, N, pj_qkv_, c.conv_dim(), s);
        const bool reuse_s = use_halo_ && N >= 16 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        if (!(reuse_s && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, N, pj_z_, c.val_dim(), s)))
            gemv_dense(W.z, xr, N, pj_z_, c.val_dim(), s);
        if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else if (N <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s); }
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            G& g = gdn_[sl];
            if (!gdn_state_present(g.st)) { err = "gdn_seg: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
            if (g.pending) { err = "gdn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_ + r * c.conv_dim(), pj_z_ + r * c.val_dim(), pj_a_ + r * gs_.hv, pj_b_ + r * gs_.hv, nn[j], pj_y_ + r * c.val_dim(), s, err)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        if (!(reuse_s && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, N, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, N, y, D_, s);
        }
        return true;
    }
    bool attn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (N < 1 || N > maxn_) { err = "attn_seg: N out of range"; return false; }
        if (radix_arena_.active()) {
            for (int j = 0; j < nseg; ++j) {
                if (!radix_arena_.ensure_slot_cells(slots_of[j], pos_of[j] + nn[j], s, err)) return false;
            }
        }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, N, pj_q_, 2 * c.q_dim(), s);
        const bool reuse_s = use_halo_ && N >= 16 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        if (!(reuse_s && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, N, pj_k_, c.kv_dim(), s)))
            gemv_dense(W.k, xr, N, pj_k_, c.kv_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, N, pj_v_, c.kv_dim(), s)))
            gemv_dense(W.v, xr, N, pj_v_, c.kv_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, N, pj_ix_, as_.ix_width(), s)))
            gemv_dense(W.ix_qk, xr, N, pj_ix_, as_.ix_width(), s);
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            A& a = attn_[sl];
            if (!attn_state_present(a.st)) { err = "attn_seg: layer " + std::to_string(il) + " is not an attention layer"; return false; }
            if (a.pending) { err = "attn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            if (pos_of[j] != pos_[sl]) { err = "attn_seg: slot " + std::to_string(slots_of[j]) + " position " + std::to_string(pos_of[j]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!attn_run(as_, a.w, a.st, asc_, pj_q_ + r * 2 * c.q_dim(), pj_k_ + r * c.kv_dim(), pj_v_ + r * c.kv_dim(), pj_ix_ + r * as_.ix_width(), nn[j], pos_of[j], pj_o_ + r * c.q_dim(), s, err, opt_, nullptr)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        if (!(reuse_s && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, N, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool gdn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_ + base_;   // the state slot of the current Loop pass (pass 0: the layer itself) and of the current batch slot
        G& g = gdn_[il];
        if (!gdn_state_present(g.st)) { err = "gdn: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        if (g.pending) {   // an earlier window that was not rolled back: all of it was accepted
            if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
            pos_[il] += pending_n_[il];
            g.pending = false;
        }
        // (no position check for GDN layers: graph decode replays them without the host)
        if (N < 1 || N > maxn_) { err = "gdn: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il % nl_].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_n = (use_halo_ || use_r9700_reuse_) && N >= 16 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        bool gdn_in_fused = false;
        if (!verify_mode_ && N >= 32 && arch::gdn_fuse_in_on(device_)) {
            gdn_in_fused = gpu::dense_gemm_gdn_in_fused(
                W.qkv.p, W.qkv.code, W.qkv.rows, W.z.p, W.z.code, W.z.rows,
                W.a, W.b, gs_.hv, D_, xr, x, N, pj_qkv_, pj_z_, pj_a_, pj_b_,
                arch::gdn_fuse_in_exact(), s);
        }
        if (!gdn_in_fused) {
            gemv_dense(W.qkv, xr, N, pj_qkv_, c.conv_dim(), s);
            if (!(reuse_n && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, N, pj_z_, c.val_dim(), s)))
                gemv_dense(W.z, xr, N, pj_z_, c.val_dim(), s);
            if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
            else if (N <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
            else {
                if (!gpu::gemv_f32_r9700(W.a, gs_.hv, D_, x, N, pj_a_, s)) L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s);
                if (!gpu::gemv_f32_r9700(W.b, gs_.hv, D_, x, N, pj_b_, s)) L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s);
            }
        }
        if (verify_mode_ && N <= kGdnVerifyMax) {
            if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            g.pending = true;
            pending_n_[il] = N;
        } else {
            if (verify_mode_) { err = "gdn: a verify window holds at most 16 tokens"; return false; }
            const uint16_t* y16 = nullptr;
            const bool out_code_ok = W.out.code == 4 || W.out.code == 5 || W.out.code == 6 || W.out.code == 8;
            if (reuse_n && gpu::g_pf_i8_dense > 0 && out_code_ok && N >= 64 && (N & 63) == 0 &&
                gdn_run_prefill_y16(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, y16, s, err)) {
                pos_[il] = pos0 + N;
                if (gpu::dense_gemm_fwht_h16(W.out.p, W.out.code, W.out.rows, W.out.cols, y16, N, y, D_, s)) return true;
                err = "gdn: dense_gemm_fwht_h16 failed after gdn_run_prefill_y16";
                return false;
            }
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            pos_[il] = pos0 + N;
        }
        if (!(reuse_n && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, N, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);   // out_proj is stored in the FWHT-128 domain on K
            gemv_dense(W.out, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool attn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        const int raw_il = il % nl_;
        il += pass_ * nl_ + base_;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        if (a.pending) { a.pending = false; pos_[il] += pending_n_[il]; }   // previous window accepted in full
        if (pos0 != pos_[il]) { err = "attn: position " + std::to_string(pos0) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[il]) + " (after graph decode steps call set_decode_pos for each token)"; return false; }
        if (N < 1 || N > maxn_) { err = "attn: N out of range"; return false; }
        const AttnLayer& W = m_->layers[raw_il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, N, pj_q_, 2 * c.q_dim(), s);
        const bool reuse_n = (use_halo_ || use_r9700_reuse_) && N >= 16 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        if (!(reuse_n && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, N, pj_k_, c.kv_dim(), s)))
            gemv_dense(W.k, xr, N, pj_k_, c.kv_dim(), s);
        if (!(reuse_n && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, N, pj_v_, c.kv_dim(), s)))
            gemv_dense(W.v, xr, N, pj_v_, c.kv_dim(), s);
        if (sgf_on_ && slot_ == 0 && !reh_active_) {
            if (!sgf_attn_run(sgf_[raw_il], a.w, pj_q_, pj_k_, pj_v_, N, sgf_sink_flags_, pj_o_, s, err)) return false;
            pos_[il] = pos0 + N;
            if (!(reuse_n && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, N, y, D_, s))) {
                L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
                gemv_dense(W.o, pj_r_, N, y, D_, s);
            }
            return true;
        }
        if (sgf_on_ && reh_active_) {
            const int c_lo = std::max(pos0, reh_off_);
            const int c_hi = std::min(pos0 + N, reh_off_ + reh_len_);
            if (c_hi > c_lo) {
                const float orig_p = reh_orig_pos_ + static_cast<float>(c_lo - reh_off_);
                if (!sgf_capture_to_recall(sgf_[raw_il], a.w, pj_k_, pj_v_, N, c_lo - pos0, c_hi - c_lo, orig_p, s, err)) return false;
            }
        }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(slot_, pos0 + N, s, err)) return false;
        }
        if (!(reuse_n && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, N, pj_ix_, as_.ix_width(), s)))
            gemv_dense(W.ix_qk, xr, N, pj_ix_, as_.ix_width(), s);
        const bool vm = verify_mode_ && N <= kAttnVerifyMax;
        if (verify_mode_ && !vm) { err = "attn: a verify window holds at most 16 tokens"; return false; }
        if (!attn_run(as_, a.w, a.st, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, N, pos0, pj_o_, s, err, opt_, vm ? &a.vb : nullptr)) return false;
        if (vm) { a.pending = true; pending_n_[il] = N; } else pos_[il] = pos0 + N;
        if (!(reuse_n && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, N, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool decode_graph_ok() const override { return m_ != nullptr && !verify_mode_ && (dec_ok_ || (sgf_on_ && slot_ == 0 && !reh_active_)); }
    void set_decode_active_blocks(int64_t active_blocks) override { decode_active_blocks_ = active_blocks; }

    // the position of the next decode token goes to the device (one 1-thread kernel); the host trackers move to the position after it
    bool set_decode_pos(int pos, cudaStream_t s, std::string& err) override {
        if (!m_ || pos < 0 || (!(sgf_on_ && slot_ == 0 && !reh_active_) && pos >= max_ctx_)) { err = "set_decode_pos: position out of range (max_ctx " + std::to_string(max_ctx_) + ")"; return false; }
        if (bw::l2_on(device_) && gdn_l2_base_ && gdn_l2_bytes_ > 0 && l2_pin_stream_ != s) {
            bw::configure_blackwell_l2_window(s, gdn_l2_base_, gdn_l2_bytes_, device_);
            l2_pin_stream_ = s;
        }
        if (sgf_on_ && slot_ == 0 && !reh_active_) {
            const uint8_t sf = sgf_sink_flags_ ? sgf_sink_flags_[0] : 0;
            for (int il = 0; il < nl_; ++il) {
                if (m_->cfg.is_full[il]) {
                    if (!sgf_prepare_decode_step(sgf_[il], sf, s, err)) return false;
                }
            }
            for (int il = base_; il < base_ + nl_ * T_; ++il) pos_[il] = pos + 1;
            return true;
        }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(slot_, pos + 1, s, err)) return false;
        }
        attn_decode_set_pos(as_, dec_, pos, s);
        for (int il = base_; il < base_ + nl_ * T_; ++il) pos_[il] = pos + 1;
        return true;
    }

    // attn() for N = 1 at the device position: capturable (see q4_attn.hpp), the host position argument is gone
    bool attn_decode(int il, const float* x, const float* xr, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        const int raw_il = il % nl_;
        A& a = attn_[il + base_];
        if (!attn_state_present(a.st)) { err = "attn_decode: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[raw_il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        gemv_dense(W.q, xr, 1, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, 1, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, 1, pj_v_, c.kv_dim(), s);
        if (sgf_on_ && slot_ == 0 && !reh_active_) {
            if (!sgf_attn_decode_dev(sgf_[raw_il], a.w, pj_q_, pj_k_, pj_v_, pj_o_, s, err)) return false;
            L::fwht128(pj_o_, pj_r_, 1, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, 1, y, D_, s);
            return true;
        }
        gemv_dense(W.ix_qk, xr, 1, pj_ix_, as_.ix_width(), s);
        if (!attn_decode_dev(as_, a.w, a.st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err, decode_active_blocks_)) return false;
        L::fwht128(pj_o_, pj_r_, 1, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, 1, y, D_, s);
        return true;
    }

    void set_pass(int p) override { pass_ = p; }

    // ---- graph-capturable speculative windows (see q4_mixers.hpp)
    bool window_graph_ok(int n) const override { return m_ != nullptr && win_ok_ && !(sgf_on_ && slot_ == 0) && n >= 1 && n <= max_ver_n_ && (n <= 4 || win_wide_ok_); }

    bool set_window_pos(int pos, int n, cudaStream_t s, std::string& err) override {
        if (!m_ || n < 1 || n > max_ver_n_ || pos < 0 || pos + n > max_ctx_) { err = "set_window_pos: out of range"; return false; }
        if (bw::l2_on(device_) && gdn_l2_base_ && gdn_l2_bytes_ > 0 && l2_pin_stream_ != s) {
            bw::configure_blackwell_l2_window(s, gdn_l2_base_, gdn_l2_bytes_, device_);
            l2_pin_stream_ = s;
        }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(slot_, pos + n, s, err)) return false;
        }
        attn_win_set_pos(as_, win_, pos, n, s);
        return true;
    }

    bool gdn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!gdn_state_present(g.st)) { err = "gdn_window: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
#if !defined(STRATA_USE_HIP)
        if (n >= bw::win_tc_min_n(device_) && (n <= 16 || bw::exact_mode(device_)) && bw::win_tc_on(device_)) {
            for (int off = 0; off < n; off += 16) {
                const int nb = std::min(16, n - off);
                const float* xr_sub = xr + static_cast<size_t>(off) * D_;
                float* qkv_sub = pj_qkv_ + static_cast<size_t>(off) * c.conv_dim();
                float* z_sub = pj_z_ + static_cast<size_t>(off) * c.val_dim();
                if (gpu::bw_verify_dense_prequant(xr_sub, nb, D_, device_, s)) {
                    if (!gpu::bw_verify_dense_use_x(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, nb, qkv_sub, c.conv_dim(), device_, s))
                        gemv_dense(W.qkv, xr_sub, nb, qkv_sub, c.conv_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, nb, z_sub, c.val_dim(), device_, s))
                        gemv_dense(W.z, xr_sub, nb, z_sub, c.val_dim(), s);
                } else {
                    gemv_dense(W.qkv, xr_sub, nb, qkv_sub, c.conv_dim(), s);
                    gemv_dense(W.z, xr_sub, nb, z_sub, c.val_dim(), s);
                }
            }
        } else
#else
        if (n >= r9700::win_tc_min_n(device_) && n <= 16 && r9700::win_tc_on(device_) && gpu::r9700_verify_dense_prequant(xr, n, D_, device_, s)) {
            if (!gpu::r9700_verify_dense_use_x(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, n, pj_qkv_, c.conv_dim(), device_, s))
                gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, n, pj_z_, c.val_dim(), device_, s))
                gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        } else
#endif
        {
            gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
            gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        }
        if (W.a_bf16 && W.b_bf16) {
            gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
        } else if (n <= 16) {
            gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);   // windows up to 16 rows: the same per-token arithmetic for every n
        } else if (bw::exact_mode(device_)) {
            for (int off = 0; off < n; off += 16) {
                const int nb = std::min(16, n - off);
                gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x + static_cast<size_t>(off) * D_, nb,
                                   pj_a_ + static_cast<size_t>(off) * gs_.hv, pj_b_ + static_cast<size_t>(off) * gs_.hv, s);
            }
        } else {
            L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s);
            L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s);
        }
        if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, s, err)) return false;
        L::fwht128(pj_y_, pj_r_, n, c.val_dim(), s);
        gemv_dense(W.out, pj_r_, n, y, D_, s);
        return true;
    }

    bool attn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
#if !defined(STRATA_USE_HIP)
        if (n >= bw::win_tc_min_n(device_) && (n <= 16 || bw::exact_mode(device_)) && bw::win_tc_on(device_)) {
            for (int off = 0; off < n; off += 16) {
                const int nb = std::min(16, n - off);
                const float* xr_sub = xr + static_cast<size_t>(off) * D_;
                float* q_sub  = pj_q_  + static_cast<size_t>(off) * 2 * c.q_dim();
                float* k_sub  = pj_k_  + static_cast<size_t>(off) * c.kv_dim();
                float* v_sub  = pj_v_  + static_cast<size_t>(off) * c.kv_dim();
                float* ix_sub = pj_ix_ + static_cast<size_t>(off) * as_.ix_width();
                if (gpu::bw_verify_dense_prequant(xr_sub, nb, D_, device_, s)) {
                    if (!gpu::bw_verify_dense_use_x(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, nb, q_sub, 2 * c.q_dim(), device_, s))
                        gemv_dense(W.q, xr_sub, nb, q_sub, 2 * c.q_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, nb, k_sub, c.kv_dim(), device_, s))
                        gemv_dense(W.k, xr_sub, nb, k_sub, c.kv_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, nb, v_sub, c.kv_dim(), device_, s))
                        gemv_dense(W.v, xr_sub, nb, v_sub, c.kv_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, nb, ix_sub, as_.ix_width(), device_, s))
                        gemv_dense(W.ix_qk, xr_sub, nb, ix_sub, as_.ix_width(), s);
                } else {
                    gemv_dense(W.q, xr_sub, nb, q_sub, 2 * c.q_dim(), s);
                    gemv_dense(W.k, xr_sub, nb, k_sub, c.kv_dim(), s);
                    gemv_dense(W.v, xr_sub, nb, v_sub, c.kv_dim(), s);
                    gemv_dense(W.ix_qk, xr_sub, nb, ix_sub, as_.ix_width(), s);
                }
            }
        } else
#else
        if (n >= r9700::win_tc_min_n(device_) && n <= 16 && r9700::win_tc_on(device_) && gpu::r9700_verify_dense_prequant(xr, n, D_, device_, s)) {
            if (!gpu::r9700_verify_dense_use_x(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, n, pj_q_, 2 * c.q_dim(), device_, s))
                gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, n, pj_k_, c.kv_dim(), device_, s))
                gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, n, pj_v_, c.kv_dim(), device_, s))
                gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, n, pj_ix_, as_.ix_width(), device_, s))
                gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        } else
#endif
        {
            gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
            gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
            gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
            gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        }
        if (!attn_window_dev(as_, a.w, a.st, asc_, win_, a.vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        L::fwht128(pj_o_, pj_r_, n, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, n, y, D_, s);
        return true;
    }

    bool commit_window(int n, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {   // slot 0 (and its Loop passes) only: the other slots have no verify buffers
        for (int il = 0; il < nl_ * T_; ++il) {
            if (gdn_state_present(gdn_[il].st)) { if (!gdn_commit_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, keep_dev, s, err)) return false; }
            else if (attn_state_present(attn_[il].st)) { if (!attn_window_commit_dev(as_, attn_[il].w, attn_[il].st, win_, attn_[il].vb, n, keep_dev, s, err)) return false; }
        }
        return true;
    }

    void window_committed(int pos0, int n_keep) override {
        for (int il = 0; il < nl_ * T_; ++il) { pos_[il] = pos0 + n_keep; gdn_[il].pending = false; attn_[il].pending = false; }
    }

    // ---- Blackwell Stage 9: graph-capturable m<=16 tree verify + commit
    bool set_window_tree_dev(const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t s, std::string& err) override {
        if (!m_ || n < 1 || n > kGdnVerifyMax) { err = "set_window_tree_dev: out of range"; return false; }
        if (bw::l2_on(device_) && gdn_l2_base_ && gdn_l2_bytes_ > 0 && l2_pin_stream_ != s) {
            bw::configure_blackwell_l2_window(s, gdn_l2_base_, gdn_l2_bytes_, device_);
            l2_pin_stream_ = s;
        }
        attn_win_set_tree_dev(as_, win_, pos0_dev, d_depth, n, s);
        return true;
    }

    bool gdn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!g.st.S) { err = "gdn_window_tree: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
#if !defined(STRATA_USE_HIP)
        if (n >= bw::win_tc_min_n(device_) && n <= 16 && bw::win_tc_on(device_) && gpu::bw_verify_dense_prequant(xr, n, D_, device_, s)) {
            if (!gpu::bw_verify_dense_use_x(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, n, pj_qkv_, c.conv_dim(), device_, s))
                gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
            if (!gpu::bw_verify_dense_use_x(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, n, pj_z_, c.val_dim(), device_, s))
                gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        } else
#else
        if (n >= r9700::win_tc_min_n(device_) && n <= 16 && r9700::win_tc_on(device_) && gpu::r9700_verify_dense_prequant(xr, n, D_, device_, s)) {
            if (!gpu::r9700_verify_dense_use_x(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, n, pj_qkv_, c.conv_dim(), device_, s))
                gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, n, pj_z_, c.val_dim(), device_, s))
                gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        } else
#endif
        {
            gemv_dense(W.qkv, xr, n, pj_qkv_, c.conv_dim(), s);
            gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        }
        if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
        else if (n <= 16) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s); }
        if (!gdn_verify_tree(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, d_parent, d_gdn_save, d_gdn_load, pj_y_, s, err)) return false;
        L::fwht128(pj_y_, pj_r_, n, c.val_dim(), s);
        gemv_dense(W.out, pj_r_, n, y, D_, s);
        return true;
    }

    bool attn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_anc, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window_tree: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
#if !defined(STRATA_USE_HIP)
        if (n >= bw::win_tc_min_n(device_) && (n <= 16 || bw::exact_mode(device_)) && bw::win_tc_on(device_)) {
            for (int off = 0; off < n; off += 16) {
                const int nb = std::min(16, n - off);
                const float* xr_sub = xr + static_cast<size_t>(off) * D_;
                float* q_sub  = pj_q_  + static_cast<size_t>(off) * 2 * c.q_dim();
                float* k_sub  = pj_k_  + static_cast<size_t>(off) * c.kv_dim();
                float* v_sub  = pj_v_  + static_cast<size_t>(off) * c.kv_dim();
                float* ix_sub = pj_ix_ + static_cast<size_t>(off) * as_.ix_width();
                if (gpu::bw_verify_dense_prequant(xr_sub, nb, D_, device_, s)) {
                    if (!gpu::bw_verify_dense_use_x(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, nb, q_sub, 2 * c.q_dim(), device_, s))
                        gemv_dense(W.q, xr_sub, nb, q_sub, 2 * c.q_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, nb, k_sub, c.kv_dim(), device_, s))
                        gemv_dense(W.k, xr_sub, nb, k_sub, c.kv_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, nb, v_sub, c.kv_dim(), device_, s))
                        gemv_dense(W.v, xr_sub, nb, v_sub, c.kv_dim(), s);
                    if (!gpu::bw_verify_dense_use_x(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, nb, ix_sub, as_.ix_width(), device_, s))
                        gemv_dense(W.ix_qk, xr_sub, nb, ix_sub, as_.ix_width(), s);
                } else {
                    gemv_dense(W.q, xr_sub, nb, q_sub, 2 * c.q_dim(), s);
                    gemv_dense(W.k, xr_sub, nb, k_sub, c.kv_dim(), s);
                    gemv_dense(W.v, xr_sub, nb, v_sub, c.kv_dim(), s);
                    gemv_dense(W.ix_qk, xr_sub, nb, ix_sub, as_.ix_width(), s);
                }
            }
        } else
#else
        if (n >= r9700::win_tc_min_n(device_) && n <= 16 && r9700::win_tc_on(device_) && gpu::r9700_verify_dense_prequant(xr, n, D_, device_, s)) {
            if (!gpu::r9700_verify_dense_use_x(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, n, pj_q_, 2 * c.q_dim(), device_, s))
                gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, n, pj_k_, c.kv_dim(), device_, s))
                gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, n, pj_v_, c.kv_dim(), device_, s))
                gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
            if (!gpu::r9700_verify_dense_use_x(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, n, pj_ix_, as_.ix_width(), device_, s))
                gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        } else
#endif
        {
            gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
            gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
            gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
            gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        }
        if (!attn_window_tree_dev(as_, a.w, a.st, asc_, win_, a.vb, n, d_anc, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        L::fwht128(pj_o_, pj_r_, n, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, n, y, D_, s);
        return true;
    }

    bool commit_window_tree(int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {
        for (int il = 0; il < nl_ * T_; ++il) {
            if (gdn_[il].st.S) {
                if (!gdn_commit_tree_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, d_win_slots, keep_dev, s, err)) return false;
            } else if (attn_state_present(attn_[il].st)) {
                if (!attn_window_commit_tree_dev(as_, attn_[il].w, attn_[il].st, asc_, win_, attn_[il].vb, n, d_win_slots, keep_dev, s, err)) return false;
            }
        }
        return true;
    }

    void sync_gdn_pos(int pos) override {
        for (int il = base_; il < base_ + nl_ * T_; ++il)
            if (gdn_state_present(gdn_[il].st)) { pos_[il] = pos; gdn_[il].pending = false; }
    }

    void checkpoint() override { verify_mode_ = true; }

    bool rollback(int pos0, int n_keep, std::string& err) override {
        cudaDeviceSynchronize();   // the engine's stream is not ours: order the commit after its work (rollback has no stream argument)
        for (int il = 0; il < nl_ * T_; ++il) {   // slot 0 only (MTP)
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, own_, err)) return false;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, own_, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
        return true;
    }

    // STRATA_RDNA23: stream-ordered rollback on caller's non-null stream without cudaDeviceSynchronize()
    bool rollback_on_stream(int pos0, int n_keep, cudaStream_t s, std::string& err) override {
        for (int il = 0; il < nl_ * T_; ++il) {   // slot 0 only (MTP)
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, s, err)) return false;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, s, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        verify_mode_ = false;
        return true;
    }

    size_t state_bytes() const override {
        size_t sgf_b = 0;
        for (const auto& st : sgf_) sgf_b += st.arena_bytes;
        return arena_bytes_ + static_cast<size_t>(radix_arena_.pool_bytes()) + sgf_b;
    }
    SgfStats sgf_stats() const override {
        if (!sgf_on_ || !m_) return {};
        SgfStats agg;
        bool first = true;
        for (int il = 0; il < nl_; ++il) {
            if (!m_->cfg.is_full[il]) continue;
            SgfStats ls = sgf_layer_stats(sgf_[il]);
            if (first) {
                agg = ls;
                first = false;
            } else {
                agg.n_gist = std::max(agg.n_gist, ls.n_gist);
                agg.total_merges += ls.total_merges;
                agg.resident_bytes += ls.resident_bytes;
            }
        }
        return agg;
    }
    void sgf_clear_recall() override {
        if (!sgf_on_ || !m_) return;
        for (int il = 0; il < nl_; ++il) {
            if (m_->cfg.is_full[il]) sgf_layer_clear_recall(sgf_[il]);
        }
    }
    void sgf_set_sink_flags(const uint8_t* f) override { sgf_sink_flags_ = f; }
    void sgf_set_rehydrate_capture(bool on, int rec_off, int rec_len, float orig_pos) override {
        reh_active_ = on;
        reh_off_ = rec_off;
        reh_len_ = rec_len;
        reh_orig_pos_ = orig_pos;
    }
    void sgf_rehydrate_begin(cudaStream_t s) override {
        if (!sgf_on_ || !m_) return;
        const size_t sb = use_gdn_bf16_ ? gdn_state_bytes_bf16(gs_) : gdn_state_bytes(gs_);
        const size_t hb = gdn_hist_bytes(gs_);
        size_t need = 0;
        for (int il = 0; il < nl_; ++il) if (!m_->cfg.is_full[il]) need += sb + hb;
        if (reh_gdn_host_.size() < need) reh_gdn_host_.resize(need);
        reh_saved_pos_ = pos_;
        size_t off = 0;
        for (int il = 0; il < nl_; ++il) {
            if (!m_->cfg.is_full[il]) {
                const void* sp = use_gdn_bf16_ ? static_cast<const void*>(gdn_[il].st.S_bf16) : static_cast<const void*>(gdn_[il].st.S);
                cudaMemcpyAsync(reh_gdn_host_.data() + off, sp, sb, cudaMemcpyDeviceToHost, s);
                off += sb;
                cudaMemcpyAsync(reh_gdn_host_.data() + off, gdn_[il].st.hist, hb, cudaMemcpyDeviceToHost, s);
                off += hb;
                gdn_state_reset(gs_, gdn_[il].st, s);
                gdn_[il].pending = false;
                gdn_[il].vb.n = 0;
            } else if (attn_state_present(attn_[il].st)) {
                attn_state_reset(as_, attn_[il].st, s);
                attn_[il].pending = false;
                attn_[il].vb.n = 0;
            }
            pos_[il] = 0;
        }
        cudaStreamSynchronize(s);
    }
    void sgf_rehydrate_end(cudaStream_t s) override {
        if (!sgf_on_ || !m_) return;
        const size_t sb = use_gdn_bf16_ ? gdn_state_bytes_bf16(gs_) : gdn_state_bytes(gs_);
        const size_t hb = gdn_hist_bytes(gs_);
        size_t off = 0;
        for (int il = 0; il < nl_; ++il) {
            if (!m_->cfg.is_full[il]) {
                void* dp = use_gdn_bf16_ ? static_cast<void*>(gdn_[il].st.S_bf16) : static_cast<void*>(gdn_[il].st.S);
                cudaMemcpyAsync(dp, reh_gdn_host_.data() + off, sb, cudaMemcpyHostToDevice, s);
                off += sb;
                cudaMemcpyAsync(gdn_[il].st.hist, reh_gdn_host_.data() + off, hb, cudaMemcpyHostToDevice, s);
                off += hb;
                gdn_[il].pending = false;
                gdn_[il].vb.n = 0;
            }
        }
        pos_ = reh_saved_pos_;
        cudaStreamSynchronize(s);
    }
    bool ensure_ctx(int cells, std::string& err) override {
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(slot_, cells, own_, err)) return false;
        }
        KvElastic* k = slot_ < static_cast<int>(kes_.size()) ? kes_[slot_] : nullptr;
        return !k || k->ensure(cells, err);
    }   // the current slot's pools

private:
    struct G { GdnWeights w; GdnState st; GdnVerifyBuf vb; bool pending = false; };
    struct A { AttnWeights w; AttnState st; AttnVerifyBuf vb; bool pending = false; };

    // a non-null stream for the commit / rollback kernels (the native indexer refuses the default stream); synchronised by rollback() itself
    cudaStream_t rb_stream() {
        if (!rb_stream_) cudaStreamCreateWithFlags(&rb_stream_, cudaStreamNonBlocking);
        return rb_stream_;
    }
    cudaStream_t rb_stream_ = nullptr;

    void gdn_assign_scratch(void* base) { gdn_scratch_assign(gs_, maxn_, base, gsc_); }

    const GpuModel* m_ = nullptr;
    GdnShape gs_;
    AttnShape as_;
    AttnOptions opt_;
    GdnScratch gsc_;
    AttnScratch asc_;
    AttnDecodeDev dec_;
    AttnWinDev win_;
    std::vector<G> gdn_;
    std::vector<A> attn_;
    std::vector<int> pos_;
    std::vector<int> pending_n_;
    std::vector<KvElastic*> kes_;   // one per batch slot (slot 0: opt.kv_elastic)
    int pass_ = 0, T_ = 1, nl_ = 40;
    int S_ = 1, slot_ = 0, base_ = 0;   // batch slots, the current slot, its first state index
    int KW_ = 0;                          // worker streams for the per-slot recurrences of a batched step (0: run them on the caller's stream)
    std::vector<cudaStream_t> wst_;
    std::vector<cudaEvent_t> wev_;
    cudaEvent_t ev_fork_ = nullptr;
    std::vector<GdnScratch> wg_;
    std::vector<AttnScratch> wa_;
    std::vector<AttnDecodeDev> wd_;   // one device position record per worker: a batched step runs the lone-request decode kernels (attn_decode_dev) of every slot, so the K/V formats give the same bits as a single request
    // the per-slot recurrences of a batched step: row r on worker k = r % K (its own stream, scratch and host thread: the launches of 64 slots x a few kernels are what limits a single thread)
    template <class F>
    bool for_rows(int B, cudaStream_t s, std::string& err, F&& fn) {   // fn(row, worker or -1, stream, error text) -> bool
        if (KW_ <= 1 || B <= 1) {
            for (int r = 0; r < B; ++r) if (!fn(r, -1, s, err)) return false;
            return true;
        }
        pool_start();
        const int K = std::min(KW_, B);
        fork_workers(B, s);
        std::vector<std::string> errs(K);
        std::vector<char> ok(K, 1);
        pool_run(K, [&](int k) {
            for (int r = k; r < B; r += K)
                if (!fn(r, k, wst_[k], errs[k])) { ok[k] = 0; return; }
        });
        join_workers(B, s);
        for (int k = 0; k < K; ++k) if (!ok[k]) { err = errs[k]; return false; }
        return true;
    }
    void pool_start() {
        if (pool_started_) return;
        pool_started_ = true;
        int dev = 0;
        cudaGetDevice(&dev);
        for (int k = 1; k < KW_; ++k)
            pool_th_.emplace_back([this, k, dev] {
                cudaSetDevice(dev);
                int seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pm_);
                    pcv_.wait(lk, [&] { return pstop_ || pgen_ != seen; });
                    if (pstop_) return;
                    seen = pgen_;
                    const int act = pact_;
                    const std::function<void(int)> job = pjob_;
                    lk.unlock();
                    if (k < act) job(k);
                    lk.lock();
                    if (k < act && --ppend_ == 0) pdone_.notify_all();
                }
            });
    }
    void pool_run(int K, const std::function<void(int)>& f) {
        {
            std::lock_guard<std::mutex> lk(pm_);
            pjob_ = f;
            pact_ = K;
            ppend_ = K - 1;
            ++pgen_;
        }
        pcv_.notify_all();
        f(0);
        std::unique_lock<std::mutex> lk(pm_);
        pdone_.wait(lk, [&] { return ppend_ == 0; });
    }
    void pool_stop() {
        {
            std::lock_guard<std::mutex> lk(pm_);
            pstop_ = true;
        }
        pcv_.notify_all();
        for (std::thread& t : pool_th_) if (t.joinable()) t.join();
        pool_th_.clear();
        pool_started_ = false;
        pstop_ = false;
    }
    std::vector<std::thread> pool_th_;
    std::mutex pm_;
    std::condition_variable pcv_, pdone_;
    std::function<void(int)> pjob_;
    int pgen_ = 0, pact_ = 0, ppend_ = 0;
    bool pstop_ = false, pool_started_ = false;
    // fork: the workers wait for everything queued on s so far; join: s waits for the workers
    void fork_workers(int B, cudaStream_t s) {
        cudaEventRecord(ev_fork_, s);
        for (int k = 0; k < std::min(KW_, B); ++k) cudaStreamWaitEvent(wst_[k], ev_fork_, 0);
    }
    void join_workers(int B, cudaStream_t s) {
        for (int k = 0; k < std::min(KW_, B); ++k) { cudaEventRecord(wev_[k], wst_[k]); cudaStreamWaitEvent(s, wev_[k], 0); }
    }
    int maxn_ = 0, max_ctx_ = 0, D_ = 0;
    int max_ver_n_ = kGdnVerifyMax;
    int device_ = 0;
    bool elastic_ix_ = false;
    int64_t decode_active_blocks_ = -1;
    void* gdn_l2_base_ = nullptr;
    size_t gdn_l2_bytes_ = 0;
    cudaStream_t l2_pin_stream_ = nullptr;
    // Blackwell Stage 3: device pointer tables for single-stream graph-capturable batched serving
    bool batch_dev_ok_ = false;
    int batch_kv_fmt_ = 0;
    float** d_gdn_S_tab_ = nullptr;
    float** d_gdn_hist_tab_ = nullptr;
    AttnState* d_attn_st_tab_ = nullptr;
    int32_t* d_bslot_ = nullptr;
    int32_t* d_bpos_ = nullptr;
    bool verify_mode_ = false, global_ = false;
    bool use_halo_ = false, use_r9700_reuse_ = false, use_batched_ = false, use_gdn_bf16_ = false, use_radix_ = false;
    StrixRadixPagedArena radix_arena_;
    cudaStream_t own_ = nullptr;   // the native Flash-Next kernels refuse the legacy default stream: warm-up and rollback use this one
    KvElastic* ke_ = nullptr;
    void* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    float *pj_qkv_ = nullptr, *pj_z_ = nullptr, *pj_a_ = nullptr, *pj_b_ = nullptr, *pj_y_ = nullptr, *pj_q_ = nullptr, *pj_k_ = nullptr, *pj_v_ = nullptr, *pj_ix_ = nullptr,
          *pj_o_ = nullptr, *pj_r_ = nullptr;
    bool sgf_on_ = false;
    SgfConfig sgf_cfg_;
    std::vector<SgfLayerState> sgf_;
    const uint8_t* sgf_sink_flags_ = nullptr;
    bool reh_active_ = false;
    int reh_off_ = 0, reh_len_ = 0;
    float reh_orig_pos_ = 0.0f;
    std::vector<uint8_t> reh_gdn_host_;
    std::vector<int> reh_saved_pos_;
};

}  // namespace

std::unique_ptr<Mixers> make_mixers() { return std::unique_ptr<Mixers>(new Q4Mixers()); }

}  // namespace strata::q4lite
