// Based on Dino Vitale's EP2 work for Strata (PR #9420, 89572334e, MIT).
#include "strata/core/ep2_decode.hpp"

#include <new>
#include "ep2_internal.hpp"
#include "strata/core/split_kv_ops.hpp"

#include "strata/core/device.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pending_cuda_error.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ep2_kernels.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <thread>
#if defined(__GNUC__) && !defined(_WIN32)
#include <cxxabi.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {
using namespace ep2_detail;

bool Ep2Decode::run_check_first_token(int32_t token, int64_t pos0, ExpertDispatch& cpu_dispatch, std::string& err) {
    if (!wt0_ || !head0_ || !ss0_) return true;
    using namespace strata::kernels;
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const ModelGeometry& g = g_;
    const QsaShapes sh = qsa_shapes(g);
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NE = g.n_expert;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const float EPS = (float) g.rms_eps;
    const uint64_t gdn_full_floats =
        (uint64_t) g.ssm_state_size * HV * g.ssm_state_size + (uint64_t) C * (g.ssm_d_conv - 1);
    const int64_t ref_cap = qsa_selection_width(kTopkMaxCells, sh);
    const int64_t ref_max_blocks = (ss0_->max_cells + sh.idx_block - 1) / sh.idx_block + 2;
    const int64_t ref_attn_scr = (int64_t) qsa_decode_attn_scratch_floats(ref_cap, sh);
    const uint64_t max_in = std::max<uint64_t>(N, std::max<uint64_t>(ZV, NH * HD));
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (sh.idx_block - 1) * ID;

    unsigned long long saved_h0 = 0, saved_h1 = 0, saved_g0 = 0, saved_g1 = 0, saved_ml = 0;
    { OnDevice on0(d0); cudaMemcpy(&saved_h0, r_[0].d_hit_count, sizeof(saved_h0), cudaMemcpyDeviceToHost); cudaMemcpy(&saved_g0, r_[0].d_group_count, sizeof(saved_g0), cudaMemcpyDeviceToHost); cudaMemcpy(&saved_ml, r_[0].d_miss_layers, sizeof(saved_ml), cudaMemcpyDeviceToHost); }
    { OnDevice on1(d1); cudaMemcpy(&saved_h1, r_[1].d_hit_count, sizeof(saved_h1), cudaMemcpyDeviceToHost); cudaMemcpy(&saved_g1, r_[1].d_group_count, sizeof(saved_g1), cudaMemcpyDeviceToHost); }

    std::vector<float> saved_ple_hist;
    if (ple_enabled_) {
        saved_ple_hist.resize((size_t) HS);
        OnDevice on0(d0);
        cudaMemcpy(saved_ple_hist.data(), ss0_->ple.hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToHost);
    }

    struct RefWs {
        int dev = -1;
        void* arena = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *sel = nullptr, *ids = nullptr;
        float *emb = nullptr, *R = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
        float *lo = nullptr, *rs = nullptr, *mixed = nullptr, *xn = nullptr, *ple = nullptr, *ple_hist = nullptr;
        float *qkv = nullptr, *hb = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *idx_raw = nullptr, *qidx = nullptr, *scores = nullptr, *attn = nullptr, *attn32 = nullptr, *attn_scr = nullptr;
        float *router_logits = nullptr, *w = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr, *shared = nullptr;
        float *head_mixed = nullptr, *logits = nullptr;
        uint16_t* sh_bf16 = nullptr;
        uint8_t* xq = nullptr;
        ~RefWs() {
            if (arena && dev >= 0) {
                OnDevice on(dev);
                cudaFree(arena);
            }
        }
    } ref;
    ref.dev = d0;

    {
        OnDevice on0(d0);
        auto carve = [&](Bump& b) {
            ref.tok = b.take<int32_t>(1);
            ref.step = b.take<int32_t>(kStepCount);
            ref.pos = b.take<int32_t>(NH + NKV + IQ);
            ref.emb = b.take<float>(N);
            ref.R = b.take<float>(HC * N);
            ref.bo = b.take<float>(N);
            ref.inj = b.take<float>(HC);
            ref.inj2 = b.take<float>(HC);
            ref.lo = b.take<float>((uint64_t) g.hc_lr);
            ref.rs = b.take<float>(HC);
            ref.mixed = b.take<float>(N);
            ref.xn = b.take<float>(HC * N);
            ref.ple = b.take<float>(N);
            ref.ple_hist = b.take<float>(HS);
            ref.xq = b.take<uint8_t>(native_q8_1_bytes((int) max_in, 1));
            ref.qkv = b.take<float>(C);
            ref.hb = b.take<float>(C);
            ref.gate = b.take<float>(HV);
            ref.beta = b.take<float>(HV);
            ref.z = b.take<float>(ZV);
            ref.y = b.take<float>(ZV);
            ref.qfull = b.take<float>(NH * 2 * HD);
            ref.qcur = b.take<float>(NH * HD);
            ref.kcur = b.take<float>(NKV * HD);
            ref.vcur = b.take<float>(NKV * HD);
            ref.idx_raw = b.take<float>(ID);
            ref.qidx = b.take<float>(IQ * ID);
            ref.scores = b.take<float>((uint64_t) ref_max_blocks);
            ref.sel = b.take<int32_t>((uint64_t) ref_cap);
            ref.attn = b.take<float>(NH * HD);
            ref.attn32 = b.take<float>(NH * HD);
            ref.attn_scr = b.take<float>((uint64_t) ref_attn_scr);
            ref.router_logits = b.take<float>(NE);
            ref.ids = b.take<int32_t>(K);
            ref.w = b.take<float>(K);
            ref.sh_bf16 = b.take<uint16_t>(N);
            ref.sh_gate = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_up = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_g = b.take<float>(1);
            ref.shared = b.take<float>(N);
            ref.head_mixed = b.take<float>(N);
            ref.logits = b.take<float>((uint64_t) n_vocab_);
        };
        Bump sz{};
        carve(sz);
        if (!ck(cudaMalloc(&ref.arena, (size_t) sz.off), "check ref arena", err) ||
            !ck(cudaMemset(ref.arena, 0, (size_t) sz.off), "check zero ref arena", err))
            return false;
        Bump b{static_cast<uint8_t*>(ref.arena), 0};
        carve(b);
    }

    auto restore_all = [&]() {
        if (ple_enabled_) {
            { OnDevice on0(d0); cudaMemcpy(ss0_->ple.hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(r_[0].ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); }
            { OnDevice on1(d1); cudaMemcpy(r_[1].ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); }
        }
        { OnDevice on0(d0); cudaMemcpy(r_[0].d_hit_count, &saved_h0, sizeof(saved_h0), cudaMemcpyHostToDevice); cudaMemcpy(r_[0].d_group_count, &saved_g0, sizeof(saved_g0), cudaMemcpyHostToDevice); cudaMemcpy(r_[0].d_miss_layers, &saved_ml, sizeof(saved_ml), cudaMemcpyHostToDevice); }
        { OnDevice on1(d1); cudaMemcpy(r_[1].d_hit_count, &saved_h1, sizeof(saved_h1), cudaMemcpyHostToDevice); cudaMemcpy(r_[1].d_group_count, &saved_g1, sizeof(saved_g1), cudaMemcpyHostToDevice); }
    };

    // Stage inputs for both EP2 and 1-card reference.
    stage_inputs(1, &token, pos0);
    if (ple_enabled_) {
        uint32_t ple_rows[PLE_N_HEADS];
        int32_t pv[2] = {ss0_->ple_prev[0], ss0_->ple_prev[1]};
        ngram_rows(&token, pv, 1, ss0_->ple.consts, ple_rows);
        std::string perr;
        if (!ss0_->ple.table->gather_batch(ple_rows, 1, h_ple_, perr)) {
            restore_all();
            err = "ep2 check: PLE gather failed: " + perr;
            return false;
        }
        store_fence();
        *(volatile uint32_t*) h_ple_ready_ = 1u;
        store_fence();
        OnDevice on0(d0);
        cudaMemcpy(ref.ple, h_ple_, (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice);
    }
    {
        int32_t hstep[kStepCount];
        qsa_step_fill(hstep, pos0, sh);
        std::vector<int32_t> hpos((size_t) (NH + NKV + IQ), (int32_t) pos0);
        OnDevice on0(d0);
        cudaMemcpy(ref.tok, &token, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.step, hstep, sizeof(hstep), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.pos, hpos.data(), hpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        native_embed()->gather_dev(ref.tok, 1, ref.emb, r_[0].cs);
        broadcast_streams(ref.emb, ref.R, N, (int) HC, 1, r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref prologue", err)) { restore_all(); return false; }
    }
    { OnDevice on0(d0); record_prologue(0, 1, r_[0].cs); }
    { OnDevice on1(d1); record_prologue(1, 1, r_[1].cs); }
    { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 prologue0", err)) { restore_all(); return false; } }
    { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 prologue1", err)) { restore_all(); return false; } }

    auto vec_err = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs, float& rel_l2) {
        double d2 = 0.0, n2 = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
            d2 += (double) d * (double) d;
            n2 += (double) a[i] * (double) a[i];
        }
        max_abs = ma;
        rel_l2 = (float) (std::sqrt(d2) / std::max(std::sqrt(n2), 1e-12));
    };

    const std::vector<int32_t> all_miss((size_t) (g.n_layers * NE), -1);
    std::vector<float> ref_R(HC * N), ep2_R(HC * N);
    std::vector<float> ref_attn(N), ep2_attn(N);
    std::vector<float> ref_sh(N), ep2_sh0(N), ep2_sh1(N), ep2_sh(N);
    std::vector<float> ref_moe(N), ep2_moe(N), ref_ffn(N), ep2_ffn(N);
    std::vector<float> ref_x_h(N), ref_exp_out(K * N);
    std::vector<int32_t> ref_ids_h(K), ep2_ids_h(K);
    std::vector<float> ref_w_h(K);

    struct IdxSnap {
        std::vector<float> tail, dead, pooled;
        int32_t bpos = 0;
        int64_t b0 = 0, nb = 0;
    };
    auto save_idx = [&](int dev, const QsaState& st) -> IdxSnap {
        IdxSnap sn{};
        if (!st.idx_pooled) return sn;  // only the owner appends this index
        sn.tail.resize((size_t) TS);
        sn.dead.resize((size_t) ID);
        sn.b0 = pos0 / sh.idx_block;
        sn.nb = std::max<int64_t>(0, std::min<int64_t>(2, st.idx_pooled_rows - sn.b0));
        if (sn.nb > 0) sn.pooled.resize((size_t) (sn.nb * ID));
        OnDevice on(dev);
        cudaMemcpy(sn.tail.data(), st.idx_tail, (size_t) TS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(sn.dead.data(), st.idx_dead, (size_t) ID * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&sn.bpos, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (sn.nb > 0)
            cudaMemcpy(sn.pooled.data(), st.idx_pooled + sn.b0 * ID, (size_t) (sn.nb * ID) * sizeof(float), cudaMemcpyDeviceToHost);
        return sn;
    };
    auto restore_idx = [&](int dev, QsaState& st, const IdxSnap& sn) {
        if (!st.idx_pooled) return;
        OnDevice on(dev);
        cudaMemcpy(st.idx_tail, sn.tail.data(), (size_t) TS * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(st.idx_dead, sn.dead.data(), (size_t) ID * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(st.idx_block_pos, &sn.bpos, sizeof(int32_t), cudaMemcpyHostToDevice);
        if (sn.nb > 0)
            cudaMemcpy(st.idx_pooled + sn.b0 * ID, sn.pooled.data(), (size_t) (sn.nb * ID) * sizeof(float), cudaMemcpyHostToDevice);
    };

    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    auto restore_dispatch = [&]() {
        cpu_dispatch.layers = saved_layers;
        cpu_dispatch.host_res = saved_host_res;
        cpu_dispatch.plan = saved_plan;
        cpu_dispatch.pcie_num = saved_pcie;
        cpu_dispatch.peer = saved_peer;
        cpu_dispatch.ep2_sparse_miss = saved_sparse;
        cpu_dispatch.lookahead = saved_lookahead;
    };

    std::fprintf(stderr, "strata ep2 check: comparing 1-card REF vs EP2 on token=%d pos=%lld (hc=%s, gdn=%s)\n",
                 (int) token, (long long) pos0, hc_q8_active_ ? "Q8_0" : "BF16", gdn_grouped_ ? "grouped" : "tiled");

    int64_t gi = 0, qi = 0;
    uint32_t ar0 = 0, ar1 = 0;
    uint32_t served = 0;
    const GrShapes gs{N, HC, g.hc_lr};
    int32_t* const ref_pos_k = ref.pos + NH;
    int32_t* const ref_pos_i = ref_pos_k + NKV;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool is_qsa = is_qsa_layer(g, l);
        IdxSnap sn_ref, sn_r0, sn_r1;
        if (is_qsa) {
            sn_ref = save_idx(d0, ss0_->qsa_states[(size_t) qi]);
            sn_r0 = save_idx(d0, r_[0].qsa_states[(size_t) qi]);
            sn_r1 = save_idx(d1, r_[1].qsa_states[(size_t) qi]);
        }

        // --- A. EP2 mixer ---
        { OnDevice on0(d0); record_layer_mixer(0, 1, l, gi, qi, ar0, false, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); record_layer_mixer(1, 1, l, gi, qi, ar1, false, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 mix0", err)) { if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); } restore_dispatch(); restore_all(); return false; } }
        { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 mix1", err)) { if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); } restore_dispatch(); restore_all(); return false; } }
        if (*(volatile const uint32_t*) h_err_ != 0u) {
            if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); }
            restore_dispatch(); restore_all();
            err = "ep2 check: device error/timeout code " + std::to_string(*(volatile const uint32_t*) h_err_);
            return false;
        }
        {
            OnDevice on0(d0);
            cudaMemcpy(ep2_R.data(), r_[0].R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ep2_attn.data(), r_[0].bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }

        // --- B. 1-card REF mixer ---
        {
            OnDevice on0(d0);
            const LayerView v(*wt0_, l);
            bool pending = (l > 0);
            if (l == 1 && ple_enabled_) {
                float* normalized = reinterpret_cast<float*>(
                    reinterpret_cast<uint8_t*>(r_[0].ple_scratch) + ple_block_scratch_bytes());
                if (pending) gr_write(ref.R, ref.bo, ref.inj2, gs, ref.R, r_[0].cs);
                PleOut po;
                po.normalized = normalized;
                po.result = ref.R;
                ple_block(ref.ple, ref.R, ref.ple_hist, ss0_->ple.w, po, r_[0].ple_scratch, r_[0].cs);
                ple_history_advance(ref.ple_hist, normalized, r_[0].cs);
                pending = false;
            }
            const WeightRef* wn = v.get("hc_attn_norm.weight");
            const WeightRef* wd = v.get("hc_attn_down.weight");
            const WeightRef* wu = v.get("hc_attn_up.weight");
            const WeightRef* wi = v.get("hc_attn_inject.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = pending;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
            a.w_norm = static_cast<const float*>(wn->data);
            const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                else a.w_inject = static_cast<const uint16_t*>(wi->data);
            } else {
                a.w_down = static_cast<const uint16_t*>(wd->data);
                a.w_up = static_cast<const uint16_t*>(wu->data);
                a.w_inject = static_cast<const uint16_t*>(wi->data);
                a.s_down = wd->q8_scale;
                a.s_up = wu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj; a.mixed = ref.mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);

            if (!is_qsa) {
                const WeightRef* wqkv = v.get("attn_qkv.weight");
                const WeightRef* wg = v.get("attn_gate.weight");
                const WeightRef* wout = v.get("ssm_out.weight");
                const WeightRef* wa = v.get("ssm_alpha.weight");
                const WeightRef* wb = v.get("ssm_beta.weight");
                const WeightRef* wc = v.get("ssm_conv1d.weight");
                const WeightRef* wnm = v.get("ssm_norm.weight");
                const WeightRef* wdt = v.get("ssm_dt.bias");
                const WeightRef* wsa = v.get("ssm_a");
                float* st = ss0_->gdn_state + (size_t) (gi - ss0_->gdn_ord0) * gdn_full_floats;
                float* cv = st + (uint64_t) g.ssm_state_size * HV * g.ssm_state_size;
                native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                native_mmvq(wqkv->native_type, wqkv->native_data, ref.xq, ref.qkv, (int) N, (int) C, 1, r_[0].cs);
                gdn_conv_l2_multi(cv, ref.qkv, static_cast<const float*>(wc->data), ref.hb, (int) C, (int) (2 * HK), EPS, 1, r_[0].cs, 0, false);
                gdn_ab_multi(ref.mixed, static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                             static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data),
                             ref.gate, ref.beta, (int) N, (int) HV, 1, r_[0].cs);
                native_mmvq(wg->native_type, wg->native_data, ref.xq, ref.z, (int) N, (int) ZV, 1, r_[0].cs);
                gdn_step_norm_multi(st, ref.hb, (int) C, ref.gate, ref.beta, ref.z, static_cast<const float*>(wnm->data),
                                    EPS, ref.y, (int) HK, (int) HV, 1, nullptr, r_[0].cs, 0, nullptr);
                native_quantize_q8_1(ref.y, ref.xq, (int) ZV, 1, r_[0].cs);
                native_mmvq(wout->native_type, wout->native_data, ref.xq, ref.bo, (int) ZV, (int) N, 1, r_[0].cs);
            } else {
                QsaState& st = ss0_->qsa_states[(size_t) qi];
                const WeightRef* wq = v.get("attn_q.weight");
                const WeightRef* wk = v.get("attn_k.weight");
                const WeightRef* wv = v.get("attn_v.weight");
                const WeightRef* wo = v.get("attn_output.weight");
                const WeightRef* wqn = v.get("attn_q_norm.weight");
                const WeightRef* wkn = v.get("attn_k_norm.weight");
                const WeightRef* wik = v.get("indexer.k_proj.weight");
                const WeightRef* wikn = v.get("indexer.k_norm.weight");
                const WeightRef* wiq = v.get("indexer.q_proj.weight");
                const WeightRef* wiqn = v.get("indexer.q_norm.weight");
                native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wik->data), ref.idx_raw, ID, N, ID, 1, r_[0].cs);
                native_mmvq(wk->native_type, wk->native_data, ref.xq, ref.kcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                native_mmvq(wv->native_type, wv->native_data, ref.xq, ref.vcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.kcur, (int) HD, static_cast<const float*>(wkn->data), ref.kcur, (int) NKV, (int) HD,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref_pos_k, r_[0].cs);
                qsa_kv_append_steps(st, ref.step, ref.kcur, ref.vcur, 1, sh, r_[0].cs);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                native_qsa_indexer_append_steps(ref.idx_raw, ref.step + kStepPos, kStepCount, 1, 0,
                                                static_cast<const float*>(wikn->data), EPS, ib, sh, st.max_cells, rope_scaling(), r_[0].cs);
                native_mmvq(wq->native_type, wq->native_data, ref.xq, ref.qfull, (int) N, (int) (NH * 2 * HD), 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.qfull, (int) (2 * HD), static_cast<const float*>(wqn->data), ref.qcur, (int) NH, (int) HD,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref.pos, r_[0].cs);
                if (st.kv_rot) fwht256_inplace_cuda(ref.qcur, NH, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wiq->data), ref.qidx, IQ * ID, N, IQ * ID, 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.qidx, (int) ID, static_cast<const float*>(wiqn->data), ref.qidx, (int) IQ, (int) ID,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref_pos_i, r_[0].cs);
                qsa_block_scores(st.idx_pooled, st.idx_dead, ref.qidx, ref.step, 1, ref_max_blocks, sh, ref.scores, r_[0].cs);
                qsa_block_topk(ref.scores, ref.step, 1, ref_max_blocks, ref_cap, sh, ref.sel, r_[0].cs);
                qsa_kv_resolve(st, g, ref.sel, ref.step, 1, ref_cap, r_[0].cs);
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(ref.qcur, pools, ref.sel, ref.step, ref_cap, sh, ref.attn_scr, ref.attn, 1, r_[0].cs);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(ref.attn, NH, r_[0].cs);
                native_qsa_gate_apply(ref.attn, ref.qfull, ref.attn32, (int) NH, (int) HD, r_[0].cs);
                native_quantize_q8_1(ref.attn32, ref.xq, (int) (NH * HD), 1, r_[0].cs);
                native_mmvq(wo->native_type, wo->native_data, ref.xq, ref.bo, (int) (NH * HD), (int) N, 1, r_[0].cs);
            }
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref mix", err)) {
                if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); }
                restore_dispatch(); restore_all(); return false;
            }
            cudaMemcpy(ref_R.data(), ref.R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_attn.data(), ref.bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }

        if (is_qsa) {
            restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref);
            restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0);
            restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1);
            ++qi;
        } else {
            ++gi;
        }

        // --- C. EP2 FFN (local + miss loop + AR) ---
        cpu_dispatch.host_res = host_res_union_.data();
        cpu_dispatch.plan = nullptr;
        cpu_dispatch.pcie_num = 0;
        cpu_dispatch.peer = nullptr;
        cpu_dispatch.ep2_sparse_miss = true;
        cpu_dispatch.lookahead = nullptr;
        bool sg_def0 = false, sg_def1 = false;
        { OnDevice on0(d0); sg_def0 = record_layer_ffn_local(0, 1, l, ar0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); sg_def1 = record_layer_ffn_local(1, 1, l, ar1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        float ep2_sh_scale0 = 1.0f, ep2_sh_scale1 = 1.0f;
        {
            OnDevice on0(d0);
            for (;;) {
                const uint32_t seq = *(volatile const uint32_t*) h_miss_seq_;
                if (seq > served) {
                    ++served;
                    const int32_t layer = *(volatile const int32_t*) h_miss_layer_;
                    cpu_dispatch.layers = layer;
                    expert_pool_dispatch_multi(cpu_dispatch, h_x_, h_ids_, 1, K, h_ymiss_);
                    if (cpu_dispatch.failed) { *(volatile uint32_t*) h_err_ = 5u; store_fence(); break; }
                    store_fence();
                    *(volatile uint32_t*) h_miss_ack_ = served;
                    store_fence();
                    continue;
                }
                if (*(volatile const uint32_t*) h_err_ != 0u) break;
                const cudaError_t q = cudaStreamQuery(r_[0].cs);
                if (q != cudaErrorNotReady && *(volatile const uint32_t*) h_miss_seq_ == served) break;
                cpu_pause();
            }
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 ffn0", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ep2_sh0.data(), r_[0].shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ep2_ids_h.data(), r_[0].ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (sg_def0) {
                float g0 = 0.0f;
                cudaMemcpy(&g0, r_[0].sh_g, sizeof(float), cudaMemcpyDeviceToHost);
                ep2_sh_scale0 = 1.0f / (1.0f + std::exp(-g0));
            }
        }
        {
            OnDevice on1(d1);
            if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 ffn1", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ep2_sh1.data(), r_[1].shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            if (sg_def1) {
                float g1 = 0.0f;
                cudaMemcpy(&g1, r_[1].sh_g, sizeof(float), cudaMemcpyDeviceToHost);
                ep2_sh_scale1 = 1.0f / (1.0f + std::exp(-g1));
            }
        }
        { OnDevice on0(d0); record_layer_ffn_ar(0, 1, l, ar0, sg_def0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); record_layer_ffn_ar(1, 1, l, ar1, sg_def1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 ffn ar0", err)) { restore_dispatch(); restore_all(); return false; } cudaMemcpy(ep2_ffn.data(), r_[0].bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost); }
        { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 ffn ar1", err)) { restore_dispatch(); restore_all(); return false; } }
        for (int64_t i = 0; i < N; ++i) {
            ep2_sh[(size_t) i] = ep2_sh0[(size_t) i] * ep2_sh_scale0 + ep2_sh1[(size_t) i] * ep2_sh_scale1;
            ep2_moe[(size_t) i] = ep2_ffn[(size_t) i] - ep2_sh[(size_t) i];
        }

        // --- D. 1-card REF FFN (HC read + router + full shared expert + full CPU routed experts) ---
        {
            OnDevice on0(d0);
            const LayerView v(*wt0_, l);
            const WeightRef* wn = v.get("hc_ffn_norm.weight");
            const WeightRef* wd = v.get("hc_ffn_down.weight");
            const WeightRef* wu = v.get("hc_ffn_up.weight");
            const WeightRef* wi = v.get("hc_ffn_inject.weight");
            const WeightRef* wr = v.get("ffn_gate_inp.weight");
            const WeightRef* wgi = v.get("ffn_gate_inp_shexp.weight");
            const WeightRef* wsg = v.get("ffn_gate_shexp.weight");
            const WeightRef* wsu = v.get("ffn_up_shexp.weight");
            const WeightRef* wsd = v.get("ffn_down_shexp.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = true;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj;
            a.w_norm = static_cast<const float*>(wn->data);
            const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                else a.w_inject = static_cast<const uint16_t*>(wi->data);
            } else {
                a.w_down = static_cast<const uint16_t*>(wd->data);
                a.w_up = static_cast<const uint16_t*>(wu->data);
                a.w_inject = static_cast<const uint16_t*>(wi->data);
                a.s_down = wd->q8_scale;
                a.s_up = wu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj2; a.mixed = ref.mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
            bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wr->data), ref.router_logits, NE, N, NE, 1, r_[0].cs);
#ifdef STRATA_Q4_OPT
            native_router_topk_logits(ref.router_logits, ref.ids, ref.w, 1, r_[0].cs);
#else
            native_router_topk(ref.router_logits, ref.ids, ref.w, (int) NE, (int) K, 1, r_[0].cs);
#endif
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = ref.xq;
            if (!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(ref.mixed, ref.sh_bf16, N, r_[0].cs);
            shared_expert_multi(1, ref.mixed, ref.sh_bf16, nsw, static_cast<const uint16_t*>(wgi->data),
                                ref.sh_gate, ref.sh_up, ref.sh_g, ref.shared, N, g.n_ff_shexp, r_[0].cs);
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref ffn", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ref_x_h.data(), ref.mixed, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_ids_h.data(), ref.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_w_h.data(), ref.w, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_sh.data(), ref.shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cpu_dispatch.host_res = all_miss.data();
        cpu_dispatch.layers = l;
        cpu_dispatch.ep2_sparse_miss = false;
        expert_pool_dispatch_multi(cpu_dispatch, ref_x_h.data(), ref_ids_h.data(), 1, K, ref_exp_out.data());
        if (cpu_dispatch.failed) {
            restore_dispatch(); restore_all();
            err = "ep2 check: ref expert dispatch failed";
            return false;
        }
        std::fill(ref_moe.begin(), ref_moe.end(), 0.0f);
        for (int64_t j = 0; j < K; ++j) {
            const float wj = ref_w_h[(size_t) j];
            const float* yj = ref_exp_out.data() + (size_t) j * (size_t) N;
            for (int64_t i = 0; i < N; ++i) ref_moe[(size_t) i] += wj * yj[(size_t) i];
        }
        for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] = ref_sh[(size_t) i] + ref_moe[(size_t) i];
        {
            OnDevice on0(d0);
            cudaMemcpy(ref.bo, ref_ffn.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        }

        float ma_R = 0, rl_R = 0, ma_a = 0, rl_a = 0, ma_s = 0, rl_s = 0, ma_m = 0, rl_m = 0;
        vec_err(ref_R, ep2_R, ma_R, rl_R);
        vec_err(ref_attn, ep2_attn, ma_a, rl_a);
        vec_err(ref_sh, ep2_sh, ma_s, rl_s);
        vec_err(ref_moe, ep2_moe, ma_m, rl_m);
        int id_match = 0;
        for (int64_t j = 0; j < K; ++j) if (ref_ids_h[(size_t) j] == ep2_ids_h[(size_t) j]) ++id_match;
        std::fprintf(stderr,
                     "  L%02lld (%s): R max=%.3e rel=%.3e | %s max=%.3e rel=%.3e | sh max=%.3e rel=%.3e | moe max=%.3e rel=%.3e | ids=%d/%lld\n",
                     (long long) l, is_qsa ? "QSA" : "GDN", ma_R, rl_R,
                     is_qsa ? "qsa" : "gdn", ma_a, rl_a, ma_s, rl_s, ma_m, rl_m, id_match, (long long) K);
    }

    restore_dispatch();

    // --- E. Output HC + LM Head comparison ---
    { OnDevice on0(d0); record_head(0, 1, ar0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
    { OnDevice on1(d1); record_head(1, 1, ar1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
    { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 head0", err)) { restore_all(); return false; } }
    { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 head1", err)) { restore_all(); return false; } }
    std::vector<float> ep2_logits((size_t) n_vocab_), ref_logits((size_t) n_vocab_);
    { OnDevice on0(d0); cudaMemcpy(ep2_logits.data(), r_[0].head_logits, (size_t) r_[0].head.rows * sizeof(float), cudaMemcpyDeviceToHost); }
    { OnDevice on1(d1); cudaMemcpy(ep2_logits.data() + r_[0].head.rows, r_[1].head_logits, (size_t) r_[1].head.rows * sizeof(float), cudaMemcpyDeviceToHost); }

    {
        OnDevice on0(d0);
        const WeightRef* hn = wt0_->find("output_hc_norm.weight");
        const WeightRef* hd = wt0_->find("output_hc_down.weight");
        const WeightRef* hu = wt0_->find("output_hc_up.weight");
        FusedGrArgs a{};
        a.R = ref.R; a.R_out = ref.R; a.apply = true;
        a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
        a.w_norm = static_cast<const float*>(hn->data);
        const bool uq8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
        if (uq8) {
            a.q8_down = static_cast<const uint8_t*>(hd->hc_q8);
            a.q8_up = static_cast<const uint8_t*>(hu->hc_q8);
        } else {
            a.w_down = static_cast<const uint16_t*>(hd->data);
            a.w_up = static_cast<const uint16_t*>(hu->data);
            a.s_down = hd->q8_scale;
            a.s_up = hu->q8_scale;
        }
        a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.mixed = ref.head_mixed;
        fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
        native_quantize_q8_1(ref.head_mixed, ref.xq, (int) N, 1, r_[0].cs);
        if (head0_->is_split()) head0_->run_logits_split(ref.xq, ref.logits, 1, r_[0].cs);
        else native_mmvq(head0_->type(), head0_->weights(), ref.xq, ref.logits, (int) N, (int) n_vocab_, 1, r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref head", err)) { restore_all(); return false; }
        cudaMemcpy(ref_logits.data(), ref.logits, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost);
    }

    float ma_l = 0, rl_l = 0;
    vec_err(ref_logits, ep2_logits, ma_l, rl_l);
    auto top5 = [](const std::vector<float>& lg) {
        std::vector<std::pair<float, int>> best(5, {-1e30f, -1});
        for (int i = 0; i < (int) lg.size(); ++i) {
            const float v = lg[(size_t) i];
            if (v > best[4].first) {
                best[4] = {v, i};
                for (int k = 4; k > 0 && best[(size_t) k].first > best[(size_t) (k - 1)].first; --k)
                    std::swap(best[(size_t) k], best[(size_t) (k - 1)]);
            }
        }
        return best;
    };
    const auto t_ref = top5(ref_logits);
    const auto t_ep2 = top5(ep2_logits);
    std::fprintf(stderr, "strata ep2 check: logits max=%.3e rel=%.3e\n", ma_l, rl_l);
    std::fprintf(stderr, "  REF top5:");
    for (const auto& pr : t_ref) std::fprintf(stderr, " %d(%.4f)", pr.second, pr.first);
    std::fprintf(stderr, "\n  EP2 top5:");
    for (const auto& pr : t_ep2) std::fprintf(stderr, " %d(%.4f)", pr.second, pr.first);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);

    restore_all();
    return true;
}

bool Ep2Decode::prepare_check_window(int T, const int32_t* tokens, int64_t pos0, ExpertDispatch& cpu_dispatch,
                                     std::string& err) {
    multi_chk_ = MultiCheckState{};
    if (!wt0_ || !head0_ || !ss0_ || T <= 1) return true;
    using namespace strata::kernels;
    if (!sync_to_prefill(*ss0_, pos0, err)) return false;

    const int d0 = r_[0].dev;
    const ModelGeometry& g = g_;
    const QsaShapes sh = qsa_shapes(g);
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NE = g.n_expert;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t nG = g.n_gdn_layers();
    const float EPS = (float) g.rms_eps;
    const uint64_t gdn_full_floats =
        (uint64_t) g.ssm_state_size * HV * g.ssm_state_size + (uint64_t) C * (g.ssm_d_conv - 1);
    const int64_t ref_cap = qsa_selection_width(kTopkMaxCells, sh);
    const int64_t ref_max_blocks = (ss0_->max_cells + sh.idx_block - 1) / sh.idx_block + 2;
    const int64_t ref_attn_scr = (int64_t) qsa_decode_attn_scratch_floats(ref_cap, sh);
    const uint64_t max_in = std::max<uint64_t>(N, std::max<uint64_t>(ZV, NH * HD));
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (sh.idx_block - 1) * ID;
    const GrShapes gs{N, HC, g.hc_lr};

    struct RefWs {
        int dev = -1;
        void* arena = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *sel = nullptr, *ids = nullptr;
        float *emb = nullptr, *R = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
        float *lo = nullptr, *rs = nullptr, *mixed = nullptr, *xn = nullptr, *ple = nullptr, *ple_hist = nullptr;
        float *qkv = nullptr, *hb = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *idx_raw = nullptr, *qidx = nullptr, *scores = nullptr, *attn = nullptr, *attn32 = nullptr, *attn_scr = nullptr;
        float *router_logits = nullptr, *w = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr, *shared = nullptr;
        float *head_mixed = nullptr, *logits = nullptr;
        uint16_t* sh_bf16 = nullptr;
        uint8_t* xq = nullptr;
        ~RefWs() {
            if (arena && dev >= 0) {
                OnDevice on(dev);
                cudaFree(arena);
            }
        }
    } ref;
    ref.dev = d0;
    {
        OnDevice on0(d0);
        auto carve = [&](Bump& b) {
            ref.tok = b.take<int32_t>(1);
            ref.step = b.take<int32_t>(kStepCount);
            ref.pos = b.take<int32_t>(NH + NKV + IQ);
            ref.emb = b.take<float>(N);
            ref.R = b.take<float>(HC * N);
            ref.bo = b.take<float>(N);
            ref.inj = b.take<float>(HC);
            ref.inj2 = b.take<float>(HC);
            ref.lo = b.take<float>((uint64_t) g.hc_lr);
            ref.rs = b.take<float>(HC);
            ref.mixed = b.take<float>(N);
            ref.xn = b.take<float>(HC * N);
            ref.ple = b.take<float>(N);
            ref.ple_hist = b.take<float>(HS);
            ref.xq = b.take<uint8_t>(native_q8_1_bytes((int) max_in, 1));
            ref.qkv = b.take<float>(C);
            ref.hb = b.take<float>(C);
            ref.gate = b.take<float>(HV);
            ref.beta = b.take<float>(HV);
            ref.z = b.take<float>(ZV);
            ref.y = b.take<float>(ZV);
            ref.qfull = b.take<float>(NH * 2 * HD);
            ref.qcur = b.take<float>(NH * HD);
            ref.kcur = b.take<float>(NKV * HD);
            ref.vcur = b.take<float>(NKV * HD);
            ref.idx_raw = b.take<float>(ID);
            ref.qidx = b.take<float>(IQ * ID);
            ref.scores = b.take<float>((uint64_t) ref_max_blocks);
            ref.sel = b.take<int32_t>((uint64_t) ref_cap);
            ref.attn = b.take<float>(NH * HD);
            ref.attn32 = b.take<float>(NH * HD);
            ref.attn_scr = b.take<float>((uint64_t) ref_attn_scr);
            ref.router_logits = b.take<float>(NE);
            ref.ids = b.take<int32_t>(K);
            ref.w = b.take<float>(K);
            ref.sh_bf16 = b.take<uint16_t>(N);
            ref.sh_gate = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_up = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_g = b.take<float>(1);
            ref.shared = b.take<float>(N);
            ref.head_mixed = b.take<float>(N);
            ref.logits = b.take<float>((uint64_t) n_vocab_);
        };
        Bump sz{};
        carve(sz);
        if (!ck(cudaMalloc(&ref.arena, (size_t) sz.off), "check win ref arena", err) ||
            !ck(cudaMemset(ref.arena, 0, (size_t) sz.off), "check win zero ref arena", err))
            return false;
        Bump b{static_cast<uint8_t*>(ref.arena), 0};
        carve(b);
        if (ple_enabled_) {
            if (!ck(cudaMemcpy(ref.ple_hist, ss0_->ple.hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToDevice),
                    "check win ple_hist", err))
                return false;
        }
    }

    const std::vector<int32_t> all_miss((size_t) (g.n_layers * NE), -1);
    std::vector<float> ref_x_h((size_t) N), ref_exp_out((size_t) (K * N));
    std::vector<float> ref_sh((size_t) N), ref_ffn((size_t) N), ref_w_h((size_t) K), ref_ple_h((size_t) N);
    std::vector<int32_t> ref_ids_h((size_t) K);
    int32_t pv[2] = {ple_enabled_ ? ss0_->ple_prev[0] : 0, ple_enabled_ ? ss0_->ple_prev[1] : 0};

    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    auto restore_dispatch = [&]() {
        cpu_dispatch.layers = saved_layers;
        cpu_dispatch.host_res = saved_host_res;
        cpu_dispatch.plan = saved_plan;
        cpu_dispatch.pcie_num = saved_pcie;
        cpu_dispatch.peer = saved_peer;
        cpu_dispatch.ep2_sparse_miss = saved_sparse;
        cpu_dispatch.lookahead = saved_lookahead;
    };

    multi_chk_.T = T;
    multi_chk_.pos0 = pos0;
    multi_chk_.tokens.assign(tokens, tokens + T);
    multi_chk_.ref_R.resize((size_t) T);
    multi_chk_.ref_logits.resize((size_t) T);
    multi_chk_.ref_gdn0.resize((size_t) T);
    multi_chk_.ref_gdn_last.resize((size_t) T);
    multi_chk_.ref_qsa0_tail.resize((size_t) T);
    multi_chk_.ref_qsa1_tail.resize((size_t) T);
    if (ple_enabled_) multi_chk_.ref_ple_hist.resize((size_t) T);

    int32_t* const ref_pos_k = ref.pos + NH;
    int32_t* const ref_pos_i = ref_pos_k + NKV;

    for (int t = 0; t < T; ++t) {
        const int32_t tok_t = tokens[t];
        const int64_t pos_t = pos0 + t;
        if (ple_enabled_) {
            uint32_t ple_rows[PLE_N_HEADS];
            ngram_rows(&tok_t, pv, 1, ss0_->ple.consts, ple_rows);
            pv[0] = pv[1];
            pv[1] = tok_t;
            std::string perr;
            if (!ss0_->ple.table->gather_batch(ple_rows, 1, ref_ple_h.data(), perr)) {
                restore_dispatch();
                err = "ep2 check win: PLE gather failed: " + perr;
                return false;
            }
            OnDevice on0(d0);
            if (!ck(cudaMemcpy(ref.ple, ref_ple_h.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice),
                    "check win ple h2d", err)) {
                restore_dispatch();
                return false;
            }
        }
        {
            int32_t hstep[kStepCount];
            qsa_step_fill(hstep, pos_t, sh);
            std::vector<int32_t> hpos((size_t) (NH + NKV + IQ), (int32_t) pos_t);
            OnDevice on0(d0);
            cudaMemcpy(ref.tok, &tok_t, sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(ref.step, hstep, sizeof(hstep), cudaMemcpyHostToDevice);
            cudaMemcpy(ref.pos, hpos.data(), hpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            native_embed()->gather_dev(ref.tok, 1, ref.emb, r_[0].cs);
            broadcast_streams(ref.emb, ref.R, N, (int) HC, 1, r_[0].cs);
        }

        int64_t gi = 0, qi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const bool is_qsa = is_qsa_layer(g, l);
            {
                OnDevice on0(d0);
                const LayerView v(*wt0_, l);
                bool pending = (l > 0);
                if (l == 1 && ple_enabled_) {
                    float* normalized = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(r_[0].ple_scratch) + ple_block_scratch_bytes());
                    if (pending) gr_write(ref.R, ref.bo, ref.inj2, gs, ref.R, r_[0].cs);
                    PleOut po;
                    po.normalized = normalized;
                    po.result = ref.R;
                    ple_block(ref.ple, ref.R, ref.ple_hist, ss0_->ple.w, po, r_[0].ple_scratch, r_[0].cs);
                    ple_history_advance(ref.ple_hist, normalized, r_[0].cs);
                    pending = false;
                }
                const WeightRef* wn = v.get("hc_attn_norm.weight");
                const WeightRef* wd = v.get("hc_attn_down.weight");
                const WeightRef* wu = v.get("hc_attn_up.weight");
                const WeightRef* wi = v.get("hc_attn_inject.weight");
                FusedGrArgs a{};
                a.R = ref.R; a.R_out = ref.R; a.apply = pending;
                a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
                a.w_norm = static_cast<const float*>(wn->data);
                const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
                if (uq8) {
                    a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                    a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                    if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                    else a.w_inject = static_cast<const uint16_t*>(wi->data);
                } else {
                    a.w_down = static_cast<const uint16_t*>(wd->data);
                    a.w_up = static_cast<const uint16_t*>(wu->data);
                    a.w_inject = static_cast<const uint16_t*>(wi->data);
                    a.s_down = wd->q8_scale;
                    a.s_up = wu->q8_scale;
                }
                a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj; a.mixed = ref.mixed;
                fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);

                if (!is_qsa) {
                    const WeightRef* wqkv = v.get("attn_qkv.weight");
                    const WeightRef* wg = v.get("attn_gate.weight");
                    const WeightRef* wout = v.get("ssm_out.weight");
                    const WeightRef* wa = v.get("ssm_alpha.weight");
                    const WeightRef* wb = v.get("ssm_beta.weight");
                    const WeightRef* wc = v.get("ssm_conv1d.weight");
                    const WeightRef* wnm = v.get("ssm_norm.weight");
                    const WeightRef* wdt = v.get("ssm_dt.bias");
                    const WeightRef* wsa = v.get("ssm_a");
                    float* st = ss0_->gdn_state + (size_t) (gi - ss0_->gdn_ord0) * gdn_full_floats;
                    float* cv = st + (uint64_t) g.ssm_state_size * HV * g.ssm_state_size;
                    native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                    native_mmvq(wqkv->native_type, wqkv->native_data, ref.xq, ref.qkv, (int) N, (int) C, 1, r_[0].cs);
                    gdn_conv_l2_multi(cv, ref.qkv, static_cast<const float*>(wc->data), ref.hb, (int) C, (int) (2 * HK), EPS, 1, r_[0].cs, 0, true);
                    gdn_ab_multi(ref.mixed, static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                                 static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data),
                                 ref.gate, ref.beta, (int) N, (int) HV, 1, r_[0].cs);
                    native_mmvq(wg->native_type, wg->native_data, ref.xq, ref.z, (int) N, (int) ZV, 1, r_[0].cs);
                    gdn_step_norm_multi(st, ref.hb, (int) C, ref.gate, ref.beta, ref.z, static_cast<const float*>(wnm->data),
                                        EPS, ref.y, (int) HK, (int) HV, 1, r_[0].one, r_[0].cs, 0, nullptr);
                    native_quantize_q8_1(ref.y, ref.xq, (int) ZV, 1, r_[0].cs);
                    native_mmvq(wout->native_type, wout->native_data, ref.xq, ref.bo, (int) ZV, (int) N, 1, r_[0].cs);
                    ++gi;
                } else {
                    QsaState& st = ss0_->qsa_states[(size_t) qi];
                    const WeightRef* wq = v.get("attn_q.weight");
                    const WeightRef* wk = v.get("attn_k.weight");
                    const WeightRef* wv = v.get("attn_v.weight");
                    const WeightRef* wo = v.get("attn_output.weight");
                    const WeightRef* wqn = v.get("attn_q_norm.weight");
                    const WeightRef* wkn = v.get("attn_k_norm.weight");
                    const WeightRef* wik = v.get("indexer.k_proj.weight");
                    const WeightRef* wikn = v.get("indexer.k_norm.weight");
                    const WeightRef* wiq = v.get("indexer.q_proj.weight");
                    const WeightRef* wiqn = v.get("indexer.q_norm.weight");
                    native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                    bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wik->data), ref.idx_raw, ID, N, ID, 1, r_[0].cs);
                    native_mmvq(wk->native_type, wk->native_data, ref.xq, ref.kcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                    native_mmvq(wv->native_type, wv->native_data, ref.xq, ref.vcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.kcur, (int) HD, static_cast<const float*>(wkn->data), ref.kcur, (int) NKV, (int) HD,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref_pos_k, r_[0].cs);
                    qsa_kv_append_steps(st, ref.step, ref.kcur, ref.vcur, 1, sh, r_[0].cs);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    native_qsa_indexer_append_steps(ref.idx_raw, ref.step + kStepPos, kStepCount, 1, 0,
                                                    static_cast<const float*>(wikn->data), EPS, ib, sh, st.max_cells, rope_scaling(), r_[0].cs);
                    native_mmvq(wq->native_type, wq->native_data, ref.xq, ref.qfull, (int) N, (int) (NH * 2 * HD), 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.qfull, (int) (2 * HD), static_cast<const float*>(wqn->data), ref.qcur, (int) NH, (int) HD,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref.pos, r_[0].cs);
                    if (st.kv_rot) fwht256_inplace_cuda(ref.qcur, NH, r_[0].cs);
                    bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wiq->data), ref.qidx, IQ * ID, N, IQ * ID, 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.qidx, (int) ID, static_cast<const float*>(wiqn->data), ref.qidx, (int) IQ, (int) ID,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref_pos_i, r_[0].cs);
                    qsa_block_scores(st.idx_pooled, st.idx_dead, ref.qidx, ref.step, 1, ref_max_blocks, sh, ref.scores, r_[0].cs);
                    qsa_block_topk(ref.scores, ref.step, 1, ref_max_blocks, ref_cap, sh, ref.sel, r_[0].cs);
                    qsa_kv_resolve(st, g, ref.sel, ref.step, 1, ref_cap, r_[0].cs);
                    const QsaAttnPools pools = qsa_attn_pools(st);
                    qsa_decode_attn_batch(ref.qcur, pools, ref.sel, ref.step, ref_cap, sh, ref.attn_scr, ref.attn, 1, r_[0].cs);
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(ref.attn, NH, r_[0].cs);
                    native_qsa_gate_apply(ref.attn, ref.qfull, ref.attn32, (int) NH, (int) HD, r_[0].cs);
                    native_quantize_q8_1(ref.attn32, ref.xq, (int) (NH * HD), 1, r_[0].cs);
                    native_mmvq(wo->native_type, wo->native_data, ref.xq, ref.bo, (int) (NH * HD), (int) N, 1, r_[0].cs);
                    ++qi;
                }

                const WeightRef* wn2 = v.get("hc_ffn_norm.weight");
                const WeightRef* wd2 = v.get("hc_ffn_down.weight");
                const WeightRef* wu2 = v.get("hc_ffn_up.weight");
                const WeightRef* wi2 = v.get("hc_ffn_inject.weight");
                const WeightRef* wr = v.get("ffn_gate_inp.weight");
                const WeightRef* wgi = v.get("ffn_gate_inp_shexp.weight");
                const WeightRef* wsg = v.get("ffn_gate_shexp.weight");
                const WeightRef* wsu = v.get("ffn_up_shexp.weight");
                const WeightRef* wsd = v.get("ffn_down_shexp.weight");
                FusedGrArgs af{};
                af.R = ref.R; af.R_out = ref.R; af.apply = true;
                af.bo_prev = ref.bo; af.inj_prev = ref.inj;
                af.w_norm = static_cast<const float*>(wn2->data);
                const bool uq8_2 = (wd2->hc_q8 != nullptr && wu2->hc_q8 != nullptr);
                if (uq8_2) {
                    af.q8_down = static_cast<const uint8_t*>(wd2->hc_q8);
                    af.q8_up = static_cast<const uint8_t*>(wu2->hc_q8);
                    if (wi2->hc_q8 != nullptr) af.q8_inject = static_cast<const uint8_t*>(wi2->hc_q8);
                    else af.w_inject = static_cast<const uint16_t*>(wi2->data);
                } else {
                    af.w_down = static_cast<const uint16_t*>(wd2->data);
                    af.w_up = static_cast<const uint16_t*>(wu2->data);
                    af.w_inject = static_cast<const uint16_t*>(wi2->data);
                    af.s_down = wd2->q8_scale;
                    af.s_up = wu2->q8_scale;
                }
                af.eps = EPS; af.lo = ref.lo; af.rs = ref.rs; af.inject_out = ref.inj2; af.mixed = ref.mixed;
                fused_gr_read_multi(&af, 1, ref.xn, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wr->data), ref.router_logits, NE, N, NE, 1, r_[0].cs);
#ifdef STRATA_Q4_OPT
                native_router_topk_logits(ref.router_logits, ref.ids, ref.w, 1, r_[0].cs);
#else
                native_router_topk(ref.router_logits, ref.ids, ref.w, (int) NE, (int) K, 1, r_[0].cs);
#endif
                NativeSharedWeights nsw;
                nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
                nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
                nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
                nsw.q8_1 = ref.xq;
                if (!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(ref.mixed, ref.sh_bf16, N, r_[0].cs);
                shared_expert_multi(1, ref.mixed, ref.sh_bf16, nsw, static_cast<const uint16_t*>(wgi->data),
                                    ref.sh_gate, ref.sh_up, ref.sh_g, ref.shared, N, g.n_ff_shexp, r_[0].cs);
                if (!ck(cudaStreamSynchronize(r_[0].cs), "check win ref ffn", err)) { restore_dispatch(); return false; }
                cudaMemcpy(ref_x_h.data(), ref.mixed, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_ids_h.data(), ref.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_w_h.data(), ref.w, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_sh.data(), ref.shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            }
            cpu_dispatch.host_res = all_miss.data();
            cpu_dispatch.plan = nullptr;
            cpu_dispatch.pcie_num = 0;
            cpu_dispatch.peer = nullptr;
            cpu_dispatch.layers = l;
            expert_pool_dispatch_multi(cpu_dispatch, ref_x_h.data(), ref_ids_h.data(), 1, K, ref_exp_out.data());
            if (cpu_dispatch.failed) {
                restore_dispatch();
                err = "ep2 check win: ref expert dispatch failed";
                return false;
            }
            for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] = ref_sh[(size_t) i];
            for (int64_t j = 0; j < K; ++j) {
                const float wj = ref_w_h[(size_t) j];
                const float* yj = ref_exp_out.data() + (size_t) j * (size_t) N;
                for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] += wj * yj[(size_t) i];
            }
            OnDevice on0(d0);
            cudaMemcpy(ref.bo, ref_ffn.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        }

        {
            OnDevice on0(d0);
            const WeightRef* hn = wt0_->find("output_hc_norm.weight");
            const WeightRef* hd = wt0_->find("output_hc_down.weight");
            const WeightRef* hu = wt0_->find("output_hc_up.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = true;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
            a.w_norm = static_cast<const float*>(hn->data);
            const bool uq8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(hd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(hu->hc_q8);
            } else {
                a.w_down = static_cast<const uint16_t*>(hd->data);
                a.w_up = static_cast<const uint16_t*>(hu->data);
                a.s_down = hd->q8_scale;
                a.s_up = hu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.mixed = ref.head_mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
            native_quantize_q8_1(ref.head_mixed, ref.xq, (int) N, 1, r_[0].cs);
            if (head0_->is_split()) head0_->run_logits_split(ref.xq, ref.logits, 1, r_[0].cs);
            else native_mmvq(head0_->type(), head0_->weights(), ref.xq, ref.logits, (int) N, (int) n_vocab_, 1, r_[0].cs);
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check win ref head", err)) { restore_dispatch(); return false; }

            multi_chk_.ref_R[(size_t) t].resize((size_t) (HC * N));
            multi_chk_.ref_logits[(size_t) t].resize((size_t) n_vocab_);
            multi_chk_.ref_gdn0[(size_t) t].resize((size_t) gdn_full_floats);
            multi_chk_.ref_gdn_last[(size_t) t].resize((size_t) gdn_full_floats);
            multi_chk_.ref_qsa0_tail[(size_t) t].resize((size_t) TS);
            multi_chk_.ref_qsa1_tail[(size_t) t].resize((size_t) TS);
            cudaMemcpy(multi_chk_.ref_R[(size_t) t].data(), ref.R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_logits[(size_t) t].data(), ref.logits, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_gdn0[(size_t) t].data(), ss0_->gdn_state, (size_t) gdn_full_floats * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_gdn_last[(size_t) t].data(),
                       ss0_->gdn_state + (size_t) (nG - 1 - ss0_->gdn_ord0) * gdn_full_floats,
                       (size_t) gdn_full_floats * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_qsa0_tail[(size_t) t].data(), ss0_->qsa_states[0].idx_tail, (size_t) TS * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_qsa1_tail[(size_t) t].data(), ss0_->qsa_states[1].idx_tail, (size_t) TS * sizeof(float), cudaMemcpyDeviceToHost);
            if (ple_enabled_) {
                multi_chk_.ref_ple_hist[(size_t) t].resize((size_t) HS);
                cudaMemcpy(multi_chk_.ref_ple_hist[(size_t) t].data(), ref.ple_hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToHost);
            }
        }
    }

    restore_dispatch();
    multi_chk_.pending = true;
    return true;
}

void Ep2Decode::report_check_window_forward(const int32_t* out) {
    if (!multi_chk_.pending) return;
    const int T = multi_chk_.T;
    const int64_t HCN = g_.hc * g_.n_embd;
    std::vector<float> ep2_R((size_t) (T * HCN));
    {
        OnDevice on0(r_[0].dev);
        cudaMemcpy(ep2_R.data(), r_[0].R, ep2_R.size() * sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto vec_err = [](const float* a, const float* b, size_t n, float& max_abs, float& rel_l2) {
        double d2 = 0.0, n2 = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
            d2 += (double) d * (double) d;
            n2 += (double) a[i] * (double) a[i];
        }
        max_abs = ma;
        rel_l2 = (float) (std::sqrt(d2) / std::max(std::sqrt(n2), 1e-12));
    };
    auto argmax = [](const std::vector<float>& v, float& best_val) -> int {
        int bi = 0;
        float bv = v.empty() ? -1e30f : v[0];
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i] > bv) { bv = v[i]; bi = (int) i; }
        }
        best_val = bv;
        return bi;
    };

    std::fprintf(stderr, "strata ep2 check (MTP verify T=%d, pos=%lld, hc=%s, gdn=%s):\n",
                 T, (long long) multi_chk_.pos0, hc_q8_active_ ? "Q8_0" : "BF16",
                 gdn_grouped_ ? "grouped" : "tiled");
    std::vector<float> ep2_lg((size_t) n_vocab_);
    for (int t = 0; t < T; ++t) {
        copy_logits(t, ep2_lg.data());
        float ma_r = 0, rl_r = 0, ma_l = 0, rl_l = 0;
        vec_err(multi_chk_.ref_R[(size_t) t].data(), ep2_R.data() + (size_t) t * (size_t) HCN, (size_t) HCN, ma_r, rl_r);
        vec_err(multi_chk_.ref_logits[(size_t) t].data(), ep2_lg.data(), (size_t) n_vocab_, ma_l, rl_l);
        float rv = 0, ev = 0;
        const int r_id = argmax(multi_chk_.ref_logits[(size_t) t], rv);
        const int e_id = argmax(ep2_lg, ev);
        std::fprintf(stderr,
                     "  row %d tok=%d: final_R max=%.3e rel=%.3e | logits max=%.3e rel=%.3e | REF top1=%d(%.4f) EP2 top1=%d(%.4f) out=%d [%s]\n",
                     t, (int) multi_chk_.tokens[(size_t) t], ma_r, rl_r, ma_l, rl_l,
                     r_id, rv, e_id, ev, (int) out[t], r_id == e_id ? "MATCH" : "DIFF");
    }
    std::fflush(stderr);
    multi_chk_.ref_R.clear();
    multi_chk_.ref_logits.clear();
}

void Ep2Decode::report_check_window_commit(int n_keep) {
    if (!multi_chk_.pending) return;
    const int k = std::max(0, std::min(n_keep - 1, multi_chk_.T - 1));
    const int64_t S = g_.ssm_state_size, HV = g_.ssm_v_heads, HVH = g_half_.ssm_v_heads;
    const int64_t C = g_.ssm_conv_channels, CH = g_half_.ssm_conv_channels;
    const int64_t DC = g_.ssm_d_conv - 1;
    const int64_t nG = g_.n_gdn_layers();
    const uint64_t gdn_full_floats = (uint64_t) S * HV * S + (uint64_t) C * DC;
    const uint64_t gdn_half_floats = (uint64_t) S * HVH * S + (uint64_t) CH * DC;
    const uint64_t full_conv_off = (uint64_t) S * HV * S;
    const uint64_t half_conv_off = (uint64_t) S * HVH * S;
    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    const int64_t TS = (sh.idx_block - 1) * sh.idx_dim;
    const int64_t HS = (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        float ma = 0.0f;
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
        }
        return ma;
    };

    auto check_gdn_layer = [&](int64_t gi, const std::vector<float>& ref_full) -> float {
        std::vector<float> h0((size_t) gdn_half_floats), h1((size_t) gdn_half_floats);
        { OnDevice on0(r_[0].dev); cudaMemcpy(h0.data(), r_[0].gdn_state + (size_t) gi * gdn_half_floats, h0.size() * 4, cudaMemcpyDeviceToHost); }
        { OnDevice on1(r_[1].dev); cudaMemcpy(h1.data(), r_[1].gdn_state + (size_t) gi * gdn_half_floats, h1.size() * 4, cudaMemcpyDeviceToHost); }
        std::vector<float> merged((size_t) gdn_full_floats, 0.0f);
        const std::vector<float>* hr[2] = {&h0, &h1};
        for (int rk = 0; rk < 2; ++rk) {
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, g_.ssm_k_heads, g_.ssm_v_heads);
            int64_t sv = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t wf = (size_t) sl.v[vi].count * (size_t) S;
                for (int64_t row = 0; row < S; ++row) {
                    const float* sp = hr[rk]->data() + (size_t) (row * HVH + sv) * (size_t) S;
                    float* dp = merged.data() + (size_t) (row * HV + sl.v[vi].begin) * (size_t) S;
                    std::copy(sp, sp + wf, dp);
                }
                sv += sl.v[vi].count;
            }
            const float* scv = hr[rk]->data() + half_conv_off;
            float* dcv = merged.data() + full_conv_off;
            auto copy_cv = [&](int64_t dst_ch, int64_t src_ch, int64_t cnt) {
                std::copy(scv + (size_t) src_ch * (size_t) DC,
                          scv + (size_t) (src_ch + cnt) * (size_t) DC,
                          dcv + (size_t) dst_ch * (size_t) DC);
            };
            int64_t sc = 0;
            copy_cv(sl.q.begin * S, sc, sl.q.count * S);
            sc += sl.q.count * S;
            copy_cv(g_.ssm_k_heads * S + sl.k.begin * S, sc, sl.k.count * S);
            sc += sl.k.count * S;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                copy_cv(2 * g_.ssm_k_heads * S + sl.v[vi].begin * S, sc, sl.v[vi].count * S);
                sc += sl.v[vi].count * S;
            }
        }
        return max_diff(ref_full, merged);
    };

    const float gdn0_err = check_gdn_layer(0, multi_chk_.ref_gdn0[(size_t) k]);
    const float gdnL_err = check_gdn_layer(nG - 1, multi_chk_.ref_gdn_last[(size_t) k]);

    std::vector<float> q0((size_t) TS), q1((size_t) TS);
    { OnDevice on0(r_[0].dev); cudaMemcpy(q0.data(), r_[0].qsa_states[0].idx_tail, q0.size() * 4, cudaMemcpyDeviceToHost); }
    { OnDevice on1(r_[1].dev); cudaMemcpy(q1.data(), r_[1].qsa_states[1].idx_tail, q1.size() * 4, cudaMemcpyDeviceToHost); }
    const float q0_err = max_diff(multi_chk_.ref_qsa0_tail[(size_t) k], q0);
    const float q1_err = max_diff(multi_chk_.ref_qsa1_tail[(size_t) k], q1);

    float ple0_err = 0.0f, ple1_err = 0.0f;
    if (ple_enabled_) {
        std::vector<float> p0((size_t) HS), p1((size_t) HS);
        { OnDevice on0(r_[0].dev); cudaMemcpy(p0.data(), r_[0].ple_hist, p0.size() * 4, cudaMemcpyDeviceToHost); }
        { OnDevice on1(r_[1].dev); cudaMemcpy(p1.data(), r_[1].ple_hist, p1.size() * 4, cudaMemcpyDeviceToHost); }
        ple0_err = max_diff(multi_chk_.ref_ple_hist[(size_t) k], p0);
        ple1_err = max_diff(multi_chk_.ref_ple_hist[(size_t) k], p1);
    }

    std::fprintf(stderr,
                 "strata ep2 check commit (T=%d, n_keep=%d, pos=%lld): gdn0 max=%.3e | gdn%lld max=%.3e | qsa0_tail r0=%.3e qsa1_tail r1=%.3e | ple r0=%.3e r1=%.3e\n",
                 multi_chk_.T, n_keep, (long long) multi_chk_.pos0, gdn0_err, (long long) (nG - 1), gdnL_err,
                 q0_err, q1_err, ple0_err, ple1_err);
    std::fflush(stderr);
    multi_chk_ = MultiCheckState{};
}

}  // namespace strata::core
