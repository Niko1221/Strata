// ink_sy_runner.h - Complete Intel Arc SYCL SG16 48-Visit Inkling-2-Mini Runner
// CRITICAL BATTLEMAGE B70 RULE: Strictly INK_REQD_SG16 (zero SG8!).
// 100% bit-exact architecture match to inkling2_loop.py & ink_metal_runner.h:
//   - All builds: SQ-20 (SF4+MX8), SQ-15 (SF4+S3/S4/S5_K), SQ-10 (S2/S3_K+SF4)
//   - 1, 4, 8, 32, 64 concurrent slots with 3x loop-weighted VRAM placement (8/12/16/32 GB cards)
//   - On-GPU DSpark Block-8 Recurrent Markov drafter (linearity-fused unembed(cur+corr): 7 unembeds vs 15!)
//   - Zero-replay O(1) ShortConv rollback for speculative verification
//   - Native SYCL Vision ViT integration
// 100% MIT clean-room implementation.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "ink_sy_codecs.h"
#include "ink_sy_xmx.h"
#include "ink_sy_common.h"
#include "ink_sy_dspark.h"
#include "ink_sy_fit.h"
#include "ink_sy_hybrid.h"
#include "ink_sy_intelarc_xmx.h"
#include "ink_sy_ops.h"
#include "ink_sy_b70_megakernels.h"
#include "ink_sy_b70_gguf.h"
#include "ink_sy_dflash2.h"
#include "ink_sy_vision.h"

namespace ink_sycl {

struct InkSyRunner {
    InkSyModel* mod = nullptr;
    int max_slots = 1;
    int max_ctx = 4096;
    int max_batch = 256;
    bool use_dspark = true;
    bool use_dflash2 = false;
    bool use_fp8_kv = false;
    bool use_bf16_sc = false;

    std::vector<int> visit_kv_stride;
    std::vector<uint8_t> visit_fp8;
    std::vector<half*> kv_k;
    std::vector<half*> kv_v;
    std::vector<uint8_t*> kv_k_fp8;
    std::vector<uint8_t*> kv_v_fp8;
    std::vector<half*> kv_k_sc;
    std::vector<half*> kv_v_sc;
    half* b_k_chunk = nullptr;
    half* b_v_chunk = nullptr;
    std::vector<float*> sc_hist_k;
    std::vector<float*> sc_hist_v;
    std::vector<float*> sc_hist_attn;
    std::vector<float*> sc_hist_mlp;
    std::vector<uint16_t*> sc_hist_k16;
    std::vector<uint16_t*> sc_hist_v16;
    std::vector<uint16_t*> sc_hist_attn16;
    std::vector<uint16_t*> sc_hist_mlp16;

    // Pre-verify snapshot buffers + per-step verify ring [48] x [8, 3, C] for O(1) zero-replay rollback!
    std::vector<float*> sc_snap_k;
    std::vector<float*> sc_snap_v;
    std::vector<float*> sc_snap_attn;
    std::vector<float*> sc_snap_mlp;
    std::vector<float*> sc_ring_k;
    std::vector<float*> sc_ring_v;
    std::vector<float*> sc_ring_attn;
    std::vector<float*> sc_ring_mlp;
    std::vector<uint16_t*> sc_snap_k16;
    std::vector<uint16_t*> sc_snap_v16;
    std::vector<uint16_t*> sc_snap_attn16;
    std::vector<uint16_t*> sc_snap_mlp16;
    std::vector<uint16_t*> sc_ring_k16;
    std::vector<uint16_t*> sc_ring_v16;
    std::vector<uint16_t*> sc_ring_attn16;
    std::vector<uint16_t*> sc_ring_mlp16;
    int last_ver_slot = -1, last_ver_pos0 = -1, last_ver_m = 0;

    // GPU-side active-expert bucket planner + Top-128 candidate extraction + DFlash 2
#if INK_SY_HAS_JOINT_MATRIX
    InkSyMoeBuckets* b_moe_bk = nullptr;
#endif
    float* b_cand_val = nullptr;
    int32_t* b_cand_idx = nullptr;
    uint8_t* b_cand_fin = nullptr;
    float* b_top_stg_v = nullptr;
    int32_t* b_top_stg_i = nullptr;
    float* b_top_stg_rem = nullptr;
    uint8_t* b_top_stg_fin = nullptr;
    std::vector<uint8_t> layer_gu_fmt;
    std::vector<uint8_t> layer_dn_fmt;
    std::vector<uint32_t> layer_gguf_gu_type;
    std::vector<uint32_t> layer_gguf_dn_type;
    InkSyQ8_1_G32* b_gguf_xq = nullptr;
    InkSyQ8_1_G32* b_gguf_hq = nullptr;
    InkSyDFlash2 df2;

    // DSpark persistent state
    half* dsp_ctx_k[3]{};
    half* dsp_ctx_v[3]{};
    float* dsp_frnn_slot = nullptr;   // [max_slots, D]
    float* dsp_frnn_tmp = nullptr;    // [max_batch, D]
    float* bd_cur = nullptr;
    float* bd_res = nullptr;
    float* bd_h = nullptr;
    float* bd_q = nullptr;
    float* bd_k = nullptr;
    float* bd_v = nullptr;
    float* bd_ao = nullptr;
    float* bd_proj = nullptr;
    float* bd_mg = nullptr;
    float* bd_mu = nullptr;
    float* bd_mh = nullptr;
    float* bd_logits = nullptr;       // [vocab_padded] (reused across the 7 Markov steps via linearity!)
    float* bd_state = nullptr;        // [256]
    float* bd_joint = nullptr;        // [5120]
    float* bd_rproj = nullptr;        // [768]
    float* bd_latent = nullptr;       // [256]
    float* bd_corr = nullptr;         // [D]
    float* bd_comb = nullptr;         // [D] = cur[s] + corr
    float* bd_part_v = nullptr;       // [256]
    int* bd_part_i = nullptr;         // [256]
    int* bd_tok_chain = nullptr;      // [8]

    // Per-step activations
    int* b_slot_ids = nullptr;
    int* b_pos = nullptr;
    int* b_tok_ids = nullptr;
    uint8_t* b_is_img = nullptr;
    float* b_img_emb = nullptr;
    int* b_active_slots = nullptr;
    int* b_slot_tok_off = nullptr;
    int* b_slot_tok_cnt = nullptr;
    int* b_slot_tok_idx = nullptr;
    int* b_meta_pack = nullptr;       // coalesced metadata upload buffer (7 BCS H2D -> 1 for M=2..64, 0 for M=1!)

    float* b_cur = nullptr;
    float* b_res = nullptr;
    float* b_blocks = nullptr;
    float* b_prelude = nullptr;
    float* b_bank_blk = nullptr;
    float* b_bank_out = nullptr;
    float* b_msgs = nullptr;
    float* b_in3 = nullptr;
    float* b_cat = nullptr;
    float* b_ctrl_gate = nullptr;

    float* b_q = nullptr;
    float* b_k_raw = nullptr;
    float* b_v_raw = nullptr;
    float* b_k = nullptr;
    float* b_v = nullptr;
    float* b_r = nullptr;
    float* b_kd_taps = nullptr;
    float* b_vd_taps = nullptr;
    float* b_sinks = nullptr;
    float* b_gate_attn = nullptr;
    float* b_attn_out = nullptr;
    float* b_wo_raw = nullptr;
    float* b_wo = nullptr;

    float* b_mlp_in = nullptr;
    float* b_r_logits = nullptr;
    int* b_topk_idx = nullptr;
    float* b_topk_w = nullptr;
    int* b_moe_uexp = nullptr;
    int* b_moe_uoff = nullptr;
    int* b_moe_ucnt = nullptr;
    int* b_moe_pairs = nullptr;
    int* b_moe_n_uniq = nullptr;
    float* b_moe_h = nullptr;
    float* b_moe_yp = nullptr;
    float* b_moe_raw = nullptr;
    float* b_moe_out = nullptr;

    // Dual-GPU EP peer buffers (allocated on GPU 1 when mod->ep2_active)
    float* g1_mlp_in = nullptr;
    int* g1_topk_idx = nullptr;
    float* g1_topk_w = nullptr;
    int* g1_moe_uexp = nullptr;
    int* g1_moe_uoff = nullptr;
    int* g1_moe_ucnt = nullptr;
    int* g1_moe_pairs = nullptr;
    int* g1_moe_n_uniq = nullptr;
    float* g1_moe_h = nullptr;
    float* g1_moe_yp = nullptr;
    float* g1_moe_raw = nullptr;
    float* g0_ep_y1 = nullptr;      // on GPU 0 (receives GPU 1 partial sum)
    float* h_ep_x = nullptr;        // pinned host bounce for non-P2P topologies
    int* h_ep_idx = nullptr;
    float* h_ep_w = nullptr;
    float* h_ep_y1 = nullptr;

    float* b_h_out = nullptr;
    float* b_h_norm = nullptr;
    float* b_logits = nullptr;
    int* b_argmax = nullptr;
    float* b_taps4 = nullptr;

    // Pinned host USM staging for zero-wait H2D/D2H step metadata, argmax & top-128 candidates
    int* h_meta_stage = nullptr;
    int* h_argmax_stage = nullptr;
    float* h_cand_val = nullptr;
    int32_t* h_cand_idx = nullptr;
    uint8_t* h_cand_fin = nullptr;
    bool b_is_img_dirty = true;

    int8_t* xq_s8_dev = nullptr;
    float* xsc_dev = nullptr;
    int8_t* xq3_s8_dev = nullptr;
    float* xsc3_dev = nullptr;
    float* b_attn_sk_m = nullptr;
    float* b_attn_sk_l = nullptr;
    float* b_attn_sk_o = nullptr;
    uint64_t* b_tail_stats = nullptr;
    float* sc_hist_slab = nullptr;
    float* sc_snap_slab = nullptr;
    float* sc_ring_slab = nullptr;
    uint16_t* sc_hist_slab16 = nullptr;
    uint16_t* sc_snap_slab16 = nullptr;
    uint16_t* sc_ring_slab16 = nullptr;
    int kScRingSteps = 8;   // ShortConv rows kept for a verify window: 16 on Battlemage (tree verify), 8 elsewhere (set in init)

    // Quest [k_min, k_max] block summaries (--turbo FP8 KV) & Step 4 Zero-Rollback Speculative Tree scratch
    int quest_max_blks = 0;
    std::vector<half*> kv_q_min;
    std::vector<half*> kv_q_max;
    int32_t* b_quest_sel_blks = nullptr;
    int32_t* b_quest_sel_cnt  = nullptr;

    half*    tree_kv_k_slab     = nullptr;
    half*    tree_kv_v_slab     = nullptr;
    uint8_t* tree_kv_k_fp8_slab = nullptr;
    uint8_t* tree_kv_v_fp8_slab = nullptr;
    half*    tree_kv_k_sc_slab  = nullptr;
    half*    tree_kv_v_sc_slab  = nullptr;
    InkSyTreeVisitDesc* d_tree_vdesc = nullptr;
    InkSyTreeMeta* b_tree_meta        = nullptr;
    InkSyTreeMeta* h_tree_meta_stage  = nullptr;
    InkSyWinPath*  b_win_path         = nullptr;
    InkSyWinPath*  h_win_path_stage   = nullptr;
    float*         b_tree_taps4       = nullptr;
    int*           b_win_slots        = nullptr;
    int*           b_win_pos          = nullptr;
    int*           h_win_sp_stage     = nullptr;

    InkSyVision vis;
    InkSyHybridEngine hybrid;

#if defined(SYCL_EXT_ONEAPI_GRAPH)
    using GraphExec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    std::unordered_map<uint64_t, GraphExec> graphs;
    std::shared_ptr<GraphExec> tree_commit_graph_exec;
    bool tree_commit_graph_failed = false;
    int gm1_seen = 0;
    int gm12_seen = 0;
    int gm16_seen = 0;
#endif
    bool graph_failed = false;

    ~InkSyRunner() { release(); }

    void release() {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        if (!graphs.empty() || tree_commit_graph_exec) {
            try { wait(); } catch (...) {}
            graphs.clear();
            tree_commit_graph_exec.reset();
        }
        tree_commit_graph_failed = false;
        gm1_seen = 0;
        gm12_seen = 0;
        gm16_seen = 0;
#endif
        hybrid.release();
        df2.release();
        for (auto* p : kv_k) dfree(p);
        for (auto* p : kv_v) dfree(p);
        for (auto* p : kv_k_fp8) dfree(p);
        for (auto* p : kv_v_fp8) dfree(p);
        for (auto* p : kv_k_sc) dfree(p);
        for (auto* p : kv_v_sc) dfree(p);
        for (auto* p : kv_q_min) dfree(p);
        for (auto* p : kv_q_max) dfree(p);
        dfree(b_quest_sel_blks); dfree(b_quest_sel_cnt);
        b_quest_sel_blks = b_quest_sel_cnt = nullptr;
        quest_max_blks = 0;
        kv_q_min.clear(); kv_q_max.clear();
        dfree(tree_kv_k_slab); dfree(tree_kv_v_slab);
        dfree(tree_kv_k_fp8_slab); dfree(tree_kv_v_fp8_slab);
        dfree(tree_kv_k_sc_slab); dfree(tree_kv_v_sc_slab);
        dfree(d_tree_vdesc);
        dfree(b_tree_meta); dfree(h_tree_meta_stage);
        dfree(b_win_path);  dfree(h_win_path_stage);
        dfree(b_tree_taps4);
        dfree(b_win_slots); dfree(b_win_pos); dfree(h_win_sp_stage);
        tree_kv_k_slab = tree_kv_v_slab = nullptr;
        tree_kv_k_fp8_slab = tree_kv_v_fp8_slab = nullptr;
        tree_kv_k_sc_slab = tree_kv_v_sc_slab = nullptr;
        d_tree_vdesc = nullptr;
        b_tree_meta = h_tree_meta_stage = nullptr;
        b_win_path = h_win_path_stage = nullptr;
        b_tree_taps4 = nullptr;
        b_win_slots = b_win_pos = h_win_sp_stage = nullptr;
        dfree(b_k_chunk); dfree(b_v_chunk); b_k_chunk = b_v_chunk = nullptr;
        dfree(sc_hist_slab); dfree(sc_snap_slab); dfree(sc_ring_slab);
        dfree(sc_hist_slab16); dfree(sc_snap_slab16); dfree(sc_ring_slab16);
        sc_hist_slab = sc_snap_slab = sc_ring_slab = nullptr;
        sc_hist_slab16 = sc_snap_slab16 = sc_ring_slab16 = nullptr;
        kv_k.clear(); kv_v.clear(); kv_k_fp8.clear(); kv_v_fp8.clear(); kv_k_sc.clear(); kv_v_sc.clear();
        visit_fp8.clear();
        sc_hist_k.clear(); sc_hist_v.clear(); sc_hist_attn.clear(); sc_hist_mlp.clear();
        sc_hist_k16.clear(); sc_hist_v16.clear(); sc_hist_attn16.clear(); sc_hist_mlp16.clear();
        sc_snap_k.clear(); sc_snap_v.clear(); sc_snap_attn.clear(); sc_snap_mlp.clear();
        sc_ring_k.clear(); sc_ring_v.clear(); sc_ring_attn.clear(); sc_ring_mlp.clear();
        sc_snap_k16.clear(); sc_snap_v16.clear(); sc_snap_attn16.clear(); sc_snap_mlp16.clear();
        sc_ring_k16.clear(); sc_ring_v16.clear(); sc_ring_attn16.clear(); sc_ring_mlp16.clear();
#if INK_SY_HAS_JOINT_MATRIX
        dfree(b_moe_bk); b_moe_bk = nullptr;
#endif
        dfree(b_cand_val); dfree(b_cand_idx); dfree(b_cand_fin);
        b_cand_val = nullptr; b_cand_idx = nullptr; b_cand_fin = nullptr;
        dfree(b_top_stg_v); dfree(b_top_stg_i); dfree(b_top_stg_rem); dfree(b_top_stg_fin);
        b_top_stg_v = nullptr; b_top_stg_i = nullptr; b_top_stg_rem = nullptr; b_top_stg_fin = nullptr;
        layer_gu_fmt.clear(); layer_dn_fmt.clear();
        layer_gguf_gu_type.clear(); layer_gguf_dn_type.clear();
        dfree(b_gguf_xq); dfree(b_gguf_hq);
        b_gguf_xq = nullptr; b_gguf_hq = nullptr;
        use_dflash2 = false; use_fp8_kv = false; use_bf16_sc = false;

        for (int i = 0; i < 3; ++i) { dfree(dsp_ctx_k[i]); dfree(dsp_ctx_v[i]); dsp_ctx_k[i] = dsp_ctx_v[i] = nullptr; }
        dfree(dsp_frnn_slot); dfree(dsp_frnn_tmp);
        dfree(bd_cur); dfree(bd_res); dfree(bd_h); dfree(bd_q); dfree(bd_k); dfree(bd_v);
        dfree(bd_ao); dfree(bd_proj); dfree(bd_mg); dfree(bd_mu); dfree(bd_mh);
        dfree(bd_logits); dfree(bd_state); dfree(bd_joint); dfree(bd_rproj); dfree(bd_latent);
        dfree(bd_corr); dfree(bd_comb); dfree(bd_part_v); dfree(bd_part_i); dfree(bd_tok_chain);

        dfree(b_slot_ids); dfree(b_pos); dfree(b_tok_ids); dfree(b_is_img); dfree(b_img_emb);
        dfree(b_active_slots); dfree(b_slot_tok_off); dfree(b_slot_tok_cnt); dfree(b_slot_tok_idx);
        dfree(b_meta_pack); b_meta_pack = nullptr;
        dfree(b_cur); dfree(b_res); dfree(b_blocks); dfree(b_prelude); dfree(b_bank_blk); dfree(b_bank_out);
        dfree(b_msgs); dfree(b_in3); dfree(b_cat); dfree(b_ctrl_gate);
        dfree(b_q); dfree(b_k_raw); dfree(b_v_raw); dfree(b_k); dfree(b_v); dfree(b_r);
        dfree(b_kd_taps); dfree(b_vd_taps); dfree(b_sinks); dfree(b_gate_attn); dfree(b_attn_out);
        dfree(b_wo_raw); dfree(b_wo);
        dfree(b_mlp_in); dfree(b_r_logits); dfree(b_topk_idx); dfree(b_topk_w);
        dfree(b_moe_uexp); dfree(b_moe_uoff); dfree(b_moe_ucnt); dfree(b_moe_pairs); dfree(b_moe_n_uniq);
        dfree(b_moe_h); dfree(b_moe_yp); dfree(b_moe_raw); dfree(b_moe_out);
        if (mod && mod->q_peer) {
            try { mod->q_peer->wait(); } catch (...) {}
            auto pfree = [&](auto*& p) { if (p) { sycl::free(p, *mod->q_peer); p = nullptr; } };
            pfree(g1_mlp_in); pfree(g1_topk_idx); pfree(g1_topk_w);
            pfree(g1_moe_uexp); pfree(g1_moe_uoff); pfree(g1_moe_ucnt);
            pfree(g1_moe_pairs); pfree(g1_moe_n_uniq);
            pfree(g1_moe_h); pfree(g1_moe_yp); pfree(g1_moe_raw);
        }
        dfree(g0_ep_y1); g0_ep_y1 = nullptr;
        dfree(h_ep_x); h_ep_x = nullptr;
        dfree(h_ep_idx); h_ep_idx = nullptr;
        dfree(h_ep_w); h_ep_w = nullptr;
        dfree(h_ep_y1); h_ep_y1 = nullptr;
        dfree(b_h_out); dfree(b_h_norm); dfree(b_logits); dfree(b_argmax); dfree(b_taps4);
        dfree(h_meta_stage); dfree(h_argmax_stage);
        dfree(h_cand_val); dfree(h_cand_idx); dfree(h_cand_fin);
        h_meta_stage = nullptr; h_argmax_stage = nullptr;
        h_cand_val = nullptr; h_cand_idx = nullptr; h_cand_fin = nullptr;
        b_is_img_dirty = true;
        dfree(xq_s8_dev); dfree(xsc_dev);
        dfree(xq3_s8_dev); dfree(xsc3_dev);
        dfree(b_attn_sk_m); dfree(b_attn_sk_l); dfree(b_attn_sk_o);
        dfree(b_tail_stats);
        xq_s8_dev = nullptr; xsc_dev = nullptr;
        xq3_s8_dev = nullptr; xsc3_dev = nullptr;
        b_attn_sk_m = nullptr; b_attn_sk_l = nullptr; b_attn_sk_o = nullptr;
        b_tail_stats = nullptr;
        dsp_frnn_slot = nullptr; b_cur = nullptr;
    }

    bool init(InkSyModel& m, int slots, int ctx_len, int batch_cap, bool enable_dspark, std::string& err,
              bool want_fp8_kv = false, const std::string& df2_path = "") {
        release();
        mod = &m;
        const auto& acfg = arc_cfg();
        max_slots = std::max(1, std::min(64, slots));
        max_ctx = std::max(256, ctx_len);
        max_batch = std::max(64, batch_cap);
        use_fp8_kv = want_fp8_kv;
        use_bf16_sc = acfg.fast && acfg.use_bf16_sconv;
        use_dflash2 = false;
        use_dspark = enable_dspark && m.man.c.has_dspark;

        const auto& c = m.man.c;
        kScRingSteps = is_bmg_gpu() ? 16 : 8;
        kv_k.resize(c.n_visits, nullptr); kv_v.resize(c.n_visits, nullptr); visit_kv_stride.resize(c.n_visits);
        visit_fp8.assign(c.n_visits, 0);
        kv_k_fp8.resize(c.n_visits, nullptr); kv_v_fp8.resize(c.n_visits, nullptr);
        kv_k_sc.resize(c.n_visits, nullptr); kv_v_sc.resize(c.n_visits, nullptr);
        quest_max_blks = (max_ctx + 63) / 64;
        kv_q_min.resize(c.n_visits, nullptr); kv_q_max.resize(c.n_visits, nullptr);
        sc_hist_k.resize(c.n_visits, nullptr); sc_hist_v.resize(c.n_visits, nullptr);
        sc_hist_attn.resize(c.n_visits, nullptr); sc_hist_mlp.resize(c.n_visits, nullptr);
        sc_snap_k.resize(c.n_visits, nullptr); sc_snap_v.resize(c.n_visits, nullptr);
        sc_snap_attn.resize(c.n_visits, nullptr); sc_snap_mlp.resize(c.n_visits, nullptr);
        sc_ring_k.resize(c.n_visits, nullptr); sc_ring_v.resize(c.n_visits, nullptr);
        sc_ring_attn.resize(c.n_visits, nullptr); sc_ring_mlp.resize(c.n_visits, nullptr);
        if (use_bf16_sc) {
            sc_hist_k16.resize(c.n_visits, nullptr); sc_hist_v16.resize(c.n_visits, nullptr);
            sc_hist_attn16.resize(c.n_visits, nullptr); sc_hist_mlp16.resize(c.n_visits, nullptr);
            sc_snap_k16.resize(c.n_visits, nullptr); sc_snap_v16.resize(c.n_visits, nullptr);
            sc_snap_attn16.resize(c.n_visits, nullptr); sc_snap_mlp16.resize(c.n_visits, nullptr);
            sc_ring_k16.resize(c.n_visits, nullptr); sc_ring_v16.resize(c.n_visits, nullptr);
            sc_ring_attn16.resize(c.n_visits, nullptr); sc_ring_mlp16.resize(c.n_visits, nullptr);
        }

        size_t kv_tot = 0, sc_tot = 0;
        const size_t sc_kv_one = 3ul * 1024;
        const size_t sc_d_one  = 3ul * c.hidden;
        const size_t sc_slot_visit = (size_t)max_slots * (2 * sc_kv_one + 2 * sc_d_one);
        const size_t sc_ring_visit = (size_t)kScRingSteps * (2 * sc_kv_one + 2 * sc_d_one);
        if (!use_bf16_sc) {
            sc_hist_slab = dalloc<float>((size_t)c.n_visits * sc_slot_visit);
            sc_snap_slab = dalloc<float>((size_t)c.n_visits * sc_slot_visit);
            sc_ring_slab = dalloc<float>((size_t)c.n_visits * sc_ring_visit);
            dzero(sc_hist_slab, (size_t)c.n_visits * sc_slot_visit * sizeof(float));
            sc_tot = (size_t)c.n_visits * sc_slot_visit * sizeof(float);
        } else {
            sc_hist_slab16 = dalloc<uint16_t>((size_t)c.n_visits * sc_slot_visit);
            sc_snap_slab16 = dalloc<uint16_t>((size_t)c.n_visits * sc_slot_visit);
            sc_ring_slab16 = dalloc<uint16_t>((size_t)c.n_visits * sc_ring_visit);
            dzero(sc_hist_slab16, (size_t)c.n_visits * sc_slot_visit * sizeof(uint16_t));
            sc_tot = (size_t)c.n_visits * sc_slot_visit * sizeof(uint16_t);
        }
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.phys_for_visit(v);
            const bool v_fp8 = use_fp8_kv && !c.is_swa[ip];
            visit_fp8[v] = v_fp8 ? 1 : 0;
            const int stride = c.is_swa[ip] ? swa_ring_len(c.swa_win, max_slots) : max_ctx;
            visit_kv_stride[v] = stride;
            const size_t kve = (size_t)max_slots * stride * c.n_kv * c.head_dim;
            if (!v_fp8) {
                kv_k[v] = dalloc<half>(kve); kv_v[v] = dalloc<half>(kve);
                kv_tot += 2 * kve * sizeof(half);
            } else {
                const size_t kvs = (size_t)max_slots * stride * c.n_kv;
                kv_k_fp8[v] = dalloc<uint8_t>(kve); kv_v_fp8[v] = dalloc<uint8_t>(kve);
                kv_k_sc[v]  = dalloc<half>(kvs);    kv_v_sc[v]  = dalloc<half>(kvs);
                kv_tot += 2 * kve + 2 * kvs * sizeof(half);
                if (is_bmg_gpu() && b70_quest_enabled()) {
                    const size_t qbe = (size_t)max_slots * quest_max_blks * c.n_kv * c.head_dim;
                    kv_q_min[v] = dalloc<half>(qbe);
                    kv_q_max[v] = dalloc<half>(qbe);
                    dzero(kv_q_min[v], qbe * sizeof(half));
                    dzero(kv_q_max[v], qbe * sizeof(half));
                    kv_tot += 2 * qbe * sizeof(half);
                }
            }

            const size_t sc_kv = (size_t)max_slots * sc_kv_one;
            const size_t sc_d  = (size_t)max_slots * sc_d_one;
            const size_t r_kv  = (size_t)kScRingSteps * sc_kv_one;
            const size_t r_d   = (size_t)kScRingSteps * sc_d_one;
            if (!use_bf16_sc) {
                float* hb = sc_hist_slab + (size_t)v * sc_slot_visit;
                float* sb = sc_snap_slab + (size_t)v * sc_slot_visit;
                float* rb = sc_ring_slab + (size_t)v * sc_ring_visit;
                sc_hist_k[v] = hb; sc_hist_v[v] = hb + sc_kv; sc_hist_attn[v] = hb + 2 * sc_kv; sc_hist_mlp[v] = hb + 2 * sc_kv + sc_d;
                sc_snap_k[v] = sb; sc_snap_v[v] = sb + sc_kv; sc_snap_attn[v] = sb + 2 * sc_kv; sc_snap_mlp[v] = sb + 2 * sc_kv + sc_d;
                sc_ring_k[v] = rb; sc_ring_v[v] = rb + r_kv;  sc_ring_attn[v] = rb + 2 * r_kv;  sc_ring_mlp[v] = rb + 2 * r_kv + r_d;
            } else {
                uint16_t* hb = sc_hist_slab16 + (size_t)v * sc_slot_visit;
                uint16_t* sb = sc_snap_slab16 + (size_t)v * sc_slot_visit;
                uint16_t* rb = sc_ring_slab16 + (size_t)v * sc_ring_visit;
                sc_hist_k16[v] = hb; sc_hist_v16[v] = hb + sc_kv; sc_hist_attn16[v] = hb + 2 * sc_kv; sc_hist_mlp16[v] = hb + 2 * sc_kv + sc_d;
                sc_snap_k16[v] = sb; sc_snap_v16[v] = sb + sc_kv; sc_snap_attn16[v] = sb + 2 * sc_kv; sc_snap_mlp16[v] = sb + 2 * sc_kv + sc_d;
                sc_ring_k16[v] = rb; sc_ring_v16[v] = rb + r_kv;  sc_ring_attn16[v] = rb + 2 * r_kv;  sc_ring_mlp16[v] = rb + 2 * r_kv + r_d;
            }
        }
        if (is_bmg_gpu() || max_batch > c.swa_win) {   // other cards: only when a prompt step is longer than the window (as before)
            b_k_chunk = dalloc<half>((size_t)max_batch * 1024);
            b_v_chunk = dalloc<half>((size_t)max_batch * 1024);
        }

        const size_t D = (size_t)c.hidden, MB = (size_t)max_batch;
        b_slot_ids = dalloc<int>(MB); b_pos = dalloc<int>(MB); b_tok_ids = dalloc<int>(MB);
        b_is_img = dalloc<uint8_t>(MB); b_img_emb = dalloc<float>(MB * D);
        b_active_slots = dalloc<int>(max_slots); b_slot_tok_off = dalloc<int>(max_slots);
        b_slot_tok_cnt = dalloc<int>(max_slots); b_slot_tok_idx = dalloc<int>(MB);
        b_meta_pack = dalloc<int>(4 * MB + 3 * (size_t)max_slots + 16);

        b_cur = dalloc<float>(MB * D); b_res = dalloc<float>(MB * D);
        b_blocks = dalloc<float>(6 * MB * D); b_prelude = dalloc<float>(MB * D);
        b_bank_blk = dalloc<float>(2 * MB * D); b_bank_out = dalloc<float>(MB * D);
        b_msgs = dalloc<float>(4 * MB * D); b_in3 = dalloc<float>(3 * MB * D);
        b_cat = dalloc<float>(3 * MB * 2 * D); b_ctrl_gate = dalloc<float>(3 * MB * c.gate_rank);   // one region per controller (attn, k, v) of a visit

        b_q = dalloc<float>(MB * 3072); b_k_raw = dalloc<float>(MB * 1024); b_v_raw = dalloc<float>(MB * 1024);
        b_k = dalloc<float>(MB * 1024); b_v = dalloc<float>(MB * 1024); b_r = dalloc<float>(MB * 384);
        b_kd_taps = dalloc<float>(MB * 32); b_vd_taps = dalloc<float>(MB * 32);
        b_sinks = dalloc<float>(MB * 24); b_gate_attn = dalloc<float>(MB * 3072);
        b_attn_out = dalloc<float>(MB * 3072); b_wo_raw = dalloc<float>(MB * D); b_wo = dalloc<float>(MB * D);

        b_mlp_in = dalloc<float>(MB * D); b_r_logits = dalloc<float>(MB * 128);
        b_topk_idx = dalloc<int>(MB * 8); b_topk_w = dalloc<float>(MB * 8);
        b_moe_uexp = dalloc<int>(128); b_moe_uoff = dalloc<int>(128); b_moe_ucnt = dalloc<int>(128);
        b_moe_pairs = dalloc<int>(MB * 8); b_moe_n_uniq = dalloc<int>(1);
        b_moe_h = dalloc<float>(MB * 8 * 1152); b_moe_yp = dalloc<float>(MB * 8 * D);
        b_moe_raw = dalloc<float>(MB * D); b_moe_out = dalloc<float>(MB * D);

        if (m.ep2_active && m.q_peer) {
            auto palloc = [&](auto*& ptr, size_t n) -> bool {
                using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                ptr = sycl::malloc_device<T>(n ? n : 1, *m.q_peer);
                return ptr != nullptr;
            };
            if (!palloc(g1_mlp_in, MB * D) || !palloc(g1_topk_idx, MB * 8) || !palloc(g1_topk_w, MB * 8) ||
                !palloc(g1_moe_uexp, 128) || !palloc(g1_moe_uoff, 128) || !palloc(g1_moe_ucnt, 128) ||
                !palloc(g1_moe_pairs, MB * 8) || !palloc(g1_moe_n_uniq, 1) ||
                !palloc(g1_moe_h, MB * 8 * 1152) || !palloc(g1_moe_yp, MB * 8 * D) || !palloc(g1_moe_raw, MB * D)) {
                err = "ink_sycl: peer GPU1 scratch allocation failed";
                return false;
            }
            g0_ep_y1 = dalloc<float>(MB * D);
            h_ep_x = halloc<float>(MB * D);
            h_ep_idx = halloc<int>(MB * 8);
            h_ep_w = halloc<float>(MB * 8);
            h_ep_y1 = halloc<float>(MB * D);
            m.q_peer->wait();
        }

        b_h_out = dalloc<float>(MB * D); b_h_norm = dalloc<float>(MB * D);
        b_logits = dalloc<float>((size_t)std::min(max_batch, 64) * c.vocab_padded);
        b_argmax = dalloc<int>(MB); b_taps4 = dalloc<float>(4 * MB * D);
        xq_s8_dev = dalloc<int8_t>(MB * 9216); xsc_dev = dalloc<float>(MB);
        if (b70_kernels_enabled()) {   // the B70 kernel set only: other cards keep the int-0225 device footprint (the hybrid expert cache is sized from what is left)
            xq3_s8_dev = dalloc<int8_t>(3ul * MB * D); xsc3_dev = dalloc<float>(3ul * MB);
            b_attn_sk_m = dalloc<float>(16ul * 24 * 64);
            b_attn_sk_l = dalloc<float>(16ul * 24 * 64);
            b_attn_sk_o = dalloc<float>(16ul * 24 * 64 * 128);
        }
        b_tail_stats = dalloc<uint64_t>((size_t)strata::ink::kInkTailVisits * strata::ink::kInkTailStatW);
        dzero(b_tail_stats, (size_t)strata::ink::kInkTailVisits * strata::ink::kInkTailStatW * sizeof(uint64_t));
#if INK_SY_HAS_JOINT_MATRIX
        b_moe_bk = dalloc<InkSyMoeBuckets>(1);
#endif
        b_cand_val = dalloc<float>(64ul * 128);
        b_cand_idx = dalloc<int32_t>(64ul * 128);
        b_cand_fin = dalloc<uint8_t>(64);
        b_top_stg_v = dalloc<float>(64ul * 32 * 16);
        b_top_stg_i = dalloc<int32_t>(64ul * 32 * 16);
        b_top_stg_rem = dalloc<float>(64ul * 32);
        b_top_stg_fin = dalloc<uint8_t>(64ul * 32);
        layer_gu_fmt.assign((size_t)c.n_phys, 0);
        layer_dn_fmt.assign((size_t)c.n_phys, 0);
        layer_gguf_gu_type.assign((size_t)c.n_phys, 0);
        layer_gguf_dn_type.assign((size_t)c.n_phys, 0);
        bool any_gguf_moe = false;
        if ((int)m.h_ed.size() >= c.n_phys * c.n_experts) {
            for (int ip = 0; ip < c.n_phys; ++ip) {
                const uint8_t g0 = m.h_ed[(size_t)ip * c.n_experts].gu_code;
                const uint8_t d0 = m.h_ed[(size_t)ip * c.n_experts].dn_code;
                bool ug = true, ud = true;
                for (int e = 0; e < c.n_experts; ++e) {
                    const auto& ed = m.h_ed[(size_t)ip * c.n_experts + e];
                    if (ed.gu_code == FMT_GGUF_RAW || ed.dn_code == FMT_GGUF_RAW) any_gguf_moe = true;
                    if (ed.gu_code != g0) ug = false;
                    if (ed.dn_code != d0) ud = false;
                }
                if (ug) layer_gu_fmt[ip] = g0;
                if (ud) layer_dn_fmt[ip] = d0;
                if (ug && g0 == FMT_GGUF_RAW && (int)m.expert_gguf_gu_type.size() >= (ip + 1) * c.n_experts) {
                    const uint32_t gt0 = m.expert_gguf_gu_type[(size_t)ip * c.n_experts];
                    bool ugt = (gt0 != 0);
                    for (int e = 1; e < c.n_experts && ugt; ++e) {
                        if (m.expert_gguf_gu_type[(size_t)ip * c.n_experts + e] != gt0) ugt = false;
                    }
                    if (ugt) layer_gguf_gu_type[ip] = gt0;
                }
                if (ud && d0 == FMT_GGUF_RAW && (int)m.expert_gguf_dn_type.size() >= (ip + 1) * c.n_experts) {
                    const uint32_t dt0 = m.expert_gguf_dn_type[(size_t)ip * c.n_experts];
                    bool udt = (dt0 != 0);
                    for (int e = 1; e < c.n_experts && udt; ++e) {
                        if (m.expert_gguf_dn_type[(size_t)ip * c.n_experts + e] != dt0) udt = false;
                    }
                    if (udt) layer_gguf_dn_type[ip] = dt0;
                }
            }
        }
        if (any_gguf_moe) {
            b_gguf_xq = dalloc<InkSyQ8_1_G32>(16ul * 72);
            b_gguf_hq = dalloc<InkSyQ8_1_G32>(16ul * 8 * 36);
        }
        h_meta_stage = halloc<int>(4 * MB + 3 * (size_t)max_slots + 16);
        h_argmax_stage = halloc<int>(MB);
        h_cand_val = halloc<float>(64ul * 128);
        h_cand_idx = halloc<int32_t>(64ul * 128);
        h_cand_fin = halloc<uint8_t>(64);
        dzero(b_is_img, MB);
        b_is_img_dirty = false;

        if (!df2_path.empty()) {
            const int df2_cap_m = (m.n_host_experts == 0 && (acfg.active || is_bmg_gpu())) ? 16 : (acfg.active ? acfg.dflash2_max_m : 8);
            const size_t df2_before = dev_bytes_allocated();
            const bool df2_ok = df2.load(df2_path, max_slots, df2_cap_m, err);
            if (df2_ok) {
                df2.build_unembed_screen(m.man.get("model.llm.unembed.weight"), c.vocab_unpadded);
                fprintf(stderr, "[ink_sycl] DFlash 2 loaded: %.0f MiB on the device (the memory plan counted %.0f MiB)\n",
                        (double)(dev_bytes_allocated() - df2_before) / 1048576.0, (double)ink_sy_df2_bytes(max_slots) / 1048576.0);
            }
            if (!df2_ok) {
                fprintf(stderr, "[ink_sycl] DFlash 2 disabled (%s)\n", err.c_str());
                err.clear();
            } else {
                use_dflash2 = true;
                use_dspark = false;  // DFlash 2 replaces retired DSpark
            }
        }

        if (use_fp8_kv && is_bmg_gpu() && b70_quest_enabled()) {
            const size_t max_qb = (size_t)((max_batch + 39) / 40);
            b_quest_sel_blks = dalloc<int32_t>(std::max<size_t>(1, max_qb) * c.n_kv * 1024);
            b_quest_sel_cnt  = dalloc<int32_t>(std::max<size_t>(1, max_qb) * c.n_kv);
        }

        if (use_dflash2 && max_slots == 1 && !use_bf16_sc && b70_kernels_enabled()) {
            const size_t tkv_e = (size_t)c.n_visits * 16 * 1024;
            tree_kv_k_slab = dalloc<half>(tkv_e);
            tree_kv_v_slab = dalloc<half>(tkv_e);
            if (use_fp8_kv) {
                tree_kv_k_fp8_slab = dalloc<uint8_t>(tkv_e);
                tree_kv_v_fp8_slab = dalloc<uint8_t>(tkv_e);
                tree_kv_k_sc_slab  = dalloc<half>((size_t)c.n_visits * 16 * c.n_kv);
                tree_kv_v_sc_slab  = dalloc<half>((size_t)c.n_visits * 16 * c.n_kv);
            }
            std::vector<InkSyTreeVisitDesc> hv((size_t)c.n_visits);
            for (int v = 0; v < c.n_visits; ++v) {
                const int ip = c.phys_for_visit(v);
                hv[v].kv_k      = kv_k[v];
                hv[v].kv_v      = kv_v[v];
                hv[v].kv_k_fp8  = kv_k_fp8[v];
                hv[v].kv_v_fp8  = kv_v_fp8[v];
                hv[v].kv_k_sc   = kv_k_sc[v];
                hv[v].kv_v_sc   = kv_v_sc[v];
                hv[v].q_min     = kv_q_min[v];
                hv[v].q_max     = kv_q_max[v];
                hv[v].kv_stride = visit_kv_stride[v];
                hv[v].is_swa    = c.is_swa[ip] ? 1 : 0;
                hv[v].use_fp8   = visit_fp8[v];
                hv[v].max_blks  = quest_max_blks;
            }
            d_tree_vdesc = dalloc<InkSyTreeVisitDesc>((size_t)c.n_visits);
            h2d_sync(d_tree_vdesc, hv.data(), (size_t)c.n_visits * sizeof(InkSyTreeVisitDesc));
            b_tree_meta       = dalloc<InkSyTreeMeta>(1);
            h_tree_meta_stage = halloc<InkSyTreeMeta>(1);
            b_win_path        = dalloc<InkSyWinPath>(1);
            h_win_path_stage  = halloc<InkSyWinPath>(1);
            b_tree_taps4      = dalloc<float>(4ul * 16 * D);
            b_win_slots       = dalloc<int>(16);
            b_win_pos         = dalloc<int>(16);
            h_win_sp_stage    = halloc<int>(32);
        }

        if (use_dspark) {
            const size_t dkv = (size_t)max_slots * max_ctx * 1024;
            for (int l = 0; l < 3; ++l) { dsp_ctx_k[l] = dalloc<half>(dkv); dsp_ctx_v[l] = dalloc<half>(dkv); }
            dsp_frnn_slot = dalloc<float>((size_t)max_slots * D);
            dsp_frnn_tmp = dalloc<float>(MB * D);
            bd_cur = dalloc<float>(8 * D); bd_res = dalloc<float>(8 * D); bd_h = dalloc<float>(8 * D);
            bd_q = dalloc<float>(8 * 3072); bd_k = dalloc<float>(8 * 1024); bd_v = dalloc<float>(8 * 1024);
            bd_ao = dalloc<float>(8 * 3072); bd_proj = dalloc<float>(8 * D);
            bd_mg = dalloc<float>(8 * 9216); bd_mu = dalloc<float>(8 * 9216); bd_mh = dalloc<float>(8 * 9216);
            bd_logits = dalloc<float>(c.vocab_padded);
            bd_state = dalloc<float>(256); bd_joint = dalloc<float>(5120); bd_rproj = dalloc<float>(768);
            bd_latent = dalloc<float>(256); bd_corr = dalloc<float>(D); bd_comb = dalloc<float>(D);
            bd_part_v = dalloc<float>(256); bd_part_i = dalloc<int>(256); bd_tok_chain = dalloc<int>(8);
        }

        // Pre-upload static IQ grid LUT before any SYCL command-graph recording starts so first-use
        // inside graph capture (S_K / GGUF_RAW + DFlash 2) never triggers Q().memcpy().wait()!
        (void)iq_grid_table_dev();
        wait();
        hybrid.init(m);
        fprintf(stderr, "[ink_sycl] runner ready: arch=%s b70_k=%d d2d_kern=%d meta_kern=1 slots=%d ctx=%d batch=%d dflash2=%d dspark=%d kv=%s sc=%s hybrid=%d | KV=%.1f MiB SC=%.1f MiB DevAlloc=%.2f GiB\n",
                is_bmg_gpu() ? "Battlemage/Xe2" : "Alchemist/Xe",
                (int)b70_kernels_enabled(), (int)d2d_kernel_mode(),
                max_slots, max_ctx, max_batch, (int)use_dflash2, (int)use_dspark,
                use_fp8_kv ? "hybrid-fp8" : "fp16", use_bf16_sc ? "bf16" : "f32", (int)hybrid.active,
                kv_tot / (1024.0 * 1024.0), sc_tot / (1024.0 * 1024.0),
                dev_bytes_allocated() / (1024.0 * 1024.0 * 1024.0));
        (void)err;
        return true;
    }

    void reset_slot(int s) {
        if (s < 0 || s >= max_slots || !mod) return;
        if (use_dflash2) df2.reset_slot(s);
        const int nv = mod->man.c.n_visits;
        const size_t sc_slot_visit = (size_t)max_slots * (2 * 3ul * 1024 + 2 * 3ul * INK_D);
        if (!use_bf16_sc) {
            if (!sc_hist_slab || (max_slots > 1 && sc_hist_k.size() < (size_t)nv)) return;
            if (max_slots == 1) {
                dzero(sc_hist_slab, (size_t)nv * sc_slot_visit * sizeof(float));
            } else {
                const size_t sc_kv = 3ul * 1024 * 4, sc_d = 3ul * INK_D * 4;
                for (int v = 0; v < nv; ++v) {
                    dzero(sc_hist_k[v] + (size_t)s * 3 * 1024, sc_kv);
                    dzero(sc_hist_v[v] + (size_t)s * 3 * 1024, sc_kv);
                    dzero(sc_hist_attn[v] + (size_t)s * 3 * INK_D, sc_d);
                    dzero(sc_hist_mlp[v] + (size_t)s * 3 * INK_D, sc_d);
                }
            }
        } else {
            if (!sc_hist_slab16 || (max_slots > 1 && sc_hist_k16.size() < (size_t)nv)) return;
            if (max_slots == 1) {
                dzero(sc_hist_slab16, (size_t)nv * sc_slot_visit * sizeof(uint16_t));
            } else {
                const size_t sc_kv = 3ul * 1024 * 2, sc_d = 3ul * INK_D * 2;
                for (int v = 0; v < nv; ++v) {
                    dzero(sc_hist_k16[v] + (size_t)s * 3 * 1024, sc_kv);
                    dzero(sc_hist_v16[v] + (size_t)s * 3 * 1024, sc_kv);
                    dzero(sc_hist_attn16[v] + (size_t)s * 3 * INK_D, sc_d);
                    dzero(sc_hist_mlp16[v] + (size_t)s * 3 * INK_D, sc_d);
                }
            }
        }
        wait();
    }

    void snapshot_slot(int s) {
        if (s < 0 || s >= max_slots || !mod) return;
        const int nv = mod->man.c.n_visits;
        if (!use_bf16_sc) {
            if (!sc_hist_slab || !sc_snap_slab) return;
            k_b70_sc_copy_all_visits_sg16<float>(sc_snap_slab, sc_hist_slab, nv, max_slots, s, 1, 0, 0, kScRingSteps);
        } else {
            if (!sc_hist_slab16 || !sc_snap_slab16) return;
            k_b70_sc_copy_all_visits_sg16<uint16_t>(sc_snap_slab16, sc_hist_slab16, nv, max_slots, s, 1, 0, 0, kScRingSteps);
        }
    }

    void rollback_slot(int s, int keep_len) {
        if (s < 0 || s >= max_slots || !mod) return;
        if (use_dflash2) df2.rollback_slot(s, keep_len);
        const bool hit_ring = (s == last_ver_slot && keep_len > last_ver_pos0 && keep_len <= last_ver_pos0 + last_ver_m);
        const int step_idx = hit_ring ? (keep_len - last_ver_pos0 - 1) : 0;
        const int nv = mod->man.c.n_visits;
        if (!use_bf16_sc) {
            if (!sc_hist_slab) return;
            k_b70_sc_copy_all_visits_sg16<float>(sc_hist_slab, hit_ring ? sc_ring_slab : sc_snap_slab,
                                                 nv, max_slots, s, 1, hit_ring ? 1 : 0, step_idx, kScRingSteps);
        } else {
            if (!sc_hist_slab16) return;
            k_b70_sc_copy_all_visits_sg16<uint16_t>(sc_hist_slab16, hit_ring ? sc_ring_slab16 : sc_snap_slab16,
                                                    nv, max_slots, s, 1, hit_ring ? 1 : 0, step_idx, kScRingSteps);
        }
        if (hit_ring && use_dspark) {
            d2d(dsp_frnn_slot + (size_t)s * INK_D, dsp_frnn_tmp + (size_t)step_idx * INK_D, (size_t)INK_D * 4);
        }
    }

    void dispatch_linear(const InkTensorInfo& ti, const float* X, float* Y, int M, int N_override = -1) {
        const int N = (N_override > 0) ? N_override : (int)ti.rows();
        const int K = (int)ti.cols();
        const auto& acfg = arc_cfg();
        switch (ti.fmt) {
            case FMT_BF16:
#if INK_SY_HAS_JOINT_MATRIX
                if (acfg.fast && acfg.use_joint_matrix_xmx && M > 16) {
                    k_jm_gemm_bf16_sg16(Q(), reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
                    break;
                }
                if (!acfg.fast && is_bmg_gpu() && M >= 64 && (K & 31) == 0 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX")) {
                    static const bool bf16_1term_x = env_truthy_arc("STRATA_INK_BF16_1TERM_X");
#if INK_SY_HAS_ONEAPI_BF16
                    if (bf16_1term_x) k_jm_gemm_bf16_native_bm128_sg16<false>(Q(), reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
                    else k_jm_gemm_bf16_native_bm128_sg16<true>(Q(), reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
#else
                    k_jm_gemm_bf16_bm128_sg16<true>(Q(), reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
#endif
                    break;
                }
#endif
                if (ink_xmx_linear_bf16(reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M)) break;
                if (M > 16) k_gemm_bf16_sg16(reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
                else if (b70_kernels_enabled()) k_b70_linear_bf16_sg16(reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
                else k_linear_bf16_sg16(reinterpret_cast<const uint16_t*>(ti.dev_ptr), N, K, X, Y, M);
                break;
            case FMT_Q8ROW:
#if INK_SY_HAS_JOINT_MATRIX
                if (acfg.fast && acfg.use_joint_matrix_xmx && M > 16 && (K & 31) == 0) {
                    k_quantize_x_q8_sg16(X, M, K, xq_s8_dev, xsc_dev);
                    k_jm_gemm_q8row_s8_sg16(Q(), ti.dev_ptr, N, K, (int)ti.rows(), xq_s8_dev, xsc_dev, Y, M);
                    break;
                }
#endif
                if (ink_xmx_linear_q8row(ti.dev_ptr, N, K, X, Y, M, (int)ti.rows())) break;
                if (M > 16) {
                    k_gemm_q8row_sg16(ti.dev_ptr, N, K, X, Y, M, (int)ti.rows());
                } else {
                    k_quantize_x_q8_sg16(X, M, K, xq_s8_dev, xsc_dev);
                    if (b70_kernels_enabled() && M <= 16 && (K & 15) == 0) {
                        const int n_sc = (int)ti.rows();
                        k_b70_q8row_m8_xmx_sg16(
                            reinterpret_cast<const float*>(ti.dev_ptr),
                            reinterpret_cast<const int8_t*>(ti.dev_ptr + (size_t)n_sc * 4),
                            N, K, xq_s8_dev, xsc_dev, Y, N, nullptr, 0, nullptr, M, false);
                    } else if (acfg.active && acfg.use_vec_lsc_decode && (K & 15) == 0 && (((int)ti.rows()) & 3) == 0) {
                        k_linear_q8row_vec_dp4a_sg16(ti.dev_ptr, N, K, xq_s8_dev, xsc_dev, Y, M, (int)ti.rows());
                    } else {
                        k_linear_q8row_dp4a_sg16(ti.dev_ptr, N, K, xq_s8_dev, xsc_dev, Y, M, (int)ti.rows());
                    }
                }
                break;
            case FMT_MX8:
#if INK_SY_HAS_JOINT_MATRIX
                if (acfg.fast && acfg.use_joint_matrix_xmx && M > 16) {
                    k_jm_gemm_mx8_sg16(Q(), ti.dev_ptr, N, K, (int)ti.rows(), X, Y, M);
                    break;
                }
#endif
                if (b70_kernels_enabled() && M <= 16) {
                    k_b70_linear_mx8_sg16(ti.dev_ptr, N, K, X, Y, M, (int)ti.rows());
                } else {
                    k_linear_mx8_sg16(ti.dev_ptr, N, K, X, Y, M, (int)ti.rows());
                }
                break;
            case FMT_F32:
#if INK_SY_HAS_JOINT_MATRIX
                if (is_bmg_gpu() && M >= 64 && N >= 24 && (K & 31) == 0 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX")) {
                    if (acfg.fast) k_jm_gemm_f32_bm64_sg16<false>(Q(), reinterpret_cast<const float*>(ti.dev_ptr), N, K, X, Y, M);
                    else k_jm_gemm_f32_bm64_sg16<true>(Q(), reinterpret_cast<const float*>(ti.dev_ptr), N, K, X, Y, M);
                    break;
                }
#endif
                if (b70_kernels_enabled() && N <= 1024) {
                    k_b70_linear_f32_hiocc_sg16(reinterpret_cast<const float*>(ti.dev_ptr), N, K, X, Y, M);
                } else {
                    k_linear_f32_sg16(reinterpret_cast<const float*>(ti.dev_ptr), N, K, X, Y, M);
                }
                break;
            case FMT_S2: if (!ink_xmx_linear_sk<FMT_S2>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S2>(ti.dev_ptr, N, K, X, Y, M); break;
            case FMT_S3: if (!ink_xmx_linear_sk<FMT_S3>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S3>(ti.dev_ptr, N, K, X, Y, M); break;
            case FMT_S4: if (!ink_xmx_linear_sk<FMT_S4>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S4>(ti.dev_ptr, N, K, X, Y, M); break;
            case FMT_S5: if (!ink_xmx_linear_sk<FMT_S5>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S5>(ti.dev_ptr, N, K, X, Y, M); break;
            case FMT_S6: if (!ink_xmx_linear_sk<FMT_S6>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S6>(ti.dev_ptr, N, K, X, Y, M); break;
            case FMT_S8: if (!ink_xmx_linear_sk<FMT_S8>(ti.dev_ptr, N, K, X, Y, M)) k_linear_sk_sg16<FMT_S8>(ti.dev_ptr, N, K, X, Y, M); break;
            default:
                fprintf(stderr, "[ink_sycl] unsupported linear fmt %d for %s\n", ti.fmt, ti.name.c_str());
                std::exit(2);
        }
    }

    const float* tf32(const std::string& n) const { return reinterpret_cast<const float*>(mod->man.get(n).dev_ptr); }
    const float* df32(const std::string& n) const { return reinterpret_cast<const float*>(mod->man.get_d(n).dev_ptr); }

    static int sy_graph_env_mode() {
        static const int v = [] {
            const char* e = std::getenv("INK_SY_GRAPH");
            if (!e || !e[0]) return -1;
            return (e[0] == '0') ? 0 : 1;
        }();
        return v;
    }

    static bool sy_graph_enabled() {
        return sy_graph_env_mode() == 1;
    }

    // Records enqueue() into a command graph (once per key) and submits it. False when the graph extension or the backend
    // refuses: the caller then enqueues the step the normal way and graphs stay off for the run.
    template <class F>
    bool run_graph(uint64_t key, F&& enqueue, bool record_only = false) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        namespace sx = sycl::ext::oneapi::experimental;
        try {
            auto it = graphs.find(key);
            if (it == graphs.end()) {
                // Record DFlash 2 / Speculative Tree / PLD verify graphs (M=4, M=8, M=12, M=16) + plain M=1!
                const int gm = (int)((key >> 8) & 0xFF);
                const size_t max_g = 12;
                if (graphs.size() >= max_g || (gm != 1 && gm != 4 && gm != 8 && gm != 12 && gm != 16)) {
                    return false;
                }
                if (!record_only) {
                    if (gm == 1 && ++gm1_seen < 2) {
                        return false;  // avoid a 600ms one-time graph compile on the single final token when rem == 1!
                    }
                    if (gm == 12 && ++gm12_seen < 2) {
                        return false;  // compile M=12 tree only on sustained 2nd+ hit!
                    }
                    if (gm == 16 && ++gm16_seen < 2) {
                        return false;  // avoid a 700ms one-time graph compile on single-shot M=16; record on 2nd+ sustained hit!
                    }
                }
                wait();
                sx::command_graph<sx::graph_state::modifiable> g(Q().get_context(), Q().get_device());
                g.begin_recording(Q());
                try { enqueue(); } catch (...) { try { g.end_recording(Q()); } catch (...) {} throw; }
                g.end_recording(Q());
                it = graphs.emplace(key, g.finalize()).first;
                fprintf(stderr, "[ink_sycl] SYCL graph recorded (key %llu)\n", (unsigned long long)key);
            }
            if (record_only) return true;
            Q().ext_oneapi_graph(it->second);
            return true;
        } catch (const std::exception& e) {
            graph_failed = true;
            fprintf(stderr, "[ink_sycl] SYCL graph off: %s\n", e.what());
            try { wait(); } catch (...) {}
            return false;
        }
#else
        (void)key; (void)enqueue; (void)record_only;
        graph_failed = true;
        return false;
#endif
    }

    bool forward_batch(const int* tok_ids, const int* slot_ids, const int* positions, int M,
                       const uint8_t* is_img_host, const float* img_emb_host,
                       int logits_mode,  // 0=none, 1=last token only, 2=all M tokens (or want_idx_host[0..n_want-1])
                       float* out_logits_host, int* out_argmax_host,
                       bool record_dspark_ctx,
                       const int* want_idx_host = nullptr, int n_want = 0,
                       float* out_cand_val = nullptr, int32_t* out_cand_idx = nullptr, uint8_t* out_cand_fin = nullptr,
                       float* out_taps4_host = nullptr,
                       const InkSyTreeMeta* h_tree_meta = nullptr,
                       bool record_only = false) {
        if (M <= 0 || M > max_batch) return false;
        const auto& acfg = arc_cfg();
        if (!record_only) {
            hybrid.decay_step();
            sy_prof_begin(M);
        }
        const auto& man = mod->man;
        const auto& c = man.c;
        const int D = c.hidden;
        const int block_stride = max_batch * D;
        const int M_stride = M * D;

        // Upload metadata & build per-slot token index lists via pinned USM staging (zero host wait()s!)
        const size_t MB = (size_t)max_batch;
        int* st_tok = h_meta_stage;
        int* st_slt = st_tok + MB;
        int* st_pos = st_slt + MB;
        int* st_idx = st_pos + MB;
        int* st_as  = st_idx + MB;
        int* st_off = st_as + max_slots;
        int* st_cnt = st_off + max_slots;

        if (!record_only) {
            std::memcpy(st_tok, tok_ids, (size_t)M * sizeof(int));
            std::memcpy(st_slt, slot_ids, (size_t)M * sizeof(int));
            std::memcpy(st_pos, positions, (size_t)M * sizeof(int));
        }

        bool single_slot_fast = true;
        for (int m = 1; m < M; ++m) {
            if (slot_ids[m] != slot_ids[0]) { single_slot_fast = false; break; }
        }
        int n_active_slots = 1;
        if (single_slot_fast) {
            if (!record_only) {
                st_as[0] = slot_ids[0];
                st_off[0] = 0;
                st_cnt[0] = M;
                for (int m = 0; m < M; ++m) st_idx[m] = m;
            }
        } else {
            std::unordered_map<int, std::vector<int>> by_slot;
            for (int m = 0; m < M; ++m) by_slot[slot_ids[m]].push_back(m);
            int cur_t = 0, si = 0;
            for (const auto& kv : by_slot) {
                if (!record_only) {
                    st_as[si] = kv.first;
                    st_off[si] = cur_t;
                    st_cnt[si] = (int)kv.second.size();
                    for (int m : kv.second) st_idx[cur_t++] = m;
                }
                ++si;
            }
            n_active_slots = si;
        }
        const bool b70_k = b70_kernels_enabled();
        const bool tree_mode = (h_tree_meta != nullptr && b70_k && !use_bf16_sc &&
                                n_active_slots == 1 && M >= 2 && M <= 16 && tree_kv_k_slab != nullptr);
        const int save_ring = (!tree_mode && n_active_slots == 1 && M > 1 && M <= kScRingSteps) ? 1 : 0;
        if (!record_only) {
            if (save_ring) {
                last_ver_slot = slot_ids[0];
                last_ver_pos0 = positions[0];
                last_ver_m = M;
            } else if (tree_mode) {
                last_ver_slot = -1;
            }
        }
        // Check if this batch is a single-slot contiguous sequence (enables intra-batch SWA-1024 ring safety for M >= 2!)
        bool single_contig = (!tree_mode && n_active_slots == 1 && M >= 2 && b_k_chunk != nullptr);
        if (single_contig) {
            for (int m = 1; m < M; ++m) {
                if (positions[m] != positions[0] + m) { single_contig = false; break; }
            }
        }
        const int swa_ring_stride = swa_ring_len(c.swa_win, max_slots);
        const int swa_safe_cap = std::max(16, swa_ring_stride - c.swa_win);
        const int swa_chunk_pos0 = (single_contig && M > swa_safe_cap) ? positions[0] : -1;

        if (!record_only) {
            // Eliminate BCS copy-engine stalls during decode (#12567):
            // - M == 1: pass (tok, slot, pos) by value into a 1-WG SG16 kernel (0 BCS H2D calls per decode token!)
            // - 2 <= M <= 64: coalesce all 7 arrays into 1 H2D + 1 tiny scatter kernel (7 BCS calls -> 1!)
            if (M == 1 && n_active_slots == 1) {
                const int t0 = st_tok[0], s0 = st_slt[0], p0 = st_pos[0];
                int* dt = b_tok_ids; int* ds = b_slot_ids; int* dp = b_pos;
                int* da = b_active_slots; int* doff = b_slot_tok_off; int* dcnt = b_slot_tok_cnt; int* didx = b_slot_tok_idx;
                Q().parallel_for(NR(1, 16), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                    if (it.get_local_id(0) == 0) {
                        dt[0] = t0; ds[0] = s0; dp[0] = p0;
                        da[0] = s0; doff[0] = 0; dcnt[0] = 1; didx[0] = 0;
                    }
                });
            } else if (M <= 64 && b_meta_pack != nullptr) {
                const int nas = n_active_slots;
                const int tot = 4 * M + 3 * nas;
                // Pack contiguously into scratch tail of h_meta_stage? st_* already live inside h_meta_stage,
                // so assemble into a tiny stack buffer (<= 64*4 + 64*3 = 448 ints = 1.75 KiB) for 1 single H2D!
                int pack[4 * 64 + 3 * 64];
                std::memcpy(pack,                   st_tok, (size_t)M * 4);
                std::memcpy(pack + M,               st_slt, (size_t)M * 4);
                std::memcpy(pack + 2 * M,           st_pos, (size_t)M * 4);
                std::memcpy(pack + 3 * M,           st_idx, (size_t)M * 4);
                std::memcpy(pack + 4 * M,           st_as,  (size_t)nas * 4);
                std::memcpy(pack + 4 * M + nas,     st_off, (size_t)nas * 4);
                std::memcpy(pack + 4 * M + 2 * nas, st_cnt, (size_t)nas * 4);
                h2d(b_meta_pack, pack, (size_t)tot * 4);
                const int* src = b_meta_pack;
                int* dt = b_tok_ids; int* ds = b_slot_ids; int* dp = b_pos; int* didx = b_slot_tok_idx;
                int* da = b_active_slots; int* doff = b_slot_tok_off; int* dcnt = b_slot_tok_cnt;
                Q().parallel_for(NR((size_t)((tot + 63) / 64), 64), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                    const int i = (int)it.get_global_id(0);
                    if (i < M) {
                        dt[i]   = src[i];
                        ds[i]   = src[M + i];
                        dp[i]   = src[2 * M + i];
                        didx[i] = src[3 * M + i];
                    }
                    if (i < nas) {
                        da[i]   = src[4 * M + i];
                        doff[i] = src[4 * M + nas + i];
                        dcnt[i] = src[4 * M + 2 * nas + i];
                    }
                });
            } else {
                h2d(b_tok_ids, st_tok, (size_t)M * 4);
                h2d(b_slot_ids, st_slt, (size_t)M * 4);
                h2d(b_pos, st_pos, (size_t)M * 4);
                h2d(b_active_slots, st_as, (size_t)n_active_slots * 4);
                h2d(b_slot_tok_off, st_off, (size_t)n_active_slots * 4);
                h2d(b_slot_tok_cnt, st_cnt, (size_t)n_active_slots * 4);
                h2d(b_slot_tok_idx, st_idx, (size_t)M * 4);
            }
            if (tree_mode) {
                *h_tree_meta_stage = *h_tree_meta;
                h2d(b_tree_meta, h_tree_meta_stage, sizeof(InkSyTreeMeta));
            }
            if (is_img_host && img_emb_host) {
                h2d(b_is_img, is_img_host, (size_t)M);
                h2d(b_img_emb, img_emb_host, (size_t)M * D * 4);
                b_is_img_dirty = true;
            } else if (b_is_img_dirty) {
                dzero(b_is_img, (size_t)max_batch);
                b_is_img_dirty = false;
            }
        }

        const bool dbg = (std::getenv("INK_SY_DEBUG") && std::getenv("INK_SY_DEBUG")[0] == '1' && M == 1);
        const bool bmg_def = is_bmg_gpu();
        const int g_env = sy_graph_env_mode();
        const bool want_graph = (g_env == 1) || (g_env < 0 && ((acfg.active && acfg.use_graph) || bmg_def));
        const bool graph_m_ok = (M == 1) || (n_active_slots == 1 && M >= 2 && M <= 16 && ((acfg.active && acfg.use_graph) || bmg_def));
        const bool cand_last_only = (out_cand_val != nullptr && logits_mode == 2 && n_want == 1 && want_idx_host && want_idx_host[0] == M - 1);
        const bool cand_all_small = (out_cand_val != nullptr && logits_mode == 2 && !(want_idx_host && n_want > 0) && M <= 16);
        const bool argmax_all_small = (!out_cand_val && !out_logits_host && out_argmax_host != nullptr && logits_mode == 2 && !(want_idx_host && n_want > 0) && M <= 16);
        const bool graph_logits_ok = (logits_mode <= 1 && !out_cand_val) || cand_last_only || cand_all_small || argmax_all_small;
        const bool graph_ok = want_graph && !graph_failed && graph_m_ok && !dbg && !sy_prof().on && !sy_kprof().on && !hybrid.active &&
                              !(mod->ep2_active && mod->q_peer) && graph_logits_ok && !out_taps4_host &&
                              !(is_img_host && img_emb_host);
        const bool skip_df2_ing = !record_only && record_dspark_ctx && use_dflash2 && !out_taps4_host && !tree_mode &&
                                  df2.can_skip_prefill_ingest(slot_ids, positions, M);
        const bool need_df2_ing = !tree_mode && record_dspark_ctx && use_dflash2 && !skip_df2_ing;
        const bool save_tree_taps = tree_mode && record_dspark_ctx && use_dflash2;
        int max_pos_batch = positions[0];
        for (int m = 1; m < M; ++m) if (positions[m] > max_pos_batch) max_pos_batch = positions[m];
        const bool use_splitk_dec = b70_k && M <= 16 && single_slot_fast &&
                                    (acfg.fast || use_fp8_kv || max_pos_batch >= b70_splitk_min_pos());
        const bool can_flash_prefill = b70_k && M > 16 && single_slot_fast &&
                                       (acfg.fast || use_fp8_kv || positions[M - 1] >= b70_flash_prefill_min_pos());
        const bool use_quest_dec = use_splitk_dec && M >= 2 && use_fp8_kv && acfg.fast && b70_quest_enabled() &&
                                   b_quest_sel_blks != nullptr && max_pos_batch >= b70_quest_decode_blks() * 64;
        const auto& tcfg = strata::ink::ink_tail_cfg();
        const uint64_t graph_key = (uint64_t)(((record_dspark_ctx && use_dspark) || need_df2_ing) ? 1 : 0) |
                                   ((uint64_t)logits_mode << 1) |
                                   ((uint64_t)(out_argmax_host ? 1 : 0) << 3) |
                                   ((uint64_t)(out_logits_host ? 1 : 0) << 4) |
                                   ((uint64_t)(cand_last_only ? 1 : 0) << 5) |
                                   ((uint64_t)(cand_all_small ? 1 : 0) << 6) |
                                   ((uint64_t)(argmax_all_small ? 1 : 0) << 7) |
                                   ((uint64_t)(M & 0xFF) << 8) |
                                   ((uint64_t)((record_dspark_ctx && use_dspark) ? (slot_ids[0] + 1) : 0) << 16) |
                                   ((uint64_t)(use_splitk_dec ? 1 : 0) << 24) |
                                   ((uint64_t)(tcfg.on ? 1 : 0) << 25) |
                                   ((uint64_t)(tcfg.stats ? 1 : 0) << 26) |
                                   ((uint64_t)(single_contig && M <= 16 ? 1 : 0) << 27) |
                                   ((uint64_t)(tree_mode ? 1 : 0) << 28) |
                                   ((uint64_t)(use_quest_dec ? 1 : 0) << 29);
        auto enqueue_all = [&](bool capturing) {
        // 1. Embedding + embed_norm (bypassed for image tokens)
        k_embed_sg16(man.get("model.llm.embed.weight"), tf32("model.llm.embed_norm.weight"),
                     b_tok_ids, b_is_img, b_img_emb, b_cur, M, c.vocab_padded);

        auto dbg_buf = [&](const char* tag, const float* p, int n) {
            if (!dbg) return;
            std::vector<float> h(n);
            d2h(h.data(), p, (size_t)n * 4);
            wait();
            int nans = 0, infs = 0; float mn = 1e30f, mx = -1e30f; double ss = 0;
            for (float v : h) {
                if (std::isnan(v)) nans++;
                else if (!std::isfinite(v)) infs++;
                else { mn = std::min(mn, v); mx = std::max(mx, v); ss += (double)v * v; }
            }
            fprintf(stderr, "  [DBG %s] n=%d nan=%d inf=%d min=%.4g max=%.4g l2=%.4g\n", tag, n, nans, infs, mn, mx, std::sqrt(ss));
        };
        dbg_buf("embed", b_cur, M * D);

        int n_blocks = 0;
        int prelude_n_blocks = 0;

        auto run_visit = [&](int ip, int visit, int visit_pass, bool has_msgs, int bank_n = 0) {
            if ((record_dspark_ctx && use_dspark) || need_df2_ing || save_tree_taps || out_taps4_host != nullptr) {
                const int taps3[3] = { (use_dflash2 || out_taps4_host != nullptr) ? 5 : c.dspark_taps[0],
                                       (use_dflash2 || out_taps4_host != nullptr) ? 23 : c.dspark_taps[1],
                                       (use_dflash2 || out_taps4_host != nullptr) ? 41 : c.dspark_taps[2] };
                for (int ti = 0; ti < 3; ++ti) {
                    if (visit == taps3[ti]) {
                        d2d(b_taps4 + (size_t)ti * M_stride, b_cur, (size_t)M_stride * 4);
                    }
                }
            }

            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = (c.is_swa[ip] != 0);

            if (ip == 0) d2d(b_res, b_cur, (size_t)M_stride * 4);   // for ip > 0 the mix kernel below writes the copy
            sy_prof_fmark(FX_RES);

            // Attention-Residual mix + Cross-pass loop controllers + input RMSNorm
            if (b70_k && !has_msgs && ip > 0) {
                if (is_swa) {
                    k_b70_attn_res_mix_rms_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.attn_queries." + std::to_string(ip - 1)),
                                                tf32(p + ".attn_norm.weight"), b_in3, n_blocks, block_stride, M, b_res);
                } else {
                    k_b70_attn_res_mix_rms_n_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.attn_queries." + std::to_string(ip - 1)),
                                                  tf32(p + ".q_input_norm.weight"),
                                                  tf32(p + ".k_input_norm.weight"),
                                                  tf32(p + ".v_input_norm.weight"),
                                                  b_in3, n_blocks, block_stride, M, 3, b_res);
                }
                sy_prof_fmark(FX_ARM);
            } else {
                if (ip > 0) {
                    const int nq = is_swa ? 1 : 3;
                    if (b70_k && has_msgs) {
                        k_b70_msgs4_and_attn_mix_sg16(
                            b_bank_blk, b_bank_out, mod->msg_queries_dev + (size_t)(ip - c.core_start) * 4 * D, b_msgs, bank_n,
                            b_blocks, b_cur, tf32("model.llm.attn_res.attn_queries." + std::to_string(ip - 1)), b_in3, n_blocks,
                            block_stride, M, nq, is_swa ? 1 : 0, b_res);
                    } else if (b70_k) {
                        k_b70_attn_res_mix_fast_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.attn_queries." + std::to_string(ip - 1)),
                                                     b_in3, n_blocks, block_stride, M, nq, b_res);
                        if (is_swa && has_msgs) {
                            d2d(b_in3 + M_stride, b_in3, (size_t)M_stride * 4);
                            d2d(b_in3 + 2 * M_stride, b_in3, (size_t)M_stride * 4);
                        }
                    } else {
                        k_attn_res_mix_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.attn_queries." + std::to_string(ip - 1)),
                                            b_in3, n_blocks, block_stride, M, nq, b_res);
                        if (is_swa && has_msgs) {
                            d2d(b_in3 + M_stride, b_in3, (size_t)M_stride * 4);
                            d2d(b_in3 + 2 * M_stride, b_in3, (size_t)M_stride * 4);
                        }
                    }
                } else {
                    d2d(b_in3, b_cur, (size_t)M_stride * 4);
                    if (!is_swa) {
                        d2d(b_in3 + M_stride, b_cur, (size_t)M_stride * 4);
                        d2d(b_in3 + 2 * M_stride, b_cur, (size_t)M_stride * 4);
                    }
                }
                sy_prof_fmark(FX_ARM);

                if (has_msgs) {
                    const char* cnames[3] = {"attn", "k", "v"};
                    const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
                    const size_t cat_stride = (size_t)max_batch * 2 * c.hidden, gate_stride = (size_t)max_batch * c.gate_rank;
                    const InkTensorInfo& t0 = man.get(p + ".controllers.attn.down_weight");
                    const InkTensorInfo& t1 = man.get(p + ".controllers.k.down_weight");
                    const InkTensorInfo& t2 = man.get(p + ".controllers.v.down_weight");
                    const bool fuse3 = t0.fmt == FMT_F32 && t1.fmt == FMT_F32 && t2.fmt == FMT_F32 &&
                                       t0.rows() == t1.rows() && t0.rows() == t2.rows() && t0.cols() == t1.cols() && t0.cols() == t2.cols();
                    if (b70_k && fuse3) {
                        k_b70_ctrl_cat_rms_3x_sg16(b_in3, b_msgs, b_cat, M_stride, cat_stride, M);
                        sy_prof_fmark(FX_CCAT);
#if INK_SY_HAS_JOINT_MATRIX
                        if (is_bmg_gpu() && M >= 64 && ((int)t0.cols() & 31) == 0 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX")) {
                            if (acfg.fast) {
                                k_jm_gemm_f32x3_bm64_sg16<false>(Q(),
                                    reinterpret_cast<const float*>(t0.dev_ptr), reinterpret_cast<const float*>(t1.dev_ptr),
                                    reinterpret_cast<const float*>(t2.dev_ptr), (int)t0.rows(), (int)t0.cols(),
                                    b_cat, b_cat + cat_stride, b_cat + 2 * cat_stride,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride, M);
                            } else {
                                k_jm_gemm_f32x3_bm64_sg16<true>(Q(),
                                    reinterpret_cast<const float*>(t0.dev_ptr), reinterpret_cast<const float*>(t1.dev_ptr),
                                    reinterpret_cast<const float*>(t2.dev_ptr), (int)t0.rows(), (int)t0.cols(),
                                    b_cat, b_cat + cat_stride, b_cat + 2 * cat_stride,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride, M);
                            }
                        } else
#endif
                        {
                            k_b70_linear_f32x3_hiocc_sg16(reinterpret_cast<const float*>(t0.dev_ptr), reinterpret_cast<const float*>(t1.dev_ptr),
                                                          reinterpret_cast<const float*>(t2.dev_ptr), (int)t0.rows(), (int)t0.cols(),
                                                          b_cat, b_cat + cat_stride, b_cat + 2 * cat_stride,
                                                          b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride, M);
                        }
                        sy_prof_fmark(FX_CLIN);
                        const float* nw0 = tf32(is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[0]));
                        const float* nw1 = tf32(is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[1]));
                        const float* nw2 = tf32(is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[2]));
                        const float* wg0 = tf32(p + ".controllers.attn.gain_weight");
                        const float* wf0 = tf32(p + ".controllers.attn.forget_weight");
                        const float* wg1 = tf32(p + ".controllers.k.gain_weight");
                        const float* wf1 = tf32(p + ".controllers.k.forget_weight");
                        const float* wg2 = tf32(p + ".controllers.v.gain_weight");
                        const float* wf2 = tf32(p + ".controllers.v.forget_weight");
#if INK_SY_HAS_JOINT_MATRIX
                        if (is_bmg_gpu() && M >= 64 && c.gate_rank == 64 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX")) {
                            float* g0 = b_cat;
                            float* f0 = b_cat + 3 * (size_t)M_stride;
                            if (acfg.fast) {
                                k_jm_gemm_f32x3_bm64_sg16<false>(Q(), wg0, wg1, wg2, D, 64,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride,
                                    g0, g0 + M_stride, g0 + 2 * M_stride, M);
                                k_jm_gemm_f32x3_bm64_sg16<false>(Q(), wf0, wf1, wf2, D, 64,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride,
                                    f0, f0 + M_stride, f0 + 2 * M_stride, M);
                            } else {
                                k_jm_gemm_f32x3_bm64_sg16<true>(Q(), wg0, wg1, wg2, D, 64,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride,
                                    g0, g0 + M_stride, g0 + 2 * M_stride, M);
                                k_jm_gemm_f32x3_bm64_sg16<true>(Q(), wf0, wf1, wf2, D, 64,
                                    b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride,
                                    f0, f0 + M_stride, f0 + 2 * M_stride, M);
                            }
                            k_b70_ctrl_blend_rms_n_sg16(b_in3, b_msgs, g0, f0, M_stride, nw0, nw1, nw2, M, 3);
                        } else
#endif
                        {
                            k_b70_ctrl_apply_norm_3x_sg16(b_in3, b_msgs, b_ctrl_gate, M_stride, gate_stride,
                                                          wg0, wf0, nw0, wg1, wf1, nw1, wg2, wf2, nw2, M);
                        }
                        sy_prof_fmark(FX_CAPP);
                    } else {
                        if (fuse3) {
                            for (int j = 0; j < 3; ++j) k_ctrl_cat_rms_sg16(b_in3 + (size_t)j * M_stride, b_msgs + (size_t)j * M_stride, b_cat + j * cat_stride, M);
                            sy_prof_fmark(FX_CCAT);
                            k_linear_f32x3_sg16(reinterpret_cast<const float*>(t0.dev_ptr), reinterpret_cast<const float*>(t1.dev_ptr),
                                                reinterpret_cast<const float*>(t2.dev_ptr), (int)t0.rows(), (int)t0.cols(),
                                                b_cat, b_cat + cat_stride, b_cat + 2 * cat_stride,
                                                b_ctrl_gate, b_ctrl_gate + gate_stride, b_ctrl_gate + 2 * gate_stride, M);
                            sy_prof_fmark(FX_CLIN);
                        }
                        for (int j = 0; j < 3; ++j) {
                            float* inp = b_in3 + (size_t)j * M_stride;
                            const float* mp = b_msgs + (size_t)j * M_stride;
                            if (!fuse3) {
                                k_ctrl_cat_rms_sg16(inp, mp, b_cat, M);
                                sy_prof_fmark(FX_CCAT);
                                dispatch_linear(man.get(p + ".controllers." + cnames[j] + ".down_weight"), b_cat, b_ctrl_gate, M);
                                sy_prof_fmark(FX_CLIN);
                            }
                            const float* gate_j = fuse3 ? (b_ctrl_gate + j * gate_stride) : b_ctrl_gate;
                            const std::string nkey = is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[j]);
                            k_ctrl_apply_norm_sg16(inp, mp, gate_j,
                                                   tf32(p + ".controllers." + cnames[j] + ".gain_weight"),
                                                   tf32(p + ".controllers." + cnames[j] + ".forget_weight"),
                                                   tf32(nkey), inp, M, 1);
                            sy_prof_fmark(FX_CAPP);
                        }
                    }
                } else {
                    if (is_swa) {
                        k_rms_norm_sg16(b_in3, tf32(p + ".attn_norm.weight"), b_in3, D, M);
                    } else if (b70_k) {
                        k_b70_rms_norm_3x_sg16(b_in3, M_stride,
                                               tf32(p + ".q_input_norm.weight"),
                                               tf32(p + ".k_input_norm.weight"),
                                               tf32(p + ".v_input_norm.weight"), M);
                    } else {
                        const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
                        for (int j = 0; j < 3; ++j) {
                            float* inp = b_in3 + (size_t)j * M_stride;
                            k_rms_norm_sg16(inp, tf32(p + "." + nnames[j]), inp, D, M);
                        }
                    }
                }
            }

            const float* in_q = b_in3;
            const float* in_k = (is_swa && !has_msgs) ? b_in3 : (b_in3 + M_stride);
            const float* in_v = (is_swa && !has_msgs) ? b_in3 : (b_in3 + 2 * M_stride);
            sy_prof_mark(PF_MIX);

            // Q, K, V, R, Sinks, GateAttn (+ optional dynamic ShortConv taps)
            const auto& tw_q = man.get(p + ".attn.wq_du.weight");
            const auto& tw_k = man.get(p + ".attn.wk_dv.weight");
            const auto& tw_v = man.get(p + ".attn.wv_dv.weight");
            const auto& tw_r = man.get(p + ".attn.wr_du.weight");
            const auto& tw_g = man.get(p + ".attn.gate_attn.weight");
            const auto& tw_s = man.get(p + ".attn.attn_sink_proj.weight");
            const bool f32_aux_ok = tw_s.fmt == FMT_F32 &&
                (is_swa || (man.get(p + ".attn.k_sconv.weight_proj").fmt == FMT_F32 &&
                            man.get(p + ".attn.v_sconv.weight_proj").fmt == FMT_F32));
            const bool can_fuse_qkvrg = b70_k && M <= 16 && f32_aux_ok &&
                tw_q.fmt == FMT_BF16 && tw_k.fmt == FMT_BF16 && tw_v.fmt == FMT_BF16 &&
                tw_r.fmt == FMT_BF16 && tw_g.fmt == FMT_BF16;
            const bool can_fuse_qkvrg_q8 = b70_k && M <= 16 && f32_aux_ok &&
                tw_q.fmt == FMT_Q8ROW && tw_k.fmt == FMT_Q8ROW && tw_v.fmt == FMT_Q8ROW &&
                tw_r.fmt == FMT_Q8ROW && tw_g.fmt == FMT_Q8ROW;
            if (can_fuse_qkvrg) {
                const float* w_kd = is_swa ? nullptr : reinterpret_cast<const float*>(man.get(p + ".attn.k_sconv.weight_proj").dev_ptr);
                const float* w_vd = is_swa ? nullptr : reinterpret_cast<const float*>(man.get(p + ".attn.v_sconv.weight_proj").dev_ptr);
                k_b70_qkvrg_fused_sg16(
                    reinterpret_cast<const uint16_t*>(tw_q.dev_ptr),
                    reinterpret_cast<const uint16_t*>(tw_r.dev_ptr),
                    reinterpret_cast<const uint16_t*>(tw_g.dev_ptr),
                    reinterpret_cast<const uint16_t*>(tw_k.dev_ptr),
                    reinterpret_cast<const uint16_t*>(tw_v.dev_ptr),
                    reinterpret_cast<const float*>(tw_s.dev_ptr), w_kd, w_vd,
                    in_q, in_k, in_v,
                    b_q, b_r, b_gate_attn, b_k_raw, b_v_raw,
                    b_sinks, b_kd_taps, b_vd_taps,
                    M, !is_swa);
            } else if (can_fuse_qkvrg_q8) {
                const float* w_kd = is_swa ? nullptr : reinterpret_cast<const float*>(man.get(p + ".attn.k_sconv.weight_proj").dev_ptr);
                const float* w_vd = is_swa ? nullptr : reinterpret_cast<const float*>(man.get(p + ".attn.v_sconv.weight_proj").dev_ptr);
                const int same_qkv = (in_k == in_q && in_v == in_q) ? 1 : 0;
                k_b70_quantize_x_q8_3x_sg16(in_q, in_k, in_v, M, same_qkv, xq3_s8_dev, xsc3_dev);
                k_b70_qkvrg_q8_fused_sg16(
                    tw_q.dev_ptr, tw_r.dev_ptr, tw_g.dev_ptr, tw_k.dev_ptr, tw_v.dev_ptr,
                    reinterpret_cast<const float*>(tw_s.dev_ptr), w_kd, w_vd,
                    in_q, in_k, in_v, xq3_s8_dev, xsc3_dev,
                    b_q, b_r, b_gate_attn, b_k_raw, b_v_raw,
                    b_sinks, b_kd_taps, b_vd_taps,
                    M, !is_swa);
#if INK_SY_HAS_JOINT_MATRIX
            } else if (acfg.fast && acfg.use_joint_matrix_xmx && is_bmg_gpu() && b70_k && M >= 128 &&
                       tw_q.fmt == FMT_Q8ROW && tw_k.fmt == FMT_Q8ROW && tw_v.fmt == FMT_Q8ROW &&
                       tw_r.fmt == FMT_Q8ROW && tw_g.fmt == FMT_Q8ROW) {
                const int same_qkv = (in_k == in_q && in_v == in_q) ? 1 : 0;
                k_b70_quantize_x_q8_3x_sg16(in_q, in_k, in_v, M, same_qkv, xq3_s8_dev, xsc3_dev);
                k_b70_jm_qkvrg_q8_bm128_sg16(
                    Q(), tw_q.dev_ptr, tw_r.dev_ptr, tw_g.dev_ptr, tw_k.dev_ptr, tw_v.dev_ptr,
                    xq3_s8_dev, xsc3_dev, same_qkv,
                    b_q, b_r, b_gate_attn, b_k_raw, b_v_raw, M);
                dispatch_linear(tw_s, in_q, b_sinks, M);
                if (!is_swa) {
                    dispatch_linear(man.get(p + ".attn.k_sconv.weight_proj"), in_k, b_kd_taps, M);
                    dispatch_linear(man.get(p + ".attn.v_sconv.weight_proj"), in_v, b_vd_taps, M);
                }
#if INK_SY_HAS_ONEAPI_BF16
            } else if (!acfg.fast && is_bmg_gpu() && b70_k && M >= 64 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX") &&
                       tw_q.fmt == FMT_BF16 && tw_k.fmt == FMT_BF16 && tw_v.fmt == FMT_BF16 &&
                       tw_r.fmt == FMT_BF16 && tw_g.fmt == FMT_BF16) {
                static const bool bf16_1term_x = env_truthy_arc("STRATA_INK_BF16_1TERM_X");
                if (!bf16_1term_x) {
                    k_b70_jm_qkvrg_bf16_bm128_sg16<true>(
                        Q(), reinterpret_cast<const uint16_t*>(tw_q.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_r.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_g.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_k.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_v.dev_ptr),
                        in_q, in_k, in_v,
                        b_q, b_r, b_gate_attn, b_k_raw, b_v_raw, M);
                } else {
                    k_b70_jm_qkvrg_bf16_bm128_sg16<false>(
                        Q(), reinterpret_cast<const uint16_t*>(tw_q.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_r.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_g.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_k.dev_ptr),
                        reinterpret_cast<const uint16_t*>(tw_v.dev_ptr),
                        in_q, in_k, in_v,
                        b_q, b_r, b_gate_attn, b_k_raw, b_v_raw, M);
                }
                dispatch_linear(tw_s, in_q, b_sinks, M);
                if (!is_swa) {
                    dispatch_linear(man.get(p + ".attn.k_sconv.weight_proj"), in_k, b_kd_taps, M);
                    dispatch_linear(man.get(p + ".attn.v_sconv.weight_proj"), in_v, b_vd_taps, M);
                }
#endif
#endif
            } else {
                dispatch_linear(tw_q, in_q, b_q, M);
                dispatch_linear(tw_k, in_k, b_k_raw, M);
                dispatch_linear(tw_v, in_v, b_v_raw, M);
                dispatch_linear(tw_r, in_q, b_r, M);
                dispatch_linear(tw_s, in_q, b_sinks, M);
                dispatch_linear(tw_g, in_q, b_gate_attn, M);
                if (!is_swa) {
                    dispatch_linear(man.get(p + ".attn.k_sconv.weight_proj"), in_k, b_kd_taps, M);
                    dispatch_linear(man.get(p + ".attn.v_sconv.weight_proj"), in_v, b_vd_taps, M);
                }
            }
            sy_prof_mark(PF_QKV);

            // 4-tap ShortConv on K & V + Q/R L2 clip + tau + KV store + GQA Attention
            const float* sc_layer = mod->static_sconv_dev + (size_t)ip * InkSyModel::kSconvLayerFloats;
            const int has_dyn = is_swa ? 0 : 1;
            const bool v_fp8 = visit_fp8[visit] != 0;
            const bool swa_use_chunk = is_swa && swa_chunk_pos0 >= 0 && b_k_chunk != nullptr;
            const bool swa_stg_dec = is_swa && single_contig && M >= 2 && M <= 16 &&
                                     (visit_kv_stride[visit] < c.swa_win + 16) && b_k_chunk != nullptr;
            const bool b70_attn_ok = b70_k && !use_bf16_sc &&
                                     (!v_fp8 || use_splitk_dec || can_flash_prefill) &&
                                     (!swa_use_chunk || can_flash_prefill);
            if (b70_attn_ok) {
                half* k_stg = (swa_stg_dec || swa_use_chunk) ? b_k_chunk : nullptr;
                half* v_stg = (swa_stg_dec || swa_use_chunk) ? b_v_chunk : nullptr;
                if (tree_mode) {
                    half* tk_v = tree_kv_k_slab + (size_t)visit * 16 * 1024;
                    half* tv_v = tree_kv_v_slab + (size_t)visit * 16 * 1024;
                    uint8_t* tk_fp8 = v_fp8 ? (tree_kv_k_fp8_slab + (size_t)visit * 16 * 1024) : nullptr;
                    uint8_t* tv_fp8 = v_fp8 ? (tree_kv_v_fp8_slab + (size_t)visit * 16 * 1024) : nullptr;
                    half* tk_sc = v_fp8 ? (tree_kv_k_sc_slab + (size_t)visit * 16 * c.n_kv) : nullptr;
                    half* tv_sc = v_fp8 ? (tree_kv_v_sc_slab + (size_t)visit * 16 * c.n_kv) : nullptr;
                    k_b70_post_qkv_tree_sg16(
                        b_q, tf32(p + ".attn.q_l2_clip.scale"),
                        b_r, tf32(p + ".attn.rel_l2_clip.scale"),
                        b_k_raw, b_v_raw,
                        sc_layer + InkSyModel::kSconvKOff, sc_layer + InkSyModel::kSconvVOff,
                        b_kd_taps, b_vd_taps, sc_hist_k[visit], sc_hist_v[visit],
                        sc_ring_k[visit], sc_ring_v[visit],
                        tk_v, tv_v, tk_fp8, tv_fp8, tk_sc, tv_sc,
                        b_pos, b_tree_meta, M, is_swa ? 1 : 0, has_dyn, v_fp8 ? 1 : 0);
                    sy_prof_mark(PF_SCONV);
                    if (!is_swa && use_splitk_dec) {
                        const bool v_qdec = use_quest_dec && v_fp8 && kv_q_min[visit] != nullptr;
                        if (v_qdec) {
                            k_b70_quest_select_decode_sg16(
                                b_q, kv_q_min[visit], kv_q_max[visit],
                                b_slot_ids, b_pos, b_tree_meta,
                                b_quest_sel_blks, b_quest_sel_cnt,
                                M, quest_max_blks, b70_quest_decode_blks(), 1024);
                        }
                        k_b70_flash_decode_gqa48_splitk_m16_sg16(
                            b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                            b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                            b_slot_ids, b_pos, b_attn_sk_m, b_attn_sk_l, b_attn_sk_o, b_attn_out,
                            M, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0,
                            b_tree_meta, tk_v, tv_v, tk_fp8, tv_fp8, tk_sc, tv_sc,
                            v_qdec ? b_quest_sel_blks : nullptr, v_qdec ? b_quest_sel_cnt : nullptr, v_qdec ? 1024 : 0);
                    } else {
                        k_b70_relpos_sink_gqa_tree_sg16(
                            b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                            b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                            tk_v, tv_v, tk_fp8, tv_fp8, tk_sc, tv_sc,
                            b_pos, b_tree_meta, b_attn_out,
                            M, is_swa ? 1 : 0, c.swa_win, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                    }
                } else {
                    if (M == 1) {
                        k_b70_post_qkv_m1_sg16(
                            b_q, tf32(p + ".attn.q_l2_clip.scale"),
                            b_r, tf32(p + ".attn.rel_l2_clip.scale"),
                            b_k_raw, b_v_raw,
                            sc_layer + InkSyModel::kSconvKOff, sc_layer + InkSyModel::kSconvVOff,
                            b_kd_taps, b_vd_taps, sc_hist_k[visit], sc_hist_v[visit],
                            (dbg && visit == 0) ? b_k : nullptr, (dbg && visit == 0) ? b_v : nullptr,
                            kv_k[visit], kv_v[visit],
                            b_slot_ids, b_pos, is_swa ? 1 : 0, has_dyn, visit_kv_stride[visit],
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit], v_fp8 ? 1 : 0);
                    } else if (single_contig && M <= 16 && !(dbg && visit == 0)) {
                        k_b70_post_qkv_m16_sg16(
                            b_q, tf32(p + ".attn.q_l2_clip.scale"),
                            b_r, tf32(p + ".attn.rel_l2_clip.scale"),
                            b_k_raw, b_v_raw,
                            sc_layer + InkSyModel::kSconvKOff, sc_layer + InkSyModel::kSconvVOff,
                            b_kd_taps, b_vd_taps, sc_hist_k[visit], sc_hist_v[visit],
                            sc_ring_k[visit], sc_ring_v[visit], save_ring,
                            kv_k[visit], kv_v[visit],
                            b_slot_ids, b_pos, M, is_swa ? 1 : 0, has_dyn, visit_kv_stride[visit],
                            k_stg, v_stg,
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit], v_fp8 ? 1 : 0);
                    } else {
                        k_b70_sconv4_kv_multi_sg16(
                            b_k_raw, b_v_raw,
                            sc_layer + InkSyModel::kSconvKOff, sc_layer + InkSyModel::kSconvVOff,
                            b_kd_taps, b_vd_taps, sc_hist_k[visit], sc_hist_v[visit],
                            b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                            b_k, b_v, n_active_slots, has_dyn,
                            sc_ring_k[visit], sc_ring_v[visit], save_ring, M);
                        k_b70_qr_kvstore_f16_sg16(
                            b_q, tf32(p + ".attn.q_l2_clip.scale"),
                            b_r, tf32(p + ".attn.rel_l2_clip.scale"),
                            b_k, b_v, kv_k[visit], kv_v[visit],
                            b_slot_ids, b_pos, M, is_swa ? 1 : 0, visit_kv_stride[visit],
                            k_stg, v_stg,
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit], v_fp8 ? 1 : 0);
                    }
                    if (!is_swa && v_fp8 && b70_quest_enabled() && kv_q_min[visit] != nullptr && single_slot_fast) {
                        k_b70_update_quest_bounds_sg16(
                            kv_k_fp8[visit], kv_k_sc[visit], kv_q_min[visit], kv_q_max[visit],
                            b_slot_ids, b_pos, M, visit_kv_stride[visit], quest_max_blks);
                    }
                    sy_prof_mark(PF_SCONV);
                    if (!is_swa && use_splitk_dec) {
                        if (M == 1) {
                            k_b70_flash_decode_gqa3_splitk_sg16(
                                b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                b_slot_ids, b_pos, b_attn_sk_m, b_attn_sk_l, b_attn_sk_o, b_attn_out,
                                c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                        } else {
                            const bool v_qdec = use_quest_dec && v_fp8 && kv_q_min[visit] != nullptr;
                            if (v_qdec) {
                                k_b70_quest_select_decode_sg16(
                                    b_q, kv_q_min[visit], kv_q_max[visit],
                                    b_slot_ids, b_pos, nullptr,
                                    b_quest_sel_blks, b_quest_sel_cnt,
                                    M, quest_max_blks, b70_quest_decode_blks(), 1024);
                            }
                            k_b70_flash_decode_gqa48_splitk_m16_sg16(
                                b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                b_slot_ids, b_pos, b_attn_sk_m, b_attn_sk_l, b_attn_sk_o, b_attn_out,
                                M, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0,
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                v_qdec ? b_quest_sel_blks : nullptr, v_qdec ? b_quest_sel_cnt : nullptr, v_qdec ? 1024 : 0);
                        }
                    } else if (can_flash_prefill) {
                        const bool v_qpref = !is_swa && v_fp8 && acfg.fast && b70_quest_enabled() &&
                                             kv_q_min[visit] != nullptr && b_quest_sel_blks != nullptr &&
                                             positions[M - 1] >= b70_quest_prefill_blks() * 64;
                        if (v_qpref) {
                            k_b70_quest_select_prefill_sg16(
                                b_q, kv_q_min[visit], kv_q_max[visit],
                                b_slot_ids, b_pos,
                                b_quest_sel_blks, b_quest_sel_cnt,
                                M, quest_max_blks, b70_quest_prefill_blks(), 1024);
                        }
                        k_b70_flash_prefill_gqa48_sg16(
                            b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                            b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                            swa_use_chunk ? b_k_chunk : nullptr, swa_use_chunk ? b_v_chunk : nullptr,
                            swa_use_chunk ? swa_chunk_pos0 : -1,
                            b_slot_ids, b_pos, positions, b_attn_out, M, is_swa ? 1 : 0,
                            c.swa_win, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0,
                            acfg.fast ? 0 : 1,
                            v_qpref ? b_quest_sel_blks : nullptr, v_qpref ? b_quest_sel_cnt : nullptr, v_qpref ? 1024 : 0);
                        if (swa_use_chunk) {
                            k_b70_commit_swa_stg_f16_sg16(
                                b_k_chunk, b_v_chunk, kv_k[visit], kv_v[visit],
                                b_slot_ids, b_pos, M, visit_kv_stride[visit]);
                        }
                    } else {
                        k_b70_relpos_sink_gqa_vec_sg16(
                            b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                            b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                            b_slot_ids, b_pos, b_attn_out, M, is_swa ? 1 : 0,
                            c.swa_win, c.rel_extent, visit_kv_stride[visit],
                            k_stg, v_stg);
                        if (swa_stg_dec) {
                            k_b70_commit_swa_stg_f16_sg16(
                                k_stg, v_stg, kv_k[visit], kv_v[visit],
                                b_slot_ids, b_pos, M, visit_kv_stride[visit]);
                        }
                    }
                }
            } else {
                const bool use_ex_attn = v_fp8 || swa_use_chunk;
                if (!use_bf16_sc) {
                    k_sconv4_multi_sg16(b_k_raw, sc_layer + InkSyModel::kSconvKOff, b_kd_taps, sc_hist_k[visit],
                                        b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                        b_k, n_active_slots, 1024, has_dyn, sc_ring_k[visit], save_ring, M);
                    k_sconv4_multi_sg16(b_v_raw, sc_layer + InkSyModel::kSconvVOff, b_vd_taps, sc_hist_v[visit],
                                        b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                        b_v, n_active_slots, 1024, has_dyn, sc_ring_v[visit], save_ring, M);
                } else {
                    k_sconv4_multi_bf16_sg16(b_k_raw, sc_layer + InkSyModel::kSconvKOff, b_kd_taps, sc_hist_k16[visit],
                                             b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                             b_k, n_active_slots, 1024, has_dyn, sc_ring_k16[visit], save_ring, 8);
                    k_sconv4_multi_bf16_sg16(b_v_raw, sc_layer + InkSyModel::kSconvVOff, b_vd_taps, sc_hist_v16[visit],
                                             b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                             b_v, n_active_slots, 1024, has_dyn, sc_ring_v16[visit], save_ring, 8);
                }

                k_qr_clip_tau_sg16(b_q, tf32(p + ".attn.q_l2_clip.scale"),
                                   b_r, tf32(p + ".attn.rel_l2_clip.scale"),
                                   b_pos, M, is_swa ? 1 : 0);
                if (!use_ex_attn) {
                    k_kv_norm_store_f16_sg16(b_k, b_v, kv_k[visit], kv_v[visit],
                                             b_slot_ids, b_pos, M, is_swa ? 1 : 0, visit_kv_stride[visit]);
                    sy_prof_mark(PF_SCONV);
                    k_relpos_sink_gqa_sg16(b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                           b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                           b_slot_ids, b_pos, b_attn_out, M, is_swa ? 1 : 0,
                                           c.swa_win, c.rel_extent, visit_kv_stride[visit]);
                } else {
                    half* kc = swa_use_chunk ? b_k_chunk : nullptr;
                    half* vc = swa_use_chunk ? b_v_chunk : nullptr;
                    k_kv_norm_store_ex_sg16(b_k, b_v, kv_k[visit], kv_v[visit],
                                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                            kc, vc, b_slot_ids, b_pos, M, is_swa ? 1 : 0, c.swa_win,
                                            visit_kv_stride[visit], v_fp8 ? 1 : 0, swa_use_chunk ? 1 : 0);
                    sy_prof_mark(PF_SCONV);
                    if (!is_swa && use_splitk_dec && !swa_use_chunk) {
                        if (M == 1) {
                            k_b70_flash_decode_gqa3_splitk_sg16(
                                b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                b_slot_ids, b_pos, b_attn_sk_m, b_attn_sk_l, b_attn_sk_o, b_attn_out,
                                c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                        } else {
                            k_b70_flash_decode_gqa48_splitk_m16_sg16(
                                b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                b_slot_ids, b_pos, b_attn_sk_m, b_attn_sk_l, b_attn_sk_o, b_attn_out,
                                M, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                        }
                    } else if (can_flash_prefill) {
                        k_b70_flash_prefill_gqa48_sg16(
                            b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                            b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                            kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                            kc, vc, (swa_use_chunk ? swa_chunk_pos0 : -1),
                            b_slot_ids, b_pos, positions, b_attn_out, M, is_swa ? 1 : 0,
                            c.swa_win, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0,
                            acfg.fast ? 0 : 1);
                    } else {
                        k_flash_relpos_gqa_sg16(b_q, b_r, mod->rel_proj_pad_dev + (size_t)ip * 16 * 1025,
                                                b_sinks, b_gate_attn, kv_k[visit], kv_v[visit],
                                                kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                                kc, vc, (swa_use_chunk ? swa_chunk_pos0 : -1),
                                                b_slot_ids, b_pos, b_attn_out, M, is_swa ? 1 : 0,
                                                c.swa_win, c.rel_extent, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                    }
                    if (swa_use_chunk) {
                        k_kv_commit_swa_ring_sg16(kc, vc, kv_k[visit], kv_v[visit],
                                                  kv_k_fp8[visit], kv_v_fp8[visit], kv_k_sc[visit], kv_v_sc[visit],
                                                  b_slot_ids, b_pos, M, c.swa_win, visit_kv_stride[visit], v_fp8 ? 1 : 0);
                    }
                }
            }
            sy_prof_mark(PF_ATTN);
            if (visit == 0) {
                dbg_buf("v0_q", b_q, 3072); dbg_buf("v0_k", b_k, 1024); dbg_buf("v0_v", b_v, 1024);
                dbg_buf("v0_sinks", b_sinks, 24); dbg_buf("v0_attn", b_attn_out, 3072);
            }

            // Output projection + attn_sconv + block/residual update
            dispatch_linear(man.get(p + ".attn.wo_ud.weight"), b_attn_out, b_wo_raw, M);
            bool mlp_mix_fused_m1 = false;
            if (b70_k && !use_bf16_sc && M == 1 && !dbg) {
                const bool is_blk_bnd = (ip % c.block_size == 0);
                k_b70_sconv_attn_res_mlp_mix_m1_sg16(
                    b_wo_raw, sc_layer + InkSyModel::kSconvAttnOff, sc_hist_attn[visit], b_slot_ids,
                    b_res, b_cur, b_blocks, n_blocks, block_stride,
                    is_blk_bnd ? 1 : 0,
                    tf32("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                    tf32(p + ".mlp_norm.weight"),
                    has_msgs ? 1 : 0, b_msgs + 3 * M_stride, b_mlp_in, b_cat);
                if (is_blk_bnd) ++n_blocks;
                mlp_mix_fused_m1 = true;
            } else if (b70_k && !use_bf16_sc) {
                const bool is_blk_bnd = (ip % c.block_size == 0);
                float* blk_slot = is_blk_bnd ? (b_blocks + (size_t)n_blocks * block_stride) : nullptr;
                if (tree_mode) {
                    k_b70_sconv_attn_res_tree_sg16(
                        b_wo_raw, sc_layer + InkSyModel::kSconvAttnOff, sc_hist_attn[visit],
                        sc_ring_attn[visit], b_tree_meta, b_res, b_cur, blk_slot,
                        is_blk_bnd ? 1 : 0, M);
                } else {
                    k_b70_sconv_attn_res_sg16(b_wo_raw, sc_layer + InkSyModel::kSconvAttnOff, sc_hist_attn[visit],
                                              b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                              b_res, b_cur, blk_slot, (dbg && visit == 0) ? b_wo : nullptr,
                                              n_active_slots, is_blk_bnd ? 1 : 0, sc_ring_attn[visit], save_ring, M);
                }
                if (visit == 0) { dbg_buf("v0_wo_raw", b_wo_raw, D); dbg_buf("v0_wo", b_wo, D); }
                if (is_blk_bnd) ++n_blocks;
            } else {
                if (!use_bf16_sc) {
                    k_sconv4_multi_sg16(b_wo_raw, sc_layer + InkSyModel::kSconvAttnOff, nullptr, sc_hist_attn[visit],
                                        b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                        b_wo, n_active_slots, D, 0, sc_ring_attn[visit], save_ring, M);
                } else {
                    k_sconv4_multi_bf16_sg16(b_wo_raw, sc_layer + InkSyModel::kSconvAttnOff, nullptr, sc_hist_attn16[visit],
                                             b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                             b_wo, n_active_slots, D, 0, sc_ring_attn16[visit], save_ring, 8);
                }
                if (visit == 0) { dbg_buf("v0_wo_raw", b_wo_raw, D); dbg_buf("v0_wo", b_wo, D); }

                if (ip % c.block_size == 0) {
                    d2d(b_blocks + (size_t)n_blocks * block_stride, b_res, (size_t)M_stride * 4);
                    ++n_blocks;
                    d2d(b_cur, b_wo, (size_t)M_stride * 4);
                } else {
                    k_add_sg16(b_res, b_wo, b_cur, M_stride);
                }
            }
            sy_prof_mark(PF_WO);

            // ---- MoE Sublayer ----
            sy_prof_fmark(FX_RES);
            if (mlp_mix_fused_m1) {
                sy_prof_fmark(FX_MARM);
                if (has_msgs) {
                    const float* mp = b_msgs + 3 * M_stride;
                    sy_prof_fmark(FX_MCCAT);
                    dispatch_linear(man.get(p + ".controllers.mlp.down_weight"), b_cat, b_ctrl_gate, M);
                    sy_prof_fmark(FX_MCLIN);
                    k_b70_ctrl_apply_norm_1x_sg16(b_mlp_in, mp, b_ctrl_gate,
                                                  tf32(p + ".controllers.mlp.gain_weight"),
                                                  tf32(p + ".controllers.mlp.forget_weight"),
                                                  tf32(p + ".mlp_norm.weight"), b_mlp_in, M);
                    sy_prof_fmark(FX_MCAPP);
                } else {
                    sy_prof_fmark(FX_MNORM);
                }
            } else if (b70_k && !has_msgs) {
                k_b70_attn_res_mix_rms_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                                            tf32(p + ".mlp_norm.weight"), b_mlp_in, n_blocks, block_stride, M, b_res);
                sy_prof_fmark(FX_MARM);
                sy_prof_fmark(FX_MNORM);
            } else if (b70_k && has_msgs) {
                const float* mp = b_msgs + 3 * M_stride;
                k_b70_attn_res_mix_ctrl_cat_1x_sg16(
                    b_blocks, b_cur, tf32("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                    mp, b_mlp_in, b_cat, n_blocks, block_stride, M, b_res);
                sy_prof_fmark(FX_MARM);
                sy_prof_fmark(FX_MCCAT);
                dispatch_linear(man.get(p + ".controllers.mlp.down_weight"), b_cat, b_ctrl_gate, M);
                sy_prof_fmark(FX_MCLIN);
                const float* wg_m = tf32(p + ".controllers.mlp.gain_weight");
                const float* wf_m = tf32(p + ".controllers.mlp.forget_weight");
                const float* nw_m = tf32(p + ".mlp_norm.weight");
#if INK_SY_HAS_JOINT_MATRIX
                if (is_bmg_gpu() && M >= 64 && c.gate_rank == 64 && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX")) {
                    if (acfg.fast) {
                        k_jm_gemm_f32_bm64_sg16<false>(Q(), wg_m, D, 64, b_ctrl_gate, b_cat, M);
                        k_jm_gemm_f32_bm64_sg16<false>(Q(), wf_m, D, 64, b_ctrl_gate, b_cat + M_stride, M);
                    } else {
                        k_jm_gemm_f32_bm64_sg16<true>(Q(), wg_m, D, 64, b_ctrl_gate, b_cat, M);
                        k_jm_gemm_f32_bm64_sg16<true>(Q(), wf_m, D, 64, b_ctrl_gate, b_cat + M_stride, M);
                    }
                    k_b70_ctrl_blend_rms_n_sg16(b_mlp_in, mp, b_cat, b_cat + M_stride, M_stride, nw_m, nw_m, nw_m, M, 1);
                } else
#endif
                {
                    k_b70_ctrl_apply_norm_1x_sg16(b_mlp_in, mp, b_ctrl_gate, wg_m, wf_m, nw_m, b_mlp_in, M);
                }
                sy_prof_fmark(FX_MCAPP);
            } else {
                k_attn_res_mix_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                                    b_mlp_in, n_blocks, block_stride, M, 1, b_res);
                sy_prof_fmark(FX_MARM);
                if (has_msgs) {
                    const float* mp = b_msgs + 3 * M_stride;
                    if (b70_k) k_b70_ctrl_cat_rms_1x_sg16(b_mlp_in, mp, b_cat, M);
                    else k_ctrl_cat_rms_sg16(b_mlp_in, mp, b_cat, M);
                    sy_prof_fmark(FX_MCCAT);
                    dispatch_linear(man.get(p + ".controllers.mlp.down_weight"), b_cat, b_ctrl_gate, M);
                    sy_prof_fmark(FX_MCLIN);
                    if (b70_k) {
                        k_b70_ctrl_apply_norm_1x_sg16(b_mlp_in, mp, b_ctrl_gate,
                                                      tf32(p + ".controllers.mlp.gain_weight"),
                                                      tf32(p + ".controllers.mlp.forget_weight"),
                                                      tf32(p + ".mlp_norm.weight"), b_mlp_in, M);
                    } else {
                        k_ctrl_apply_norm_sg16(b_mlp_in, mp, b_ctrl_gate,
                                               tf32(p + ".controllers.mlp.gain_weight"),
                                               tf32(p + ".controllers.mlp.forget_weight"),
                                               tf32(p + ".mlp_norm.weight"), b_mlp_in, M, 1);
                    }
                    sy_prof_fmark(FX_MCAPP);
                } else {
                    k_rms_norm_sg16(b_mlp_in, tf32(p + ".mlp_norm.weight"), b_mlp_in, D, M);
                    sy_prof_fmark(FX_MNORM);
                }
            }

            const uint8_t gu_f_l = (ip < (int)layer_gu_fmt.size()) ? layer_gu_fmt[ip] : 0;
            const uint8_t dn_f_l = (ip < (int)layer_dn_fmt.size()) ? layer_dn_fmt[ip] : 0;
            const uint32_t g_gt_l = (ip < (int)layer_gguf_gu_type.size()) ? layer_gguf_gu_type[ip] : 0;
            const uint32_t g_dt_l = (ip < (int)layer_gguf_dn_type.size()) ? layer_gguf_dn_type[ip] : 0;
            const bool any_gguf_l = (gu_f_l == FMT_GGUF_RAW || dn_f_l == FMT_GGUF_RAW);
#if INK_SY_HAS_JOINT_MATRIX
            const bool gguf_bm128_ok = !any_gguf_l ||
                                       ((gu_f_l != FMT_GGUF_RAW || b70_gguf_gu_xmx_supported(g_gt_l)) &&
                                        (dn_f_l != FMT_GGUF_RAW || b70_gguf_dn_xmx_supported(g_dt_l)));
            const bool exact_xmx_moe = !acfg.fast && is_bmg_gpu() && b70_k && M >= 64 && gguf_bm128_ok &&
                                       !use_bf16_sc && !env_truthy_arc("STRATA_INK_NO_EXACT_XMX");
            const bool exact_bm128 = exact_xmx_moe && (M >= 128 || any_gguf_l);
            const bool fast_bm128_f16 = acfg.fast && acfg.use_joint_matrix_xmx && is_bmg_gpu() && b70_k &&
                                        (M >= 128 || (M >= 64 && any_gguf_l)) && gguf_bm128_ok && !use_bf16_sc;
#else
            const bool exact_xmx_moe = false;
            const bool exact_bm128 = false;
            const bool fast_bm128_f16 = false;
#endif
            const bool std_single_gpu_moe = !(mod->ep2_active && mod->q_peer) && !hybrid.active &&
#if INK_SY_HAS_JOINT_MATRIX
                                            !((acfg.fast && acfg.use_joint_matrix_xmx && M > 16) || exact_xmx_moe) &&
#endif
                                            !(xmx_enabled() && M >= 32);
            const bool fused_router_plan = b70_k && std_single_gpu_moe && (M == 1);

            dispatch_linear(man.get(p + ".mlp.gate.weight"), b_mlp_in, b_r_logits, M);
            sy_prof_fmark(FX_GATE);
            const bool tail_allowed = !(mod->ep2_active && mod->q_peer) && !hybrid.active;
            const bool fast_dec_tail = acfg.fast && is_bmg_gpu() && tcfg.on && tail_allowed && !tcfg.calib &&
                                       M <= 16 && visit >= 18 && env_truthy_arc("STRATA_INK_AGGR_DEC_TAIL");
            const bool tail_visit_on = (tcfg.on && tail_allowed && !tcfg.calib && ((tcfg.visit_mask >> visit) & 1ull) != 0) || fast_dec_tail;
            uint64_t* tcnt_ptr = (tcfg.on && tail_allowed && tcfg.stats) ? b_tail_stats : nullptr;
            half* yp_f16_ptr = fast_bm128_f16 ? reinterpret_cast<half*>(b_moe_yp) : nullptr;
            if (!tail_visit_on && !tcnt_ptr) {
                if (fused_router_plan) {
                    k_b70_router_topk8_plan_m1_sg16(b_r_logits, tf32(p + ".mlp.gate.bias"),
                                                    b_topk_idx, b_topk_w, c.route_scale,
                                                    b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq);
                } else {
                    k_router_topk8_sg16(b_r_logits, tf32(p + ".mlp.gate.bias"), b_topk_idx, b_topk_w, c.route_scale, M);
                }
            } else {
                const int fr0 = fast_dec_tail ? std::min(tcfg.first_rank - 1, 4) : (tail_visit_on ? (tcfg.first_rank - 1) : 8);
                const float r_thr = fast_dec_tail ? std::max(tcfg.thr, 0.115f) : (tail_visit_on ? tcfg.thr : -1.0f);
                const float r_cap = fast_dec_tail ? 0.22f : tcfg.cap;
                const int r_renorm = fast_dec_tail ? 1 : tcfg.renorm;
                if (fused_router_plan) {
                    k_b70_router_topk8_plan_tail_m1_sg16(
                        b_r_logits, tf32(p + ".mlp.gate.bias"),
                        b_topk_idx, b_topk_w, c.route_scale,
                        b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq,
                        fr0, r_thr, r_cap, r_renorm, b_moe_yp, visit, tcnt_ptr);
                } else {
                    k_b70_router_topk8_tail_sg16(
                        b_r_logits, tf32(p + ".mlp.gate.bias"),
                        b_topk_idx, b_topk_w, c.route_scale, M,
                        fr0, r_thr, r_cap, r_renorm, b_moe_yp, visit, tcnt_ptr, yp_f16_ptr,
                        fast_dec_tail ? 1 : 0);
                }
            }
            sy_prof_mark(PF_ROUTER);

            bool moe_epilogue_fused = false;
            if (mod->ep2_active && mod->q_peer) {
                // Dual-GPU Expert Parallelism: run GPU 1 routed experts concurrently on q_peer while GPU 0 runs its share!
                sycl::queue& q1 = *mod->q_peer;
                const int P = M * 8;
                const int max_uniq = std::min(128, P);
                const InkSyExpertDev* ex_g0 = mod->expert_dev + (size_t)ip * c.n_experts;
                const InkSyExpertDev* ex_g1 = mod->expert_dev_g1 + (size_t)ip * c.n_experts;

                // 1. Stage MoE inputs (b_mlp_in, b_topk_idx, b_topk_w) to GPU 1 (P2P direct or host-pinned bounce)
                if (mod->ep2_p2p) {
                    if (acfg.active && acfg.use_l0_ep2_barrier) {
                        sycl::event ev_g0 = Q().ext_oneapi_submit_barrier();
                        q1.ext_oneapi_submit_barrier({ev_g0});
                    } else {
                        wait();
                    }
                    q1.memcpy(g1_mlp_in, b_mlp_in, (size_t)M * D * sizeof(float));
                    q1.memcpy(g1_topk_idx, b_topk_idx, (size_t)P * sizeof(int));
                    q1.memcpy(g1_topk_w, b_topk_w, (size_t)P * sizeof(float));
                } else {
                    d2h(h_ep_x, b_mlp_in, (size_t)M * D * sizeof(float));
                    d2h(h_ep_idx, b_topk_idx, (size_t)P * sizeof(int));
                    d2h(h_ep_w, b_topk_w, (size_t)P * sizeof(float));
                    wait();
                    q1.memcpy(g1_mlp_in, h_ep_x, (size_t)M * D * sizeof(float));
                    q1.memcpy(g1_topk_idx, h_ep_idx, (size_t)P * sizeof(int));
                    q1.memcpy(g1_topk_w, h_ep_w, (size_t)P * sizeof(float));
                }

                // 2. Launch GPU 1 experts asynchronously FIRST (overlaps 100% with GPU 0!)
                k_moe_plan_sg16_q(q1, g1_topk_idx, P, g1_moe_uexp, g1_moe_uoff, g1_moe_ucnt, g1_moe_pairs, g1_moe_n_uniq, ex_g1);
                k_moe_gu_situ_sg16_q(q1, ex_g1, g1_mlp_in, g1_moe_uexp, g1_moe_uoff, g1_moe_ucnt, g1_moe_pairs, g1_moe_n_uniq, max_uniq, g1_moe_h);
                k_moe_dn_sg16_q(q1, ex_g1, g1_topk_w, g1_moe_uexp, g1_moe_uoff, g1_moe_ucnt, g1_moe_pairs, g1_moe_n_uniq, max_uniq, g1_moe_h, g1_moe_yp);
                k_moe_reduce8_sg16_q(q1, g1_moe_yp, g1_moe_raw, M, ex_g1, g1_topk_idx);
                sycl::event ev_g1 = mod->ep2_p2p
                    ? q1.memcpy(g0_ep_y1, g1_moe_raw, (size_t)M * D * sizeof(float))
                    : q1.memcpy(h_ep_y1, g1_moe_raw, (size_t)M * D * sizeof(float));

                // 3. Concurrently run GPU 0 experts (and CPU hybrid experts if any overflowed both GPUs)
                if (hybrid.active) {
                    hybrid.run_moe_hybrid(ip, visit_pass, M,
                                          b_mlp_in, b_topk_idx, b_topk_w,
                                          b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq,
                                          b_moe_h, b_moe_yp, b_moe_raw);
                } else {
                    k_moe_plan_sg16_q(Q(), b_topk_idx, P, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, ex_g0);
                    k_moe_gu_situ_sg16_q(Q(), ex_g0, b_mlp_in, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h);
                    k_moe_dn_sg16_q(Q(), ex_g0, b_topk_w, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, b_moe_yp);
                    k_moe_reduce8_sg16_q(Q(), b_moe_yp, b_moe_raw, M, ex_g0, b_topk_idx);
                }

                // 4. Synchronize GPU 1 partial sum & reduce on GPU 0 (L0 device-event barrier when P2P + STRATA_INK_INTELARC=1!)
                if (mod->ep2_p2p && acfg.active && acfg.use_l0_ep2_barrier) {
                    Q().ext_oneapi_submit_barrier({ev_g1});
                } else {
                    ev_g1.wait();
                    if (!mod->ep2_p2p) {
                        h2d(g0_ep_y1, h_ep_y1, (size_t)M * D * sizeof(float));
                    }
                }
                k_add_sg16(b_moe_raw, g0_ep_y1, b_moe_raw, M_stride);
            } else if (hybrid.active) {
                hybrid.run_moe_hybrid(ip, visit_pass, M,
                                      b_mlp_in, b_topk_idx, b_topk_w,
                                      b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq,
                                      b_moe_h, b_moe_yp, b_moe_raw);
#if INK_SY_HAS_JOINT_MATRIX
            } else if ((acfg.fast && acfg.use_joint_matrix_xmx && M > 16) || exact_xmx_moe) {
                // Zero-oneMKL GPU-side active-expert bucket planner + native SG16 joint_matrix XMX MoE (0 CPU d2h, 0 global w_f16!)
                const int P = M * 8;
                const int max_uniq = std::min(128, P);
                const int max_xm_tiles = std::min(INK_MOE_MAX_XM_TILES, (P + 127) / 128 + 128);
                const InkSyExpertDev* ex_layer = mod->expert_dev + (size_t)ip * c.n_experts;
                const uint8_t gu_f = gu_f_l;
                const uint8_t dn_f = dn_f_l;
                const uint32_t g_gt = g_gt_l;
                const uint32_t g_dt = g_dt_l;
                const bool gguf_gu_xm_ok = b70_gguf_gu_xmx_supported(g_gt);
                const bool gguf_dn_xm_ok = b70_gguf_dn_xmx_supported(g_dt);
                const bool allow_gguf_xm = b70_k && (gu_f == FMT_GGUF_RAW && dn_f == FMT_GGUF_RAW && gguf_gu_xm_ok && gguf_dn_xm_ok);
                if (fast_bm128_f16) {
                    half* x_in_f16 = reinterpret_cast<half*>(b_wo);
                    k_b70_f32_to_f16_sg16(Q(), b_mlp_in, x_in_f16, (size_t)M * D);
                    k_moe_plan_active_sg16(Q(), b_topk_idx, P, 1, b_moe_bk, b_moe_pairs, ex_layer, any_gguf_l);
                    if (gu_f == FMT_GGUF_RAW) {
                        b70_dispatch_jm_moe_gu_gguf_bm128<true, true>(
                            Q(), g_gt, ex_layer, x_in_f16, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, iq_grid_table_dev());
                    } else {
                        k_b70_jm_moe_gu_bm128_sg16<false, true, true>(Q(), ex_layer, x_in_f16, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h);
                    }
                    if (dn_f == FMT_GGUF_RAW) {
                        b70_dispatch_jm_moe_dn_gguf_bm128<true, true>(
                            Q(), g_dt, ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp, iq_grid_table_dev());
                    } else {
                        k_b70_jm_moe_dn_bm128_sg16<false, true>(Q(), ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp);
                    }
                } else if (exact_bm128) {
                    static const bool moe_2term = env_truthy_arc("STRATA_INK_MOE_2TERM");
                    k_moe_plan_active_sg16(Q(), b_topk_idx, P, 1, b_moe_bk, b_moe_pairs, ex_layer, any_gguf_l);
                    if (any_gguf_l) {
                        if (gu_f == FMT_GGUF_RAW) {
                            b70_dispatch_jm_moe_gu_gguf_bm128<false, false>(
                                Q(), g_gt, ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, iq_grid_table_dev());
                        } else {
                            k_b70_jm_moe_gu_bm128_sg16<false, false>(Q(), ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h);
                        }
                        if (dn_f == FMT_GGUF_RAW) {
                            b70_dispatch_jm_moe_dn_gguf_bm128<false, false>(
                                Q(), g_dt, ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp, iq_grid_table_dev());
                        } else {
                            k_b70_jm_moe_dn_bm128_sg16<false, false>(Q(), ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp);
                        }
                    } else if (moe_2term) {
                        k_b70_jm_moe_gu_bm128_sg16<true, false>(Q(), ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h);
                        k_b70_jm_moe_dn_bm128_sg16<true, false>(Q(), ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp);
                    } else {
                        k_b70_jm_moe_gu_bm128_sg16<false, false>(Q(), ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h);
                        k_b70_jm_moe_dn_bm128_sg16<false, false>(Q(), ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_xm_tiles, b_moe_h, b_moe_yp);
                    }
                } else {
                    k_moe_plan_active_sg16(Q(), b_topk_idx, P, xmx_moe_min_n(), b_moe_bk, b_moe_pairs, ex_layer, allow_gguf_xm);
                    if (allow_gguf_xm) {
                        b70_dispatch_jm_moe_gu_gguf(Q(), g_gt, ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_uniq, b_moe_h, iq_grid_table_dev());
                        b70_dispatch_jm_moe_dn_gguf(Q(), g_dt, ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_uniq, b_moe_h, b_moe_yp, iq_grid_table_dev());
                    } else {
                        k_jm_moe_gu_situ_sg16(Q(), ex_layer, b_mlp_in, b_moe_bk, b_moe_pairs, max_uniq, b_moe_h, iq_grid_table_dev());
                        k_jm_moe_dn_sg16(Q(), ex_layer, b_topk_w, b_moe_bk, b_moe_pairs, max_uniq, b_moe_h, b_moe_yp, iq_grid_table_dev());
                    }
                    if (!(b70_k && gu_f == FMT_GGUF_RAW &&
                          b70_dispatch_moe_gu_gguf_exact(g_gt, ex_layer, b_mlp_in, b_moe_bk->sm_uexp, b_moe_bk->sm_uoff,
                                                         b_moe_bk->sm_ucnt, b_moe_pairs, &b_moe_bk->n_sm, max_uniq, b_moe_h, M))) {
                        k_moe_gu_situ_sg16(ex_layer, b_mlp_in, b_moe_bk->sm_uexp, b_moe_bk->sm_uoff, b_moe_bk->sm_ucnt,
                                           b_moe_pairs, &b_moe_bk->n_sm, max_uniq, b_moe_h);
                    }
                    if (!(b70_k && dn_f == FMT_GGUF_RAW &&
                          b70_dispatch_moe_dn_gguf_exact(g_dt, ex_layer, b_topk_w, b_moe_bk->sm_uexp, b_moe_bk->sm_uoff,
                                                         b_moe_bk->sm_ucnt, b_moe_pairs, &b_moe_bk->n_sm, max_uniq, b_moe_h, b_moe_yp, M))) {
                        k_moe_dn_sg16(ex_layer, b_topk_w, b_moe_bk->sm_uexp, b_moe_bk->sm_uoff, b_moe_bk->sm_ucnt,
                                      b_moe_pairs, &b_moe_bk->n_sm, max_uniq, b_moe_h, b_moe_yp);
                    }
                }
                if (b70_k && !use_bf16_sc) {
                    sy_prof_mark(PF_MOE);
                    k_b70_moe_reduce8_sconv_add_sg16(b_moe_yp, sc_layer + InkSyModel::kSconvMlpOff, sc_hist_mlp[visit],
                                                     b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                                     b_res, b_cur, n_active_slots, sc_ring_mlp[visit], save_ring, M,
                                                     yp_f16_ptr);
                    moe_epilogue_fused = true;
                } else {
                    k_moe_reduce8_sg16(b_moe_yp, b_moe_raw, M);
                }
#endif
            } else if (xmx_enabled() && M >= 32) {
                const int P = M * 8;
                std::vector<int32_t> h_topk((size_t)P);
                d2h(h_topk.data(), b_topk_idx, (size_t)P * sizeof(int32_t));
                wait();
                std::vector<std::vector<int>> by_exp((size_t)c.n_experts);
                for (int pid = 0; pid < P; ++pid) { const int e = h_topk[pid]; if (e >= 0 && e < c.n_experts) by_exp[e].push_back(pid); }
                std::vector<int> all_pairs, sm_uexp, sm_uoff, sm_ucnt;
                struct XmxItem { int e, off, cnt; };
                std::vector<XmxItem> xmx_items;
                const int xmx_min = xmx_moe_min_n();
                for (int e = 0; e < c.n_experts; ++e) {
                    const int cnt = (int)by_exp[e].size();
                    if (cnt == 0) continue;
                    const int off = (int)all_pairs.size();
                    for (int pid : by_exp[e]) all_pairs.push_back(pid);
                    if (cnt >= xmx_min) xmx_items.push_back({e, off, cnt});
                    else { sm_uexp.push_back(e); sm_uoff.push_back(off); sm_ucnt.push_back(cnt); }
                }
                h2d_sync(b_moe_pairs, all_pairs.data(), all_pairs.size() * sizeof(int));
                const InkSyExpertDev* ex_layer = mod->expert_dev + (size_t)ip * c.n_experts;
                for (const auto& it : xmx_items) {
                    ink_xmx_moe_single(mod->h_ed[(size_t)ip * c.n_experts + it.e], b_mlp_in, b_topk_w, b_moe_pairs, it.off, it.cnt, b_moe_yp);
                }
                if (!sm_uexp.empty()) {
                    const int n_su = (int)sm_uexp.size();
                    h2d_sync(b_moe_uexp, sm_uexp.data(), (size_t)n_su * sizeof(int));
                    h2d_sync(b_moe_uoff, sm_uoff.data(), (size_t)n_su * sizeof(int));
                    h2d_sync(b_moe_ucnt, sm_ucnt.data(), (size_t)n_su * sizeof(int));
                    h2d_sync(b_moe_n_uniq, &n_su, sizeof(int));
                    k_moe_gu_situ_sg16(ex_layer, b_mlp_in, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, n_su, b_moe_h);
                    k_moe_dn_sg16(ex_layer, b_topk_w, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, n_su, b_moe_h, b_moe_yp);
                }
                if (b70_k && !use_bf16_sc) {
                    sy_prof_mark(PF_MOE);
                    k_b70_moe_reduce8_sconv_add_sg16(b_moe_yp, sc_layer + InkSyModel::kSconvMlpOff, sc_hist_mlp[visit],
                                                     b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                                     b_res, b_cur, n_active_slots, sc_ring_mlp[visit], save_ring, M);
                    moe_epilogue_fused = true;
                } else {
                    k_moe_reduce8_sg16(b_moe_yp, b_moe_raw, M);
                }
            } else if (b70_k) {
                const int P = M * 8;
                const int max_uniq = std::min(128, P);
                if (!fused_router_plan) {
                    k_moe_plan_sg16(b_topk_idx, P, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq);
                }
                const InkSyExpertDev* ex_layer = mod->expert_dev + (size_t)ip * c.n_experts;
                const uint8_t gu_f = (ip < (int)layer_gu_fmt.size()) ? layer_gu_fmt[ip] : 0;
                const uint8_t dn_f = (ip < (int)layer_dn_fmt.size()) ? layer_dn_fmt[ip] : 0;
                const uint32_t g_gt = (ip < (int)layer_gguf_gu_type.size()) ? layer_gguf_gu_type[ip] : 0;
                const uint32_t g_dt = (ip < (int)layer_gguf_dn_type.size()) ? layer_gguf_dn_type[ip] : 0;
                bool gu_done = false;
                // On Xe2 (bmg_g31), Exact-SG32 FP32 FMA beats Q8_1 dp4a by 11%-32% on IQ* & Q4_K while avoiding
                // 2 extra quant_q8_1 launches per layer; Q6_K (type 14) is 1.17x faster on dp4a at M<=16.
                const bool use_gguf_dp4a = acfg.fast && M <= 16 &&
                                           (env_truthy_arc("STRATA_INK_GGUF_DP4A") ||
                                            (!env_truthy_arc("STRATA_INK_NO_GGUF_DP4A") && g_gt == 14u));
                if (gu_f == FMT_GGUF_RAW && g_gt != 0) {
                    if (use_gguf_dp4a) {
                        gu_done = b70_dispatch_moe_gu_gguf_dp4a(g_gt, ex_layer, b_mlp_in, b_gguf_xq,
                                                                b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, M);
                    }
                    if (!gu_done) {
                        gu_done = b70_dispatch_moe_gu_gguf_exact(g_gt, ex_layer, b_mlp_in,
                                                                 b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, M);
                    }
                }
                if (!gu_done) {
                    k_b70_moe_gu_situ_sg16(ex_layer, b_mlp_in, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, M, gu_f);
                }
                bool dn_done = false;
                if (dn_f == FMT_GGUF_RAW && g_dt != 0) {
                    if (use_gguf_dp4a) {
                        dn_done = b70_dispatch_moe_dn_gguf_dp4a(g_dt, ex_layer, b_topk_w,
                                                                b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, b_gguf_hq, b_moe_yp, M);
                    }
                    if (!dn_done) {
                        dn_done = b70_dispatch_moe_dn_gguf_exact(g_dt, ex_layer, b_topk_w,
                                                                 b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, b_moe_yp, M);
                    }
                }
                if (!dn_done) {
                    k_b70_moe_dn_sg16(ex_layer, b_topk_w, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, b_moe_yp, M, dn_f);
                }
                if (!use_bf16_sc) {
                    sy_prof_mark(PF_MOE);
                    if (tree_mode) {
                        k_b70_moe_reduce8_sconv_tree_add_sg16(
                            b_moe_yp, sc_layer + InkSyModel::kSconvMlpOff, sc_hist_mlp[visit],
                            sc_ring_mlp[visit], b_tree_meta, b_res, b_cur, M);
                    } else {
                        k_b70_moe_reduce8_sconv_add_sg16(b_moe_yp, sc_layer + InkSyModel::kSconvMlpOff, sc_hist_mlp[visit],
                                                         b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                                         b_res, b_cur, n_active_slots, sc_ring_mlp[visit], save_ring, M);
                    }
                    moe_epilogue_fused = true;
                } else {
                    k_moe_reduce8_sg16(b_moe_yp, b_moe_raw, M);
                }
            } else {
                const int P = M * 8;
                const int max_uniq = std::min(128, P);
                k_moe_plan_sg16(b_topk_idx, P, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq);
                const InkSyExpertDev* ex_layer = mod->expert_dev + (size_t)ip * c.n_experts;
                k_moe_gu_situ_sg16(ex_layer, b_mlp_in, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h);
                k_moe_dn_sg16(ex_layer, b_topk_w, b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_n_uniq, max_uniq, b_moe_h, b_moe_yp);
                k_moe_reduce8_sg16(b_moe_yp, b_moe_raw, M);
            }
            if (!moe_epilogue_fused) {
                sy_prof_mark(PF_MOE);
                if (!use_bf16_sc) {
                    k_sconv4_multi_sg16(b_moe_raw, sc_layer + InkSyModel::kSconvMlpOff, nullptr, sc_hist_mlp[visit],
                                        b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                        b_moe_out, n_active_slots, D, 0, sc_ring_mlp[visit], save_ring, M);
                } else {
                    k_sconv4_multi_bf16_sg16(b_moe_raw, sc_layer + InkSyModel::kSconvMlpOff, nullptr, sc_hist_mlp16[visit],
                                             b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx,
                                             b_moe_out, n_active_slots, D, 0, sc_ring_mlp16[visit], save_ring, 8);
                }
                k_add_sg16(b_res, b_moe_out, b_cur, M_stride);
            }
            sy_prof_mark(PF_TAILV);
            if (dbg) {
                char tb[64];
                std::snprintf(tb, sizeof(tb), "v%d_ip%d_moeh", visit, ip); dbg_buf(tb, b_moe_h, 8 * 1152);
                std::snprintf(tb, sizeof(tb), "v%d_ip%d_cur", visit, ip); dbg_buf(tb, b_cur, D);
            }
        };

        // 2. Prelude (0..5)
        int visit = 0;
        for (int ip = 0; ip < c.core_start; ++ip) run_visit(ip, visit++, 0, false);

        // 3. Looped Core (6..17 x 3 passes)
        d2d(b_prelude, b_cur, (size_t)M_stride * 4);
        prelude_n_blocks = n_blocks;
        for (int p_idx = 0; p_idx < c.num_passes; ++p_idx) {
            int bank_n = 0;
            if (p_idx > 0) {
                bank_n = n_blocks - (prelude_n_blocks + 1);
                if (b70_k) {
                    k_b70_pass_boundary_copy_sg16(b_bank_blk, b_blocks, prelude_n_blocks, bank_n, block_stride,
                                                  b_bank_out, b_cur, b_prelude, M_stride);
                } else {
                    for (int bi = 0; bi < bank_n; ++bi) {
                        d2d(b_bank_blk + (size_t)bi * block_stride,
                            b_blocks + (size_t)(prelude_n_blocks + 1 + bi) * block_stride, (size_t)M_stride * 4);
                    }
                    d2d(b_bank_out, b_cur, (size_t)M_stride * 4);
                    d2d(b_cur, b_prelude, (size_t)M_stride * 4);
                }
                n_blocks = prelude_n_blocks;
            }
            for (int ip = c.core_start; ip < c.core_end; ++ip) {
                if (p_idx > 0 && !b70_k) {
                    k_attn_res_mix_sg16(b_bank_blk, b_bank_out,
                                        mod->msg_queries_dev + (size_t)(ip - c.core_start) * 4 * D,
                                        b_msgs, bank_n, block_stride, M, 4);
                }
                run_visit(ip, visit++, p_idx, p_idx > 0, bank_n);
            }
        }

        // 4. Coda (18..23)
        for (int ip = c.core_end; ip < c.n_phys; ++ip) run_visit(ip, visit++, 0, false);

        // 5. Final Output Attention-Residual + model.llm.norm
        if (b70_k) {
            k_b70_attn_res_mix_rms_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.output_query"),
                                        tf32("model.llm.norm.weight"), b_h_norm, n_blocks, block_stride, M, nullptr);
        } else {
            k_attn_res_mix_sg16(b_blocks, b_cur, tf32("model.llm.attn_res.output_query"), b_h_out, n_blocks, block_stride, M, 1);
            k_rms_norm_sg16(b_h_out, tf32("model.llm.norm.weight"), b_h_norm, D, M);
        }

        // 6. Optional DFlash 2 or dormant DSpark 4-tap ingest into context KV ring
        if (out_taps4_host != nullptr) {
            d2d(b_taps4 + 3 * M_stride, b_h_norm, (size_t)M_stride * 4);
            d2h(out_taps4_host, b_taps4, (size_t)4 * M_stride * 4);
        } else if (save_tree_taps) {
            d2d(b_taps4 + 3 * M_stride, b_h_norm, (size_t)M_stride * 4);
        }
        if (need_df2_ing) {
            if (out_taps4_host == nullptr) d2d(b_taps4 + 3 * M_stride, b_h_norm, (size_t)M_stride * 4);
            df2.ingest_gpu(b_taps4, b_slot_ids, b_pos, M);
        } else if (record_dspark_ctx && use_dspark) {
            if (out_taps4_host == nullptr) d2d(b_taps4 + 3 * M_stride, b_h_norm, (size_t)M_stride * 4);
            const float* fw = df32("dspark.fuse_weight");
            for (int dl = 0; dl < 3; ++dl) {
                std::string dp = "dspark.layers." + std::to_string(dl);
                k_dspark_mix_taps_sg16(b_taps4, fw, df32(dp + ".dflare_norm.weight"), b_mlp_in, dl, M, M);
                dispatch_linear(man.get_d(dp + ".self_attn.k_proj_ctx.weight"), b_mlp_in, b_k_raw, M);
                dispatch_linear(man.get_d(dp + ".self_attn.v_proj_ctx.weight"), b_mlp_in, b_v_raw, M);
                k_dspark_ctx_kv_store_sg16(b_k_raw, b_v_raw, df32(dp + ".self_attn.k_norm_ctx.weight"),
                                           dsp_ctx_k[dl], dsp_ctx_v[dl], b_slot_ids, b_pos,
                                           M, max_ctx, c.dspark_rope_theta);
            }
            k_dspark_mix_taps_sg16(b_taps4, fw, df32("dspark.markov_head.dflare_norm.weight"), dsp_frnn_tmp, 3, M, M);
            // Scatter latest f_rnn per slot on GPU (in ascending token order)
            for (int m = 0; m < M; ++m) {
                d2d(dsp_frnn_slot + (size_t)slot_ids[m] * D, dsp_frnn_tmp + (size_t)m * D, (size_t)D * 4);
            }
        }

        // 7. Unembed + softcap(30.0) + argmax / top-128 candidates (supports arbitrary want_idx_host rows & >64 rows!)
        if (logits_mode > 0) {
            const int V_un = c.vocab_unpadded;
            if (logits_mode == 1 && !out_cand_val) {
                const float* x_un = b_h_norm + (size_t)(M - 1) * D;
                dispatch_linear(man.get("model.llm.unembed.weight"), x_un, b_logits, 1, V_un);
                if (b70_k && out_argmax_host && !out_logits_host) {
                    k_b70_softcap_argmax_rows_sg16(b_logits, b_argmax, V_un, 1, c.logit_softcap);
                    if (!capturing) d2h(h_argmax_stage, b_argmax, 4);
                } else {
                    k_softcap_sg16(b_logits, V_un, c.logit_softcap);
                    if (out_argmax_host) {
                        k_argmax_rows_sg16(b_logits, b_argmax, V_un, 1);
                        if (!capturing) d2h(h_argmax_stage, b_argmax, 4);
                    }
                    if (out_logits_host && !capturing) {
                        d2h(out_logits_host, b_logits, (size_t)V_un * 4);
                    }
                }
            } else if (cand_last_only || cand_all_small) {
                const int rc = cand_last_only ? 1 : M;
                const float* x_un = cand_last_only ? (b_h_norm + (size_t)(M - 1) * D) : b_h_norm;
                dispatch_linear(man.get("model.llm.unembed.weight"), x_un, b_logits, rc, V_un);
                if (b70_k) {
                    k_b70_softcap_top128_rows_sg16(b_logits, V_un, rc, c.logit_softcap, b_cand_val, b_cand_idx, b_cand_fin,
                                                   b_top_stg_v, b_top_stg_i, b_top_stg_rem, b_top_stg_fin);
                } else {
                    k_softcap_sg16(b_logits, rc * V_un, c.logit_softcap);
                    k_top128_rows_sg16(b_logits, V_un, rc, b_cand_val, b_cand_idx, b_cand_fin);
                }
                if (!capturing) {
                    d2h(h_cand_val, b_cand_val, (size_t)rc * 128 * sizeof(float));
                    d2h(h_cand_idx, b_cand_idx, (size_t)rc * 128 * sizeof(int32_t));
                    d2h(h_cand_fin, b_cand_fin, (size_t)rc);
                }
            } else if (argmax_all_small) {
                dispatch_linear(man.get("model.llm.unembed.weight"), b_h_norm, b_logits, M, V_un);
                if (b70_k) {
                    k_b70_softcap_argmax_rows_sg16(b_logits, b_argmax, V_un, M, c.logit_softcap);
                } else {
                    k_softcap_sg16(b_logits, M * V_un, c.logit_softcap);
                    k_argmax_rows_sg16(b_logits, b_argmax, V_un, M);
                }
                if (!capturing) d2h(h_argmax_stage, b_argmax, (size_t)M * 4);
            } else {
                const int total_out = (want_idx_host && n_want > 0) ? n_want : (logits_mode == 1 ? 1 : M);
                const int logit_cap = std::min(max_batch, 64);
                for (int r0 = 0; r0 < total_out; r0 += logit_cap) {
                    const int rc = std::min(logit_cap, total_out - r0);
                    const float* x_src = (logits_mode == 1 && !(want_idx_host && n_want > 0))
                                       ? (b_h_norm + (size_t)(M - 1) * D)
                                       : (b_h_norm + (size_t)r0 * D);
                    if (want_idx_host && n_want > 0) {
                        for (int j = 0; j < rc; ++j) {
                            d2d(b_h_out + (size_t)j * D, b_h_norm + (size_t)want_idx_host[r0 + j] * D, (size_t)D * 4);
                        }
                        x_src = b_h_out;
                    }
                    dispatch_linear(man.get("model.llm.unembed.weight"), x_src, b_logits, rc, V_un);
                    k_softcap_sg16(b_logits, rc * V_un, c.logit_softcap);
                    if (out_cand_val && out_cand_idx && out_cand_fin) {
                        k_top128_rows_sg16(b_logits, V_un, rc, b_cand_val, b_cand_idx, b_cand_fin);
                        d2h(h_cand_val, b_cand_val, (size_t)rc * 128 * sizeof(float));
                        d2h(h_cand_idx, b_cand_idx, (size_t)rc * 128 * sizeof(int32_t));
                        d2h(h_cand_fin, b_cand_fin, (size_t)rc);
                    }
                    if (out_argmax_host) {
                        k_argmax_rows_sg16(b_logits, b_argmax, V_un, rc);
                        d2h(h_argmax_stage, b_argmax, (size_t)rc * 4);
                    }
                    if (out_logits_host) {
                        d2h(out_logits_host + (size_t)r0 * V_un, b_logits, (size_t)rc * V_un * 4);
                    }
                    if (r0 + logit_cap < total_out) {
                        wait();
                        if (out_cand_val && out_cand_idx && out_cand_fin) {
                            std::memcpy(out_cand_val + (size_t)r0 * 128, h_cand_val, (size_t)rc * 128 * sizeof(float));
                            std::memcpy(out_cand_idx + (size_t)r0 * 128, h_cand_idx, (size_t)rc * 128 * sizeof(int32_t));
                            std::memcpy(out_cand_fin + r0, h_cand_fin, (size_t)rc);
                        }
                        if (out_argmax_host) {
                            std::memcpy(out_argmax_host + r0, h_argmax_stage, (size_t)rc * 4);
                        }
                    }
                }
            }
        }
        };  // enqueue_all

        if (record_only) {
            return graph_ok ? run_graph(graph_key, [&] { enqueue_all(true); }, /*record_only=*/true) : false;
        }

        bool graph_done = false;
        if (graph_ok) {
            graph_done = run_graph(graph_key, [&] { enqueue_all(true); });
            if (graph_done) {
                const int V_un = c.vocab_unpadded;
                if (logits_mode == 1 && !out_cand_val) {
                    if (out_argmax_host) d2h(h_argmax_stage, b_argmax, 4);
                    if (out_logits_host) d2h(out_logits_host, b_logits, (size_t)V_un * 4);
                } else if (cand_last_only || cand_all_small) {
                    const int rc = cand_last_only ? 1 : M;
                    d2h(h_cand_val, b_cand_val, (size_t)rc * 128 * sizeof(float));
                    d2h(h_cand_idx, b_cand_idx, (size_t)rc * 128 * sizeof(int32_t));
                    d2h(h_cand_fin, b_cand_fin, (size_t)rc);
                } else if (argmax_all_small) {
                    d2h(h_argmax_stage, b_argmax, (size_t)M * 4);
                }
            }
        }
        if (!graph_done) enqueue_all(false);

        if (need_df2_ing) {
            df2.update_ctx_hi(slot_ids, positions, M);
        }
        if (!tree_mode && use_dflash2 && (acfg.active || bmg_def) && n_active_slots == 1) {
            df2.record_pld_tokens_pos(slot_ids[0], tok_ids, positions, M);
        }

        sy_prof_mark(PF_HEAD);
        sy_prof_before_wait();
        wait();
        if (logits_mode > 0) {
            if (logits_mode == 1 && !out_cand_val) {
                if (out_argmax_host) out_argmax_host[0] = h_argmax_stage[0];
            } else if (cand_last_only || cand_all_small) {
                const int rc = cand_last_only ? 1 : M;
                std::memcpy(out_cand_val, h_cand_val, (size_t)rc * 128 * sizeof(float));
                std::memcpy(out_cand_idx, h_cand_idx, (size_t)rc * 128 * sizeof(int32_t));
                std::memcpy(out_cand_fin, h_cand_fin, (size_t)rc);
            } else if (argmax_all_small) {
                std::memcpy(out_argmax_host, h_argmax_stage, (size_t)M * 4);
            } else {
                const int total_out = (want_idx_host && n_want > 0) ? n_want : (logits_mode == 1 ? 1 : M);
                const int logit_cap = std::min(max_batch, 64);
                const int last_r0 = ((total_out - 1) / logit_cap) * logit_cap;
                const int last_rc = total_out - last_r0;
                if (last_rc > 0) {
                    if (out_cand_val && out_cand_idx && out_cand_fin) {
                        std::memcpy(out_cand_val + (size_t)last_r0 * 128, h_cand_val, (size_t)last_rc * 128 * sizeof(float));
                        std::memcpy(out_cand_idx + (size_t)last_r0 * 128, h_cand_idx, (size_t)last_rc * 128 * sizeof(int32_t));
                        std::memcpy(out_cand_fin + last_r0, h_cand_fin, (size_t)last_rc);
                    }
                    if (out_argmax_host) {
                        std::memcpy(out_argmax_host + last_r0, h_argmax_stage, (size_t)last_rc * 4);
                    }
                }
            }
        }
        sy_prof_end();
        return true;
    }

    // 1-Replay SYCL-Graph-Capturable Winning-Path Commit (ShortConv + KV + Quest + DFlash 2 Ingest)
    void run_tree_commit(int slot, int anchor_pos, int M_tree, int n_emit, int last_node,
                         const int* win_nodes, const int* win_slots, const int* win_pos,
                         bool record_only = false) {
        const int nv = mod->man.c.n_visits;
        if (!record_only) {
            h_win_path_stage->slot       = slot;
            h_win_path_stage->anchor_pos = anchor_pos;
            h_win_path_stage->n_win      = n_emit;
            h_win_path_stage->last_node  = last_node;
            h_win_path_stage->m_tree     = M_tree;
            for (int s = 0; s < 16; ++s) {
                h_win_path_stage->win_nodes[s] = (s < n_emit) ? win_nodes[s] : 0;
                h_win_sp_stage[s]              = slot;
                h_win_sp_stage[16 + s]         = (s < n_emit) ? win_pos[s] : anchor_pos;
            }
            h2d(b_win_path,  h_win_path_stage, sizeof(InkSyWinPath));
            h2d(b_win_slots, h_win_sp_stage,      16 * sizeof(int));
            h2d(b_win_pos,   h_win_sp_stage + 16, 16 * sizeof(int));
        }

        auto enqueue_commit = [&]() {
            k_b70_sc_copy_all_visits_win_sg16(sc_hist_slab, sc_ring_slab, b_win_path, nv, max_slots, kScRingSteps);
            k_b70_tree_commit_kv_all_sg16(
                d_tree_vdesc, tree_kv_k_slab, tree_kv_v_slab,
                tree_kv_k_fp8_slab, tree_kv_v_fp8_slab, tree_kv_k_sc_slab, tree_kv_v_sc_slab,
                b_win_path, nv);
            if (use_fp8_kv && b70_quest_enabled() && b_quest_sel_blks != nullptr) {
                k_b70_update_quest_bounds_all_sg16(d_tree_vdesc, b_win_path, nv);
            }
            k_b70_gather_tree_taps4_sg16(b_taps4, b_tree_taps4, b_win_path);
            df2.ingest_gpu_win(b_tree_taps4, b_win_slots, b_win_pos, &b_win_path->n_win);
        };

        bool g_done = false;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        const bool bmg_def = is_bmg_gpu();
        const int g_env = sy_graph_env_mode();
        const bool want_g = (g_env == 1) || (g_env < 0 && ((arc_cfg().active && arc_cfg().use_graph) || bmg_def));
        if (want_g && !tree_commit_graph_failed && !sy_prof().on && !sy_kprof().on) {
            namespace sx = sycl::ext::oneapi::experimental;
            try {
                if (!tree_commit_graph_exec) {
                    wait();
                    sx::command_graph<sx::graph_state::modifiable> g(Q().get_context(), Q().get_device());
                    g.begin_recording(Q());
                    try { enqueue_commit(); } catch (...) { try { g.end_recording(Q()); } catch (...) {} throw; }
                    g.end_recording(Q());
                    tree_commit_graph_exec = std::make_shared<GraphExec>(g.finalize());
                    fprintf(stderr, "[ink_sycl] SYCL graph recorded (tree_commit)\n");
                }
                if (record_only) return;
                Q().ext_oneapi_graph(*tree_commit_graph_exec);
                g_done = true;
            } catch (const std::exception& e) {
                tree_commit_graph_failed = true;
                tree_commit_graph_exec.reset();
                fprintf(stderr, "[ink_sycl] tree_commit SYCL graph off: %s\n", e.what());
                try { wait(); } catch (...) {}
                if (record_only) return;
            }
        }
#endif
        if (record_only) return;
        if (!g_done) enqueue_commit();
    }

    // Side-effect-free SYCL command_graph pre-recording at slot prompt-len hint (0 GPU executions, 0 state changes!)
    void warmup_decode_graphs(int slot, int prompt_len) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        if (!use_dflash2 || max_slots != 1 || slot != 0 || hybrid.active || (mod && mod->ep2_active && mod->q_peer)) return;
        if (sy_prof().on || sy_kprof().on || graph_failed || env_truthy_arc("STRATA_INK_NO_GRAPH_WARMUP")) return;
        const bool bmg_def = is_bmg_gpu();
        const int g_env = sy_graph_env_mode();
        const bool want_graph = (g_env == 1) || (g_env < 0 && ((arc_cfg().active && arc_cfg().use_graph) || bmg_def));
        if (!want_graph) return;

        const auto& man = mod->man;
        const auto& c = man.c;
        const auto& unemb = man.get("model.llm.unembed.weight");
        int32_t dummy_d[16]{};
        float dummy_c[16]{};
        const int base_pos = std::clamp(std::max(16, prompt_len), 16, std::max(16, max_ctx - 32));

        // 1. Pre-record 5-layer Block-8 DFlash 2 drafter graph
        df2.draft_block8(
            slot, 100, base_pos, 7,
            man.get("model.llm.embed.weight"), tf32("model.llm.embed_norm.weight"), c.vocab_padded,
            [&](const float* x7, float* raw_lg, int rows) {
                dispatch_linear(unemb, x7, raw_lg, rows, c.vocab_unpadded);
            },
            dummy_d, dummy_c, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, /*record_only=*/true);

        // 2. Pre-record M=1 plain fallback + M=4, 8, 16 linear verify graphs (100% zero graph-compile during decode!)
        int tok_b[16]{}, slot_b[16]{}, pos_b[16]{}, argm[16]{};
        for (int i = 0; i < 16; ++i) {
            tok_b[i] = 100;
            slot_b[i] = slot;
            pos_b[i] = base_pos + i;
        }
        float dummy_lg = 0.0f;
        int want0 = 0;
        float dummy_cv[128]{};
        int32_t dummy_ci[128]{};
        uint8_t dummy_cf = 1;
        forward_batch(tok_b, slot_b, pos_b, 1, nullptr, nullptr, 1, &dummy_lg, nullptr, true,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, /*record_only=*/true);
        forward_batch(tok_b, slot_b, pos_b, 1, nullptr, nullptr, 2, nullptr, nullptr, true,
                      &want0, 1, dummy_cv, dummy_ci, &dummy_cf, nullptr, nullptr, /*record_only=*/true);
        forward_batch(tok_b, slot_b, pos_b, 4, nullptr, nullptr, 2, nullptr, argm, true,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, /*record_only=*/true);
        forward_batch(tok_b, slot_b, pos_b, 8, nullptr, nullptr, 2, nullptr, argm, true,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, /*record_only=*/true);
        forward_batch(tok_b, slot_b, pos_b, 16, nullptr, nullptr, 2, nullptr, argm, true,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, /*record_only=*/true);

        // 3. Pre-record M=8 and M=12 speculative tree verify + tree_commit_graph_exec
        if (!env_truthy_arc("STRATA_INK_NO_SPEC_TREE") && b70_kernels_enabled() && !use_bf16_sc && tree_kv_k_slab != nullptr) {
            for (int m_tree : {8, 12}) {
                InkSyTreeMeta tmeta{};
                tmeta.slot = slot;
                tmeta.anchor_pos = base_pos;
                tmeta.M = m_tree;
                for (int m = 0; m < m_tree; ++m) {
                    tmeta.anc1[m] = (int8_t)(m - 1);
                    tmeta.anc2[m] = (int8_t)(m - 2);
                    tmeta.anc3[m] = (int8_t)(m - 3);
                    tmeta.depth[m] = (uint8_t)m;
                    for (int d = 0; d < 16; ++d) tmeta.anc_at_depth[m][d] = (d <= m) ? (int8_t)d : -1;
                    tmeta.anc_mask[m] = (uint16_t)((1u << (m + 1)) - 1u);
                }
                forward_batch(tok_b, slot_b, pos_b, m_tree, nullptr, nullptr, 2, nullptr, argm, true,
                              nullptr, 0, nullptr, nullptr, nullptr, nullptr, &tmeta, /*record_only=*/true);
            }
            run_tree_commit(slot, base_pos, 8, 1, 0, tok_b, slot_b, pos_b, /*record_only=*/true);
        }
#else
        (void)slot; (void)prompt_len;
#endif
    }

    // Native SYCL SG16 DFlash 2 Block-8 + 128K Hash SuffixDrafter (returns 0..min(15, max_draft))
    int dflash2_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* out_drafts,
                      Df2ForkInfo* out_fork = nullptr, bool* out_was_pld = nullptr,
                      int32_t* out_pld_first = nullptr, bool* out_pld_gen = nullptr,
                      int32_t* out_raw_d7 = nullptr, float* out_raw_c7 = nullptr,
                      float* out_confs_opt = nullptr) {
        if (!use_dflash2 || anchor_pos <= 0 || anchor_pos + 18 >= max_ctx) return 0;
        const auto& man = mod->man;
        const auto& c = man.c;
        const auto& unemb = man.get("model.llm.unembed.weight");
        float confs_local[16]{};
        float* confs = out_confs_opt ? out_confs_opt : confs_local;
        const bool allow_pld = (arc_cfg().active || is_bmg_gpu()) && !env_truthy_arc("STRATA_INK_NO_PLD");
        return df2.draft_block8(
            slot, anchor_tok, anchor_pos, max_draft,
            man.get("model.llm.embed.weight"), tf32("model.llm.embed_norm.weight"), c.vocab_padded,
            [&](const float* x7, float* raw_lg, int rows) {
                dispatch_linear(unemb, x7, raw_lg, rows, c.vocab_unpadded);
            },
            out_drafts, confs, allow_pld, out_fork, out_was_pld, out_pld_first, out_pld_gen,
            out_raw_d7, out_raw_c7);
    }

    // On-GPU Zero-Rollback Speculative Tree Verify (M=8 / M=12 2-Branch Tree + M=4/8/16 PLD, 0-ULP Exact!)
    int dflash2_spec_step_greedy(int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
                                 int32_t* out_emitted, int* out_drafted) {
        if (!use_dflash2 || max_emit < 2 || anchor_pos <= 0 || anchor_pos + 18 >= max_ctx) return 0;
        int32_t draft[16]{};
        float confs[16]{};
        int32_t raw_d7[7]{};
        float raw_c7[7]{};
        Df2ForkInfo fork{};
        bool was_pld = false, pld_gen = false;
        int32_t pld_first = -1;
        const int max_d = std::min(15, max_emit - 1);
        const int nd = dflash2_draft(slot, anchor_tok, anchor_pos, max_d, draft, &fork,
                                     &was_pld, &pld_first, &pld_gen, raw_d7, raw_c7, confs);
        if (nd <= 0) return 0;

        static const bool no_tree = env_truthy_arc("STRATA_INK_NO_SPEC_TREE");
        const bool can_tree = !no_tree && b70_kernels_enabled() && !use_bf16_sc &&
                              max_slots == 1 && slot == 0 && tree_kv_k_slab != nullptr;
        const bool chain_spliced = (nd >= 1 && (nd > 7 || draft[nd - 1] != raw_d7[nd - 1]));
        auto run_linear_step = [&]() -> int {
            snapshot_slot(slot);
            int l_tok[16], l_slt[16], l_pos[16], l_argm[16];
            const int M_lin = nd + 1;
            const int M_pad = (!sy_prof().on && !sy_kprof().on)
                ? ((M_lin <= 4) ? 4 : ((M_lin <= 8) ? 8 : 16))
                : M_lin;
            l_tok[0] = anchor_tok; l_slt[0] = slot; l_pos[0] = anchor_pos;
            for (int i = 0; i < nd; ++i) {
                l_tok[i + 1] = draft[i];
                l_slt[i + 1] = slot;
                l_pos[i + 1] = anchor_pos + 1 + i;
            }
            for (int i = M_lin; i < M_pad; ++i) {
                l_tok[i] = anchor_tok;
                l_slt[i] = slot;
                l_pos[i] = anchor_pos + i;
            }
            if (!forward_batch(l_tok, l_slt, l_pos, M_pad, nullptr, nullptr, 2, nullptr, l_argm, true)) {
                return -1;
            }
            if (out_drafted) *out_drafted = nd;
            int n_emit = 0;
            for (int i = 0; i < M_lin && n_emit < max_emit; ++i) {
                out_emitted[n_emit++] = l_argm[i];
                if (i < nd && l_argm[i] != draft[i]) break;
            }
            df2.observe_spec_step(slot, anchor_tok, anchor_pos, was_pld, pld_first, pld_gen, nd, n_emit);
            if (n_emit < M_pad) {
                rollback_slot(slot, anchor_pos + n_emit);
            }
            return n_emit;
        };

        const bool use_tree_step = can_tree && !was_pld && !chain_spliced && nd <= 7 && max_d >= 4 &&
                                   fork.fork_step >= 0 && fork.alt_id >= 0 && fork.alt_ev >= 0.08f;
        if (!use_tree_step) {
            return run_linear_step();
        }

        // Build Best-First 2-Branch DFlash 2 Speculative Tree (M=8 or M=12)
        int tok_b[16]{};
        int parent_b[16]{};
        int depth_b[16]{};
        int M = 0;

        auto has_child_tok = [](const int* tk, const int* pr, int n_cur, int par, int32_t t) -> bool {
            for (int j = 1; j < n_cur; ++j) if (pr[j] == par && tk[j] == t) return true;
            return false;
        };

        {
            const bool chain_diverged = (nd >= 1 && nd <= 7 && draft[nd - 1] != raw_d7[nd - 1]);
            const int p_len = std::min({chain_diverged ? nd : 7, max_d, df2.max_m_cap - 1});
            int32_t p_tok[7]{};
            float   p_prob[7]{};
            for (int i = 0; i < p_len; ++i) {
                if (i < nd) { p_tok[i] = draft[i]; p_prob[i] = std::clamp(confs[i], 0.0f, 1.0f); }
                else        { p_tok[i] = raw_d7[i]; p_prob[i] = std::clamp(raw_c7[i], 0.0f, 1.0f); }
            }

            auto pack_tree = [&](int cap_m, int* out_tk, int* out_pr, int* out_dp, float& out_ev) -> int {
                out_tk[0] = anchor_tok; out_pr[0] = -1; out_dp[0] = 0;
                out_ev = 1.0f;
                int cnt = 1;
                if (p_len <= 0 || cap_m <= 1) return cnt;

                int p_node[7]  = {-1, -1, -1, -1, -1, -1, -1};
                float p_ev[7]  = {};
                float c_surv   = 1.0f;
                for (int i = 0; i < p_len; ++i) {
                    c_surv *= p_prob[i];
                    p_ev[i] = c_surv;
                }

                // Always include primary depth-1 token P[0]
                out_tk[1] = p_tok[0]; out_pr[1] = 0; out_dp[1] = 1;
                p_node[0] = 1; out_ev += p_ev[0]; cnt = 2;

                int p_idx = 1;
                int b1_idx = 0, b1_last_node = -1;
                float b1_cur_ev = fork.alt_ev;
                const bool b1_ok = (fork.fork_step >= 0 && fork.fork_step < p_len && fork.alt_id >= 0 && fork.alt_ev >= 0.03f);

                int b2_idx = 0, b2_last_node = -1;
                float b2_cur_ev = fork.alt2_ev;
                const bool b2_ok = (fork.fork2_step >= 0 && fork.fork2_step < p_len && fork.alt2_id >= 0 && fork.alt2_ev >= 0.03f);

                while (cnt < cap_m) {
                    int best_src = -1;  // 0=Primary, 1=Branch1, 2=Branch2
                    float best_v = -1.0f;
                    int cand_par = -1, cand_dp = 0;
                    int32_t cand_tk = -1;

                    // Candidate 0: next Primary token
                    while (p_idx < p_len && p_tok[p_idx] < 0) ++p_idx;
                    if (p_idx < p_len && p_node[p_idx - 1] >= 0 && (p_idx + 1) <= max_d) {
                        if (!has_child_tok(out_tk, out_pr, cnt, p_node[p_idx - 1], p_tok[p_idx])) {
                            best_src = 0; best_v = p_ev[p_idx];
                            cand_par = p_node[p_idx - 1]; cand_dp = p_idx + 1; cand_tk = p_tok[p_idx];
                        } else {
                            ++p_idx;
                            continue;
                        }
                    }

                    // Candidate 1: next Branch 1 token
                    if (b1_ok && b1_idx < 3) {
                        const int f1 = fork.fork_step;
                        const int par1 = (b1_idx == 0) ? ((f1 == 0) ? 0 : p_node[f1 - 1]) : b1_last_node;
                        const int dp1  = f1 + 1 + b1_idx;
                        const int32_t tk1 = (b1_idx == 0) ? fork.alt_id : fork.br1_tok[b1_idx - 1];
                        if (par1 >= 0 && tk1 >= 0 && dp1 <= max_d) {
                            if (has_child_tok(out_tk, out_pr, cnt, par1, tk1)) {
                                b1_idx = 3;
                                continue;
                            }
                            if (b1_cur_ev > best_v) {
                                best_src = 1; best_v = b1_cur_ev;
                                cand_par = par1; cand_dp = dp1; cand_tk = tk1;
                            }
                        }
                    }

                    // Candidate 2: next Branch 2 token
                    if (b2_ok && b2_idx < 2) {
                        const int f2 = fork.fork2_step;
                        const int par2 = (b2_idx == 0) ? ((f2 == 0) ? 0 : p_node[f2 - 1]) : b2_last_node;
                        const int dp2  = f2 + 1 + b2_idx;
                        const int32_t tk2 = (b2_idx == 0) ? fork.alt2_id : fork.br2_tok1;
                        if (par2 >= 0 && tk2 >= 0 && dp2 <= max_d) {
                            if (has_child_tok(out_tk, out_pr, cnt, par2, tk2)) {
                                b2_idx = 2;
                                continue;
                            }
                            if (b2_cur_ev > best_v) {
                                best_src = 2; best_v = b2_cur_ev;
                                cand_par = par2; cand_dp = dp2; cand_tk = tk2;
                            }
                        }
                    }

                    if (best_src < 0 || cand_tk < 0) break;
                    const int nid = cnt++;
                    out_tk[nid] = cand_tk;
                    out_pr[nid] = cand_par;
                    out_dp[nid] = cand_dp;
                    out_ev += best_v;
                    if (best_src == 0) {
                        p_node[p_idx++] = nid;
                    } else if (best_src == 1) {
                        b1_last_node = nid;
                        if (b1_idx < 2) b1_cur_ev *= std::clamp(fork.br1_conf[b1_idx], 0.0f, 1.0f);
                        ++b1_idx;
                    } else {
                        b2_last_node = nid;
                        if (b2_idx == 0) b2_cur_ev *= std::clamp(fork.br2_conf1, 0.0f, 1.0f);
                        ++b2_idx;
                    }
                }
                return cnt;
            };

            const int cap_lo = (max_d < 4) ? 4 : 8;
            int tk8[16]{}, pr8[16]{}, dp8[16]{};
            float ev8 = 1.0f;
            int m8 = pack_tree(std::min(cap_lo, df2.max_m_cap), tk8, pr8, dp8, ev8);
            if (m8 > 4 && m8 < 8) m8 = 4;  // keep M strictly in {4, 8, 12, 16} for 100% SYCL graph hits!
            M = m8;
            std::memcpy(tok_b, tk8, (size_t)M * sizeof(int));
            std::memcpy(parent_b, pr8, (size_t)M * sizeof(int));
            std::memcpy(depth_b, dp8, (size_t)M * sizeof(int));

            if (cap_lo == 8 && df2.max_m_cap >= 12 && max_d >= 5) {
                int tk12[16]{}, pr12[16]{}, dp12[16]{};
                float ev12 = 1.0f;
                const int m12 = pack_tree(12, tk12, pr12, dp12, ev12);
                if (m12 == 12) {
                    const float r8  = ev8  / (0.16f + InkSyDFlash2::rel_verify_cost_b70(m8, anchor_pos));
                    const float r12 = ev12 / (0.16f + InkSyDFlash2::rel_verify_cost_b70(12, anchor_pos));
                    if (r12 > r8 * 1.04f) {
                        M = 12;
                        std::memcpy(tok_b, tk12, 12 * sizeof(int));
                        std::memcpy(parent_b, pr12, 12 * sizeof(int));
                        std::memcpy(depth_b, dp12, 12 * sizeof(int));
                    }
                }
            }
        }

        if (M < 2) return 0;
        bool has_branch = false;
        for (int m = 1; m < M; ++m) {
            if (parent_b[m] != m - 1) { has_branch = true; break; }
        }
        if (!has_branch) {
            return run_linear_step();
        }

        InkSyTreeMeta tmeta{};
        tmeta.slot       = slot;
        tmeta.anchor_pos = anchor_pos;
        tmeta.M          = M;
        int slot_b[16], pos_b[16], argm[16];
        for (int m = 0; m < M; ++m) {
            slot_b[m] = slot;
            pos_b[m]  = anchor_pos + depth_b[m];
            const int a1 = parent_b[m];
            const int a2 = (a1 >= 0) ? parent_b[a1] : -1;
            const int a3 = (a2 >= 0) ? parent_b[a2] : -1;
            tmeta.anc1[m]  = (int8_t)a1;
            tmeta.anc2[m]  = (int8_t)a2;
            tmeta.anc3[m]  = (int8_t)a3;
            tmeta.depth[m] = (uint8_t)depth_b[m];
            for (int d = 0; d < 16; ++d) tmeta.anc_at_depth[m][d] = -1;
            uint16_t mask = 0u;
            int cur = m;
            while (cur >= 0) {
                mask |= (uint16_t)(1u << cur);
                tmeta.anc_at_depth[m][depth_b[cur]] = (int8_t)cur;
                cur = parent_b[cur];
            }
            tmeta.anc_mask[m] = mask;
        }

        if (!forward_batch(tok_b, slot_b, pos_b, M, nullptr, nullptr, 2, nullptr, argm, true,
                           nullptr, 0, nullptr, nullptr, nullptr, nullptr, &tmeta)) {
            return -1;
        }
        if (out_drafted) *out_drafted = M - 1;

        // 0-ULP Lossless Greedy Tree Walk on Host
        int win_nodes[16];
        int32_t win_in_toks[16];
        int win_pos[16];
        int win_slots[16];
        int cur = 0;
        int n_emit = 0;
        while (n_emit < max_emit) {
            const int32_t pred = argm[cur];
            win_nodes[n_emit]   = cur;
            win_in_toks[n_emit] = tok_b[cur];
            win_pos[n_emit]     = anchor_pos + n_emit;
            win_slots[n_emit]   = slot;
            out_emitted[n_emit] = pred;
            ++n_emit;
            if (n_emit >= max_emit) break;
            int next_node = -1;
            for (int ch = cur + 1; ch < M; ++ch) {
                if (parent_b[ch] == cur && tok_b[ch] == pred) {
                    next_node = ch;
                    break;
                }
            }
            if (next_node < 0) break;
            cur = next_node;
        }

        const int last_node = win_nodes[n_emit - 1];
        run_tree_commit(slot, anchor_pos, M, n_emit, last_node, win_nodes, win_slots, win_pos);
        df2.update_ctx_hi(win_slots, win_pos, n_emit);
        df2.record_pld_tokens_pos(slot, win_in_toks, win_pos, n_emit);
        df2.observe_spec_step(slot, anchor_tok, anchor_pos, was_pld, pld_first, pld_gen,
                              M - 1, n_emit);
        return n_emit;
    }

    // On-GPU top-128 candidate lossless stochastic speculative verify step (temperature > 0, Leviathan et al. 2023)!
    int dflash2_spec_step_sampled(int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
                                  float temperature, int top_k, float top_p, float min_p, uint64_t step_seed,
                                  int32_t* out_emitted, int* out_drafted) {
        if (!use_dflash2 || max_emit < 2 || anchor_pos <= 0 || anchor_pos + 18 >= max_ctx) return 0;
        int32_t draft[16]{};
        bool was_pld = false, pld_gen = false;
        int32_t pld_first = -1;
        const int max_d = std::min(15, max_emit - 1);
        const int nd = dflash2_draft(slot, anchor_tok, anchor_pos, max_d, draft, nullptr, &was_pld, &pld_first, &pld_gen);
        if (nd <= 0) return 0;

        snapshot_slot(slot);
        int tok_b[16], slot_b[16], pos_b[16];
        const int M = nd + 1;
        tok_b[0] = anchor_tok; slot_b[0] = slot; pos_b[0] = anchor_pos;
        for (int i = 0; i < nd; ++i) {
            tok_b[i + 1] = draft[i];
            slot_b[i + 1] = slot;
            pos_b[i + 1] = anchor_pos + 1 + i;
        }
        float cval[16 * 128]{};
        int32_t cidx[16 * 128]{};
        uint8_t cfin[16]{};
        if (!forward_batch(tok_b, slot_b, pos_b, M, nullptr, nullptr, 2, nullptr, nullptr, true,
                           nullptr, 0, cval, cidx, cfin)) {
            return -1;
        }
        for (int i = 0; i < M; ++i) {
            if (!cfin[i]) { rollback_slot(slot, anchor_pos); return 0; }
        }
        if (out_drafted) *out_drafted = nd;
        std::mt19937_64 rng(step_seed);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const int K = std::max(1, std::min(top_k, std::min(mod->man.c.vocab_unpadded, 128)));
        int n_emit = 0;
        for (int i = 0; i < M; ++i) {
            const float* tv = cval + i * 128;
            const int32_t* ti = cidx + i * 128;
            double p[128];
            const double mx = tv[0];
            double sum = 0.0;
            for (int j = 0; j < K; ++j) {
                p[j] = std::exp((tv[j] - mx) / (double)temperature);
                sum += p[j];
            }
            for (int j = 0; j < K; ++j) p[j] /= sum;
            int keep = K;
            if (min_p > 0.0f) {
                const double thr = (double)min_p * p[0];
                keep = 1;
                while (keep < K && p[keep] >= thr) ++keep;
            }
            if (top_p < 1.0f) {
                double cs = 0.0;
                int k2 = 0;
                while (k2 < keep) { cs += p[k2++]; if (cs >= (double)top_p) break; }
                keep = std::max(1, k2);
            }
            double z = 0.0;
            int dpos = -1;
            for (int j = 0; j < keep; ++j) {
                z += p[j];
                if (i < nd && ti[j] == draft[i]) dpos = j;
            }
            if (i < nd) {
                const double p_d = (dpos >= 0 && z > 0.0) ? (p[dpos] / z) : 0.0;
                if (dpos >= 0 && (keep == 1 || u01(rng) < p_d)) {
                    out_emitted[n_emit++] = draft[i];
                    continue;
                }
                const double z_rem = z - (dpos >= 0 ? p[dpos] : 0.0);
                int32_t pick = ti[0];
                if (z_rem > 0.0) {
                    const double r = u01(rng) * z_rem;
                    double cs = 0.0;
                    for (int j = 0; j < keep; ++j) {
                        if (j == dpos) continue;
                        pick = ti[j];
                        cs += p[j];
                        if (r <= cs) break;
                    }
                } else if (dpos >= 0) {
                    pick = draft[i];
                }
                out_emitted[n_emit++] = pick;
                break;
            } else {
                const double r = u01(rng) * z;
                double cs = 0.0;
                int32_t pick = ti[keep - 1];
                for (int j = 0; j < keep; ++j) { cs += p[j]; if (r <= cs) { pick = ti[j]; break; } }
                out_emitted[n_emit++] = pick;
            }
        }
        if (n_emit < M) {
            rollback_slot(slot, anchor_pos + n_emit);
        }
        return n_emit;
    }

    // Persistent 100% on-GPU DSpark Block-8 Recurrent Markov drafter!
    // Uses linearity: unembed(cur[s]) + unembed(corr) == unembed(cur[s] + corr) -> ONLY 7 unembed calls (vs 15)!
    int dspark_draft_block8(int slot, int anchor_tok, int anchor_pos, int out_drafts[7]) {
        if (!use_dspark || anchor_pos <= 0 || anchor_pos + 8 >= max_ctx) return 0;
        const auto& man = mod->man;
        const auto& c = man.c;
        const int D = c.hidden;
        const int V_un = c.vocab_unpadded;

        dzero(bd_state, 256 * 4);
        h2d_sync(bd_tok_chain, &anchor_tok, 4);

        k_dspark_init_block_sg16(man.get("model.llm.embed.weight"), tf32("model.llm.embed_norm.weight"),
                                 df32("dspark.mask_embed"), bd_cur, anchor_tok, c.vocab_padded);

        for (int il = 0; il < 3; ++il) {
            std::string lp = "dspark.layers." + std::to_string(il);
            d2d(bd_res, bd_cur, 8 * D * 4);
            k_rms_norm_sg16(bd_cur, df32(lp + ".input_layernorm.weight"), bd_h, D, 8);
            dispatch_linear(man.get_d(lp + ".self_attn.q_proj.weight"), bd_h, bd_q, 8);
            dispatch_linear(man.get_d(lp + ".self_attn.k_proj.weight"), bd_h, bd_k, 8);
            dispatch_linear(man.get_d(lp + ".self_attn.v_proj.weight"), bd_h, bd_v, 8);
            k_dspark_qk_norm_rope_sg16(bd_q, df32(lp + ".self_attn.q_norm.weight"), 24, anchor_pos, c.dspark_rope_theta);
            k_dspark_qk_norm_rope_sg16(bd_k, df32(lp + ".self_attn.k_norm.weight"), 8, anchor_pos, c.dspark_rope_theta);
            k_dspark_block_attn_sg16(bd_q, bd_k, bd_v, dsp_ctx_k[il], dsp_ctx_v[il], bd_ao,
                                     slot, anchor_pos, c.dspark_is_swa[il], c.dspark_swa_win, max_ctx);
            dispatch_linear(man.get_d(lp + ".self_attn.o_proj.weight"), bd_ao, bd_proj, 8);
            k_add_sg16(bd_res, bd_proj, bd_cur, 8 * D);

            d2d(bd_res, bd_cur, 8 * D * 4);
            k_rms_norm_sg16(bd_cur, df32(lp + ".post_attention_layernorm.weight"), bd_h, D, 8);
            dispatch_linear(man.get_d(lp + ".mlp.gate_proj.weight"), bd_h, bd_mg, 8);
            dispatch_linear(man.get_d(lp + ".mlp.up_proj.weight"), bd_h, bd_mu, 8);
            k_dspark_swiglu_sg16(bd_mg, bd_mu, bd_mh, 8 * c.dspark_inter);
            dispatch_linear(man.get_d(lp + ".mlp.down_proj.weight"), bd_mh, bd_proj, 8);
            k_add_sg16(bd_res, bd_proj, bd_cur, 8 * D);
        }

        k_rms_norm_sg16(bd_cur, df32("dspark.norm.weight"), bd_cur, D, 8);

        const float* ctx_vec = dsp_frnn_slot + (size_t)slot * D;
        const auto& mw1 = man.get_d("dspark.markov_head.markov_w1.weight");
        const auto& rnn_w = man.get_d("dspark.markov_head.rnn_proj.weight");
        const float* rnn_b = df32("dspark.markov_head.rnn_proj.bias");
        const auto& ho_w = man.get_d("dspark.markov_head.hidden_out.weight");
        const float* ho_b = df32("dspark.markov_head.hidden_out.bias");
        const auto& unemb = man.get("model.llm.unembed.weight");

        for (int s = 1; s < 8; ++s) {
            k_dspark_markov_joint_sg16(bd_state, mw1, bd_cur, ctx_vec, bd_tok_chain, bd_joint, s, c.vocab_padded);
            dispatch_linear(rnn_w, bd_joint, bd_rproj, 1);
            k_dspark_markov_rnn_update_sg16(bd_rproj, rnn_b, bd_state, bd_latent);
            dispatch_linear(ho_w, bd_latent, bd_corr, 1);
            k_dspark_add_bias_sg16(bd_corr, ho_b, D);
            // Linearity fusion: unembed(cur[s] + corr) == base_logits[s] + bias_logits!
            k_add_sg16(bd_cur + (size_t)s * D, bd_corr, bd_comb, D);
            dispatch_linear(unemb, bd_comb, bd_logits, 1, V_un);
            // Argmax directly on un-softcapped logits (softcap(30*tanh(x/30)) is strictly monotonic!)
            k_argmax_rows_sg16(bd_logits, bd_tok_chain + s, V_un, 1);
        }

        int chain[8]{};
        d2h(chain, bd_tok_chain, sizeof(chain));
        wait();
        for (int i = 0; i < 7; ++i) out_drafts[i] = chain[i + 1];
        return 7;
    }
};

}  // namespace ink_sycl
