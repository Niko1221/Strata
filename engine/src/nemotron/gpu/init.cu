// gpu: construction, init, batch buffers and resize

#include "internal.hpp"
#include "cpu_lane.hpp"
#include "feature_map.cuh"
namespace nf = strata::nemotron::nemo_features;

namespace strata::nemotron {

// ---------------------------------------------------------------- GpuForward
GpuForward::GpuForward() = default;
GpuForward::~GpuForward() {
    if (impl_) {
        Impl& I = *impl_;
        if (I.d_qh) cudaFree(I.d_qh);
        if (I.d_kpack) cudaFree(I.d_kpack);
        if (I.d_vpack) cudaFree(I.d_vpack);
        if (I.d_kpool) cudaFree(I.d_kpool);
        if (I.d_blist) cudaFree(I.d_blist);
        if (I.d_kc) cudaFree(I.d_kc);
        if (I.d_vc) cudaFree(I.d_vc);
        if (I.d_kc8) cudaFree(I.d_kc8);
        if (I.d_vc8) cudaFree(I.d_vc8);
        if (I.d_ksc) cudaFree(I.d_ksc);
        if (I.d_vsc) cudaFree(I.d_vsc);
        if (I.h_cache) cudaFreeHost(I.h_cache);
        for (auto& ev : I.hc_ev) if (ev) cudaEventDestroy(ev);
        for (int* p : {I.idx_pin, I.list_pin, I.old_pin, I.inv_pin}) if (p) cudaFreeHost(p);
        if (I.route_pack_pin) cudaFreeHost(I.route_pack_pin);
        if (I.st_route) cudaStreamDestroy(I.st_route);
        if (I.route_ev) cudaEventDestroy(I.route_ev);
        if (I.route_d2h) cudaEventDestroy(I.route_d2h);
        {
            std::lock_guard<std::mutex> lk(I.copy_mu);
            I.copy_stop = true;
        }
        I.copy_cv.notify_all();
        for (int w = 0; w < Impl::kCopyWorkers; ++w) if (I.copy_workers[w].joinable()) I.copy_workers[w].join();
        for (auto& ev : I.slot_ev) if (ev) cudaEventDestroy(ev);
        if (I.slots_free_ev) cudaEventDestroy(I.slots_free_ev);
        if (I.st_copy) cudaStreamDestroy(I.st_copy);
        if (I.d_slots) cudaFree(I.d_slots);
        if (I.d_scores) cudaFree(I.d_scores);
        if (I.d_dec_acc) cudaFree(I.d_dec_acc);
        if (I.d_dec_m) cudaFree(I.d_dec_m);
        if (I.d_dec_l) cudaFree(I.d_dec_l);
        if (I.d_moe_out) cudaFree(I.d_moe_out);
        if (I.d_x) cudaFree(I.d_x);
        if (I.d_xq) cudaFree(I.d_xq);
        if (I.d_xq2) cudaFree(I.d_xq2);
        if (I.d_y) cudaFree(I.d_y);
        if (I.d_ff) cudaFree(I.d_ff);
        if (I.d_q) cudaFree(I.d_q);
        if (I.d_k) cudaFree(I.d_k);
        if (I.d_v) cudaFree(I.d_v);
        for (auto& e : I.prof_ev) if (e) cudaEventDestroy(e);
        if (I.d_attn) cudaFree(I.d_attn);
        if (I.d_proj) cudaFree(I.d_proj);
        if (I.d_xbc) cudaFree(I.d_xbc);
        if (I.d_yraw) cudaFree(I.d_yraw);
        if (I.d_ynorm) cudaFree(I.d_ynorm);
        if (I.d_conv_st) cudaFree(I.d_conv_st);
        if (I.d_ssm_st) cudaFree(I.d_ssm_st);
        for (auto& S : I.reuse_slots) {
            if (S.d_conv) cudaFree(S.d_conv);
            if (S.d_ssm) cudaFree(S.d_ssm);
        }
        if (I.d_xn) cudaFree(I.d_xn);
        if (I.d_outnorm) cudaFree(I.d_outnorm);
        if (I.d_router) cudaFree(I.d_router);
        if (I.d_idx) cudaFree(I.d_idx);
        if (I.d_w) cudaFree(I.d_w);
        if (I.d_route) cudaFree(I.d_route);
        if (I.d_xb) cudaFree(I.d_xb);
        if (I.d_xnb) cudaFree(I.d_xnb);
        if (I.d_xqb) cudaFree(I.d_xqb);
        if (I.d_xq2b) cudaFree(I.d_xq2b);
        if (I.d_projb) cudaFree(I.d_projb);
        if (I.d_ynormb) cudaFree(I.d_ynormb);
        if (I.d_xbcm) cudaFree(I.d_xbcm);
        if (I.d_gxq) cudaFree(I.d_gxq);
        if (I.d_gxq2) cudaFree(I.d_gxq2);
        if (I.d_gff) cudaFree(I.d_gff);
        if (I.d_ge) cudaFree(I.d_ge);
        if (I.d_route3) cudaFree(I.d_route3);   // STAGE-V2: the three members are views into it, free the base only
        else {
            if (I.d_list_tok) cudaFree(I.d_list_tok);
            if (I.d_old_pos) cudaFree(I.d_old_pos);
            if (I.d_inv_pair) cudaFree(I.d_inv_pair);
        }
        if (I.d_yb) cudaFree(I.d_yb);
        if (I.d_qb) cudaFree(I.d_qb);
        if (I.d_kb) cudaFree(I.d_kb);
        if (I.d_vb) cudaFree(I.d_vb);
        if (I.d_attnb) cudaFree(I.d_attnb);
        if (I.d_routerb) cudaFree(I.d_routerb);
        if (I.d_wb) cudaFree(I.d_wb);
        if (I.d_idxb) cudaFree(I.d_idxb);
        if (I.d_ffb) cudaFree(I.d_ffb);
        if (I.d_moesb) cudaFree(I.d_moesb);
        for (auto& L : I.layers) {
            if (L.cw) cudaFree(L.cw);
            if (L.cb) cudaFree(L.cb);
            if (L.dt_b) cudaFree(L.dt_b);
            if (L.A) cudaFree(L.A);
            if (L.D) cudaFree(L.D);
            if (L.nw) cudaFree(L.nw);
            if (L.norm) cudaFree(L.norm);
            if (L.gate) cudaFree(L.gate);
            if (L.gbias) cudaFree(L.gbias);
        }
        if (I.st) cudaStreamDestroy(I.st);
        delete impl_;
        impl_ = nullptr;
    }
}

// Re-allocates the batch buffers for a new cap and re-budgets the expert slots from the free VRAM: a small cap
// after the prefill (the per-token decode does not touch the batch buffers) leaves ~3 GB more for the slots.
void GpuForward::Impl::batch_set(int nb_new) {
    if (nb_new <= 0) return;
    if (nb_new == batch_cap && d_xb != nullptr) return;
    try {
        sync();
        auto fv = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fv(d_xb); fv(d_xnb); fv(d_xqb); fv(d_xq2b); fv(d_projb); fv(d_ynormb); fv(d_xbcm);
        fv(d_gxq); fv(d_gxq2); fv(d_gff); fv(d_ge);
        if (d_route3) {   // STAGE-V2: free the packed base, the three members are views into it
            cudaFree(d_route3);
            d_route3 = nullptr;
            d_list_tok = d_old_pos = d_inv_pair = nullptr;
        } else {
            fv(d_list_tok); fv(d_old_pos); fv(d_inv_pair);
        }
        fv(d_yb); fv(d_qb); fv(d_kb); fv(d_vb); fv(d_attnb); fv(d_routerb); fv(d_wb); fv(d_idxb); fv(d_ffb); fv(d_moesb);
        fv(d_qh);
        // the TC attention pack buffers (kv_max * max_ctx * head_dim halfs each, ~252 MiB at the 200k window) are
        // only used by the batched prefill: a decode-sized cap frees them for the expert slots (before the budget)
        if (nb_new < 256) {
            fv(d_kpack);
            fv(d_vpack);
            fv(d_kpool);
            fv(d_blist);
        } else if (!d_kpack) {
            int64_t kv_max = 1;
            for (size_t k2 = 0; k2 < g->kv_heads.size(); ++k2)
                if ((int64_t)g->kv_heads[k2] > kv_max) kv_max = (int64_t)g->kv_heads[k2];
            cu(cudaMalloc((void**)&d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->value_len * sizeof(__half)), "d_vpack");
        }
        // keep the expert slots warm across the resize: the old pool still holds the experts the previous
        // phase loaded (the last prefill band's hot set), so the loaded slots are carried over into the new
        // pool instead of being dropped; the old pool dies only after the new one holds the kept slots
        const int64_t old_n = d_slots ? n_slots : 0;
        const int64_t old_loaded = d_slots ? n_loaded : 0;
        if (d_slots) cu(cudaStreamSynchronize(st_copy), "st_copy sync");   // no upload may still target the old pool
        for (auto& ev : slot_ev) if (ev) cudaEventDestroy(ev);
        slot_ev.clear();
        const int nb = nb_new;
        const int64_t e = (int64_t)g->n_embd;
        const int64_t max_in = std::max<int64_t>({e, (int64_t)g->ssm_inner, (int64_t)g->n_head * (int64_t)g->key_len,
                                                  (int64_t)g->shared_ff});
        cu(cudaMalloc((void**)&d_qh, (size_t)nb * (size_t)g->n_head * (size_t)g->key_len * sizeof(__half)), "d_qh");
        const size_t qe = (size_t)nb * (size_t)(max_in / 32) * 36;
        cu(cudaMalloc((void**)&d_xb, (size_t)nb * (size_t)e * sizeof(float)), "d_xb");
        cu(cudaMalloc((void**)&d_xnb, (size_t)nb * (size_t)e * sizeof(float)), "d_xnb");
        cu(cudaMalloc((void**)&d_xqb, qe), "d_xqb");
        cu(cudaMalloc((void**)&d_xq2b, qe), "d_xq2b");
        cu(cudaMalloc((void**)&d_projb, (size_t)nb * (size_t)(2 * g->ssm_inner + 2 * g->ssm_group * g->ssm_state + g->ssm_dt_rank) * sizeof(float)), "d_projb");
        cu(cudaMalloc((void**)&d_ynormb, (size_t)nb * (size_t)g->ssm_inner * sizeof(float)), "d_ynormb");
        cu(cudaMalloc((void**)&d_xbcm, (size_t)nb * (size_t)(g->ssm_inner + 2 * g->ssm_group * g->ssm_state) * sizeof(float)), "d_xbcm");
        const size_t pairs = (size_t)nb * (size_t)g->n_expert_used;
        const size_t colq = (size_t)(g->n_embd / 32) * 36;
        const size_t colq2 = (size_t)(g->expert_ff / 32) * 36;
        cu(cudaMalloc((void**)&d_gxq, pairs * colq), "d_gxq");
        cu(cudaMalloc((void**)&d_gxq2, pairs * colq2), "d_gxq2");
        cu(cudaMalloc((void**)&d_gff, pairs * (size_t)g->expert_ff * sizeof(float)), "d_gff");
        // NEMO-STAGE: non-blocking arm/commit staging plus one packed H2D; off keeps the blocking path
        nf::report_staging_v2(stage_v2_on());
        cu(cudaMalloc((void**)&d_ge, pairs * (size_t)g->n_embd * sizeof(float)), "d_ge");
        if (stage_v2_on()) {
            cu(cudaMalloc((void**)&d_route3, pairs * 3 * sizeof(int)), "d_route3");
            d_list_tok = d_route3;
            d_old_pos = d_route3 + pairs;
            d_inv_pair = d_route3 + 2 * pairs;
        } else {
            cu(cudaMalloc((void**)&d_list_tok, pairs * sizeof(int)), "d_list_tok");
            cu(cudaMalloc((void**)&d_old_pos, pairs * sizeof(int)), "d_old_pos");
            cu(cudaMalloc((void**)&d_inv_pair, pairs * sizeof(int)), "d_inv_pair");
        }
        idx_host_b.assign(pairs, 0);
        list_tok.assign(pairs, 0);
        old_pos.assign(pairs, 0);
        inv_pair.assign(pairs, 0);
        route_pins((int64_t)pairs);
        cu(cudaMalloc((void**)&d_yb, (size_t)nb * (size_t)e * sizeof(float)), "d_yb");
        cu(cudaMalloc((void**)&d_qb, (size_t)nb * (size_t)(g->n_head * g->key_len) * sizeof(float)), "d_qb");
        cu(cudaMalloc((void**)&d_kb, (size_t)nb * (size_t)kv_dim * sizeof(float)), "d_kb");
        cu(cudaMalloc((void**)&d_vb, (size_t)nb * (size_t)kv_dim * sizeof(float)), "d_vb");
        cu(cudaMalloc((void**)&d_attnb, (size_t)nb * (size_t)(g->n_head * g->value_len) * sizeof(float)), "d_attnb");
        cu(cudaMalloc((void**)&d_routerb, (size_t)nb * (size_t)g->n_expert * sizeof(float)), "d_routerb");
        cu(cudaMalloc((void**)&d_wb, (size_t)nb * (size_t)g->n_expert_used * sizeof(float)), "d_wb");
        cu(cudaMalloc((void**)&d_idxb, (size_t)nb * (size_t)g->n_expert_used * sizeof(int)), "d_idxb");
        cu(cudaMalloc((void**)&d_ffb, (size_t)nb * (size_t)std::max(g->expert_ff, g->shared_ff) * sizeof(float)), "d_ffb");
        cu(cudaMalloc((void**)&d_moesb, (size_t)nb * (size_t)e * sizeof(float)), "d_moesb");
        idx_host_b.assign((size_t)nb * (size_t)g->n_expert_used, 0);
        route_pins((int64_t)((size_t)nb * (size_t)g->n_expert_used));
        size_t free_b = 0, total_b = 0;
        cu(cudaMemGetInfo(&free_b, &total_b), "mem info");
        const size_t reserve = (size_t)(64ull << 20);
        // the old slot pool is still allocated here: its bytes count toward the budget the new pool gets
        const size_t old_bytes = (size_t)old_n * (size_t)slot_bytes;
        const size_t free_if_freed = free_b + old_bytes;
        const size_t budget = free_if_freed > reserve ? (size_t)(vfrac * (double)(free_if_freed - reserve)) : 0;
        n_slots = slot_bytes ? (int64_t)(budget / (size_t)slot_bytes) : 0;
        slot_ev.resize((size_t)n_slots);
        for (size_t k = 0; k < slot_ev.size(); ++k) cu(cudaEventCreateWithFlags(&slot_ev[k], cudaEventDisableTiming), "slot ev");
        {
            const int64_t keep_n = n_slots < old_loaded ? n_slots : old_loaded;   // loaded slots that survive
            const size_t keep_bytes = (size_t)keep_n * (size_t)slot_bytes;
            const size_t new_bytes = (size_t)n_slots * (size_t)slot_bytes;
            uint8_t* new_slots = nullptr;
            bool kept = false;
            if (keep_n > 0 && free_b >= new_bytes + reserve) {
                // both pools fit at once: allocate the new one next to the old and copy D2D
                cu(cudaMalloc((void**)&new_slots, new_bytes), "d_slots");
                cu(cudaMemcpy(new_slots, d_slots, keep_bytes, cudaMemcpyDeviceToDevice), "slots carry");
                kept = true;
            } else if (keep_n > 0) {
                // the grown pool does not fit next to the old one: stage the kept slots in pinned host memory
                uint8_t* stage = nullptr;
                if (cudaHostAlloc((void**)&stage, keep_bytes, cudaHostAllocDefault) == cudaSuccess) {
                    cu(cudaMemcpy(stage, d_slots, keep_bytes, cudaMemcpyDeviceToHost), "slots carry d2h");
                    cudaFree(d_slots);
                    d_slots = nullptr;
                    cu(cudaMalloc((void**)&new_slots, new_bytes), "d_slots");
                    cu(cudaMemcpy(new_slots, stage, keep_bytes, cudaMemcpyHostToDevice), "slots carry h2d");
                    cudaFreeHost(stage);
                    kept = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (!kept && d_slots) { cudaFree(d_slots); d_slots = nullptr; }
            if (!kept && new_bytes > 0) cu(cudaMalloc((void**)&new_slots, new_bytes), "d_slots");
            if (d_slots && d_slots != new_slots) cudaFree(d_slots);
            d_slots = new_slots;
            slots_bytes = new_bytes;
            if (kept) {
                // the kept slots keep their indices (0..keep_n-1) in the new pool; later ones leave the map
                for (auto it = slot_map.begin(); it != slot_map.end();) {
                    if (it->second >= keep_n) it = slot_map.erase(it); else ++it;
                }
                slot_key.resize((size_t)n_slots, -1);
                slot_stamp.resize((size_t)n_slots, 0);
                slot_epochs.resize((size_t)n_slots, 0);
                n_loaded = keep_n;
            } else {
                slot_map.clear();
                n_loaded = 0;
                slot_key.assign((size_t)n_slots, -1);
                slot_stamp.assign((size_t)n_slots, 0);
                slot_epochs.assign((size_t)n_slots, 0);
                tick = 0;
            }
        }
        batch_cap = nb_new;
        if (std::getenv("STRATA_NEMOTRON_MEM_PROF") != nullptr) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "nemotron gpu batch_set(%d): slots %lld x %.2f MiB = %.1f MiB; dense %.1f MiB, kv %.1f MiB; free %zu MiB of %zu MiB\n",
                         nb_new, (long long)n_slots, (double)slot_bytes / 1048576.0, (double)slots_bytes / 1048576.0,
                         (double)dense_bytes / 1048576.0, (double)kv_bytes / 1048576.0, fb >> 20, tb >> 20);
        }
        // the old batch buffers are gone: the last trunk hidden state survives in x_ (host copy, filled by
        // step_many); put it back on the device so nextn_draft can read it right after a resize
        if (has_nextn && !x_.empty()) {
            cu(cudaMemcpyAsync(d_x, x_.data(), (size_t)g->n_embd * sizeof(float), cudaMemcpyHostToDevice, st), "restore hidden");
            d_hidden_last = d_x;
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "nemotron gpu batch_set(%d): %s\n", nb_new, ex.what());
        throw;
    }
}

bool GpuForward::init(const Geometry& g, const Weights& w, int64_t max_ctx, double vram_fraction, std::string& err) {
    try {
        if (impl_) { delete impl_; impl_ = nullptr; }
        impl_ = new Impl();
        if (batch_cap_ > 0) impl_->batch_cap = std::min(Impl::kMaxBatch, std::max(1, batch_cap_));
    Impl& I = *impl_;
        const bool mem_prof = std::getenv("STRATA_NEMOTRON_MEM_PROF") != nullptr;
        auto mp = [&](const char* tag) {
            if (!mem_prof) return;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "nemotron gpu mem[%s]: free %zu MiB of %zu MiB, dense %.1f MiB\n", tag, fb >> 20, tb >> 20,
                         (double)I.dense_bytes / 1048576.0);
        };
        mp("start");
        I.g = &g;
        I.w = &w;
        I.f = w.file;
        I.max_ctx = max_ctx;
        I.n_seqs = 1;
        if (const char* ns = std::getenv("STRATA_NEMOTRON_SEQS")) {
            const int v = std::atoi(ns);
            if (v >= 1 && v <= 8) I.n_seqs = v;
        }
        I.seq_pos.assign((size_t)I.n_seqs, 0);
        cu(cudaStreamCreate(&I.st), "stream create");

        const int64_t e = (int64_t)g.n_embd;
        I.embed_cpu = matrix_of(*w.file, *w.token_embd);
        I.head = I.upload_mat(*w.output);

        // verify uniform kv heads and supported types
        int64_t kvh0 = -1;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            if (lw.is_attn) {
                if (kvh0 < 0) kvh0 = (int64_t)g.kv_heads[(size_t)il];
                if ((int64_t)g.kv_heads[(size_t)il] != kvh0) { err = "nemotron gpu: per-layer kv heads differ"; return false; }
            }
        }
        I.kv_dim = kvh0 * (int64_t)g.key_len;
        I.kv_stride = max_ctx * I.kv_dim;

        if (const char* pm = std::getenv("STRATA_NEMOTRON_PIN_MMAP")) I.pin_mmap = std::atoi(pm) != 0;
        // n_trunk trunk layers plus the nextn (MTP) block as layers[n_trunk] when the model carries one
        I.layers.resize((size_t)g.n_trunk + (w.has_nextn ? 1u : 0u));
        int mamba_slot = 0, attn_slot = 0;
        const int64_t ff = (int64_t)g.expert_ff;
        size_t slot_bytes = 0;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            Impl::Layer& L = I.layers[(size_t)il];
            L.norm = I.upload_f32(*lw.attn_norm);
            if (lw.is_mamba) {
                L.mamba_slot = mamba_slot++;
                L.ssm_in = I.upload_mat(*lw.ssm_in);
                L.ssm_out = I.upload_mat(*lw.ssm_out);
                L.cw = I.upload_f32(*lw.ssm_conv1d);
                L.cb = I.upload_f32(*lw.ssm_conv1d_b);
                L.dt_b = I.upload_f32(*lw.ssm_dt_b);
                L.A = I.upload_f32(*lw.ssm_a);
                L.D = I.upload_f32(*lw.ssm_d);
                L.nw = I.upload_f32(*lw.ssm_norm);
                if (!strata::kernels::native_mmvq_supported(L.ssm_in.type) ||
                    !strata::kernels::native_mmvq_supported(L.ssm_out.type)) {
                    err = "nemotron gpu: unsupported quant type in mamba layer " + std::to_string(il);
                    return false;
                }
            } else if (lw.is_attn) {
                L.attn_slot = attn_slot++;
                L.aq = I.upload_mat(*lw.attn_q);
                L.ak = I.upload_mat(*lw.attn_k);
                L.av = I.upload_mat(*lw.attn_v);
                L.ao = I.upload_mat(*lw.attn_output);
                if (!strata::kernels::native_mmvq_supported(L.aq.type) || !strata::kernels::native_mmvq_supported(L.ak.type) ||
                    !strata::kernels::native_mmvq_supported(L.av.type) || !strata::kernels::native_mmvq_supported(L.ao.type)) {
                    err = "nemotron gpu: unsupported quant type in attention layer " + std::to_string(il);
                    return false;
                }
            } else {
                I.moe_il.push_back((int) il);
                L.gate = I.upload_f32(*lw.ffn_gate_inp);
                L.gbias = I.upload_f32(*lw.exp_probs_b);
                L.up_shexp = I.upload_mat(*lw.ffn_up_shexp);
                L.down_shexp = I.upload_mat(*lw.ffn_down_shexp);
                L.expert_pinned = I.try_pin(*lw.ffn_up_exps) && I.try_pin(*lw.ffn_down_exps);
                if (L.expert_pinned) ++I.pinned_moe_layers;
                if (slot_bytes == 0) {
                    slot_bytes = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                 (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                } else {
                    const size_t sb = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                      (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                    if (sb != slot_bytes) { err = "nemotron gpu: mixed expert slot sizes are not supported"; return false; }
                }
                if (!strata::kernels::native_mmvq_supported(L.up_shexp.type) ||
                    !strata::kernels::native_mmvq_supported(L.down_shexp.type)) {
                    err = "nemotron gpu: unsupported quant type in moe layer " + std::to_string(il);
                    return false;
                }
            }
        }
        I.slot_bytes = (int64_t)slot_bytes;
        I.mamba_slots = mamba_slot;
        I.vfrac = vram_fraction;

        // nextn (MTP) block: the entry at n_trunk (attention half + MoE half + the nextn.* head tensors).
        // Its attention keeps no KV slot: the draft attends to a single token (its own), through the same
        // one-position fp16 KV path the trunk decode uses.  The nextn experts share the trunk slot pool.
        if (w.has_nextn) {
            const LayerWeights& lw = w.layers[(size_t)g.n_trunk];
            Impl::Layer& L = I.layers[(size_t)g.n_trunk];
            L.norm = I.upload_f32(*lw.attn_norm);
            if (lw.is_attn) {
                L.aq = I.upload_mat(*lw.attn_q);
                L.ak = I.upload_mat(*lw.attn_k);
                L.av = I.upload_mat(*lw.attn_v);
                L.ao = I.upload_mat(*lw.attn_output);
                if (!strata::kernels::native_mmvq_supported(L.aq.type) || !strata::kernels::native_mmvq_supported(L.ak.type) ||
                    !strata::kernels::native_mmvq_supported(L.av.type) || !strata::kernels::native_mmvq_supported(L.ao.type)) {
                    err = "nemotron gpu: unsupported quant type in the nextn attention";
                    return false;
                }
            }
            if (lw.is_moe) {
                L.gate = I.upload_f32_any(*lw.ffn_gate_inp);   // BF16 in some packs, F32 in others
                L.gbias = I.upload_f32(*lw.exp_probs_b);
                L.up_shexp = I.upload_mat(*lw.ffn_up_shexp);
                L.down_shexp = I.upload_mat(*lw.ffn_down_shexp);
                if (!strata::kernels::native_mmvq_supported(L.up_shexp.type) ||
                    !strata::kernels::native_mmvq_supported(L.down_shexp.type)) {
                    err = "nemotron gpu: unsupported quant type in the nextn MoE half";
                    return false;
                }
                // the nextn experts are staged through the trunk slot pool: the slot size must match
                const size_t sb = (size_t)g.expert_ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                  (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, (int64_t)g.expert_ff);
                if (slot_bytes != 0 && sb != slot_bytes) {
                    err = "nemotron gpu: the nextn expert slot size differs from the trunk experts";
                    return false;
                }
            }
            L.post_norm = I.upload_f32(*lw.post_attn_norm);
            L.nextn_eh_proj = I.upload_mat(*lw.nextn_eh_proj);
            L.nextn_enorm = I.upload_f32(*lw.nextn_enorm);
            L.nextn_hnorm = I.upload_f32(*lw.nextn_hnorm);
            L.nextn_shared_norm = I.upload_f32(*lw.nextn_shared_head_norm);
            if (!strata::kernels::native_mmvq_supported(L.nextn_eh_proj.type)) {
                err = "nemotron gpu: unsupported quant type in nextn.eh_proj";
                return false;
            }
            I.has_nextn = true;
        }

        mp("dense");
        {
            // pinned-RAM expert cache (second tier, see stage.cu): STRATA_NEMO_HCACHE_MB MiB of whole expert blobs
            // (default 6144; 12288 on the 32 GiB host with the 17 GiB model swapped, 6144 measured without swapping);
            // halved until the pinned allocation succeeds, so a small host still starts
            int64_t hc_mb = 6144;
            if (const char* hce = std::getenv("STRATA_NEMO_HCACHE_MB")) hc_mb = std::atoll(hce);
            const int64_t hc_want = hc_mb;   // the pin below halves this until cudaHostAlloc succeeds
            int64_t hc_n = 0;
            uint8_t* h_cache = nullptr;
            while (hc_mb >= 64 && slot_bytes > 0) {
                hc_n = (int64_t)(((uint64_t)hc_mb << 20) / (uint64_t)slot_bytes);
                if (hc_n < 1) hc_n = 1;
                if (cudaHostAlloc((void**)&h_cache, (size_t)hc_n * slot_bytes, cudaHostAllocDefault) == cudaSuccess) break;
                (void)cudaGetLastError();
                h_cache = nullptr;
                hc_mb /= 2;
            }
            if (h_cache == nullptr) { err = "nemotron gpu: the pinned expert cache could not be allocated"; return false; }
            I.h_cache = h_cache;
            I.hc_n = hc_n;
            I.hc_key.assign((size_t)hc_n, -1);
            I.hc_stamp.assign((size_t)hc_n, 0);
            I.hc_used.assign((size_t)hc_n, 0);
            I.hc_busy.assign((size_t)hc_n, 0);
            I.hc_ev.resize((size_t)hc_n);
            for (int64_t k = 0; k < hc_n; ++k) cu(cudaEventCreateWithFlags(&I.hc_ev[(size_t)k], cudaEventDisableTiming), "hc_ev");
            std::fprintf(stderr, "nemotron gpu: pinned expert cache: %lld slots x %.2f MiB = %.2f GiB (STRATA_NEMO_HCACHE_MB=%lld)\n",
                         (long long)hc_n, (double)slot_bytes / 1048576.0,
                         (double)((double)hc_n * (double)slot_bytes) / 1073741824.0, (long long)hc_mb);
            {
                // NEMO-HCACHE: the pin halves the request until cudaHostAlloc succeeds, so a short cache is degraded, not off
                nf::report_pinned_expert_cache((long long) hc_mb, (long long) hc_want, (long long) hc_n);
            }
        }

        // scratch
        const int64_t max_in = std::max<int64_t>({e, (int64_t)g.ssm_inner, (int64_t)g.n_head * (int64_t)g.key_len,
                                                  (int64_t)g.shared_ff});
        cu(cudaMalloc((void**)&I.d_x, (size_t)max_in * sizeof(float)), "d_x");
        cu(cudaMalloc((void**)&I.d_xq, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq");
        cu(cudaMalloc((void**)&I.d_xq2, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq2");
        cu(cudaMalloc((void**)&I.d_y, (size_t)g.n_vocab * sizeof(float)), "d_y");
        cu(cudaMalloc((void**)&I.d_ff, (size_t)std::max(g.expert_ff, g.shared_ff) * sizeof(float)), "d_ff");
        cu(cudaMalloc((void**)&I.d_q, (size_t)(g.n_head * g.key_len) * sizeof(float)), "d_q");
        cu(cudaMalloc((void**)&I.d_k, (size_t)I.kv_dim * sizeof(float)), "d_k");
        cu(cudaMalloc((void**)&I.d_v, (size_t)I.kv_dim * sizeof(float)), "d_v");
        cu(cudaMalloc((void**)&I.d_attn, (size_t)(g.n_head * g.value_len) * sizeof(float)), "d_attn");
        cu(cudaMalloc((void**)&I.d_scores, (size_t)g.n_head * (size_t)max_ctx * sizeof(float)), "d_scores");
        cu(cudaMalloc((void**)&I.d_moe_out, (size_t)(g.n_expert_used + 1) * (size_t)e * sizeof(float)), "d_moe_out");
        cu(cudaMalloc((void**)&I.d_proj, (size_t)(2 * g.ssm_inner + 2 * g.ssm_group * g.ssm_state + g.ssm_dt_rank) * sizeof(float)), "d_proj");
        cu(cudaMalloc((void**)&I.d_xbc, (size_t)(g.ssm_inner + 2 * g.ssm_group * g.ssm_state) * sizeof(float)), "d_xbc");
        cu(cudaMalloc((void**)&I.d_yraw, (size_t)g.ssm_inner * sizeof(float)), "d_yraw");
        cu(cudaMalloc((void**)&I.d_ynorm, (size_t)g.ssm_inner * sizeof(float)), "d_ynorm");
        cu(cudaMalloc((void**)&I.d_xn, (size_t)e * sizeof(float)), "d_xn");
        cu(cudaMalloc((void**)&I.d_router, (size_t)g.n_expert * sizeof(float)), "d_router");
        cu(cudaMalloc((void**)&I.d_idx, (size_t)g.n_expert_used * sizeof(int)), "d_idx");
        cu(cudaMalloc((void**)&I.d_w, (size_t)g.n_expert_used * sizeof(float)), "d_w");
        if (dynk_on()) {   // the routing packet of the dynamic-k decode path: k_eff + ids + weights + the kept mass
            cu(cudaMalloc((void**)&I.d_route, ((size_t)g.n_expert_used * 2 + 2) * sizeof(int)), "d_route");
            I.route_host.assign((size_t)g.n_expert_used * 2 + 2, 0);
        }
        I.d_outnorm = I.upload_f32(*w.output_norm);
        if (w.has_nextn) {
            // nextn draft scratch (see internal.hpp): the embedding row, the normalized inputs and their join,
            // two q8_1 quant buffers, the self-attention one-token fp16 KV rows and the v/ao buffers
            const size_t e_sz = (size_t)e * sizeof(float);
            const int64_t q8_w = std::max<int64_t>({(int64_t)(2 * e), e, I.kv_dim, (int64_t)g.n_head * (int64_t)g.value_len});
            cu(cudaMalloc((void**)&I.d_n_e, e_sz), "d_n_e");
            cu(cudaMalloc((void**)&I.d_n_e2, e_sz), "d_n_e2");
            cu(cudaMalloc((void**)&I.d_n_h, e_sz), "d_n_h");
            cu(cudaMalloc((void**)&I.d_n_join, 2 * e_sz), "d_n_join");
            cu(cudaMalloc((void**)&I.d_n_s, e_sz), "d_n_s");
            cu(cudaMalloc((void**)&I.d_n_cur, e_sz), "d_n_cur");
            cu(cudaMalloc((void**)&I.d_n_v, (size_t)I.kv_dim * sizeof(float)), "d_n_v");
            cu(cudaMalloc((void**)&I.d_n_ao, e_sz), "d_n_ao");
            cu(cudaMalloc((void**)&I.d_n_kc, (size_t)I.kv_dim * sizeof(__half)), "d_n_kc");
            cu(cudaMalloc((void**)&I.d_n_vc, (size_t)I.kv_dim * sizeof(__half)), "d_n_vc");
            cu(cudaMalloc((void**)&I.d_n_q8, (size_t)strata::kernels::native_q8_1_bytes((int)q8_w, 1)), "d_n_q8");
            cu(cudaMalloc((void**)&I.d_n_q8b, (size_t)strata::kernels::native_q8_1_bytes((int)q8_w, 1)), "d_n_q8b");
        }
        I.idx_host.assign((size_t)g.n_expert_used, 0);
        I.w_host.assign((size_t)g.n_expert_used, 0.0f);
        if (std::getenv("STRATA_NEMOTRON_PROFILE") != nullptr) {
            I.prof = true;
            I.prof_left = 3;
            I.prof_ev.resize((size_t)g.n_trunk + 1);
            for (auto& e : I.prof_ev) cu(cudaEventCreate(&e), "event create");
        }
        mp("pre-batch");
        {
            const int nb = I.batch_cap;
            cu(cudaMalloc((void**)&I.d_qh, (size_t)nb * (size_t)g.n_head * (size_t)g.key_len * sizeof(__half)), "d_qh");
            int64_t kv_max = 1;
            for (size_t k = 0; k < g.kv_heads.size(); ++k)
                if ((int64_t) g.kv_heads[k] > kv_max) kv_max = (int64_t) g.kv_heads[k];
            cu(cudaMalloc((void**)&I.d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g.key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&I.d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g.value_len * sizeof(__half)), "d_vpack");
            const size_t qe = (size_t)nb * (size_t)(max_in / 32) * 36;   // q8_1 columns are quantized in passes of 8
            cu(cudaMalloc((void**)&I.d_xb, (size_t)nb * (size_t)e * sizeof(float)), "d_xb");
            cu(cudaMalloc((void**)&I.d_xnb, (size_t)nb * (size_t)e * sizeof(float)), "d_xnb");
            cu(cudaMalloc((void**)&I.d_xqb, qe), "d_xqb");
            cu(cudaMalloc((void**)&I.d_xq2b, qe), "d_xq2b");
            cu(cudaMalloc((void**)&I.d_projb, (size_t)nb * (size_t)(2 * g.ssm_inner + 2 * g.ssm_group * g.ssm_state + g.ssm_dt_rank) * sizeof(float)), "d_projb");
            cu(cudaMalloc((void**)&I.d_ynormb, (size_t)nb * (size_t)g.ssm_inner * sizeof(float)), "d_ynormb");
            cu(cudaMalloc((void**)&I.d_xbcm, (size_t)nb * (size_t)(g.ssm_inner + 2 * g.ssm_group * g.ssm_state) * sizeof(float)), "d_xbcm");
            const size_t pairs = (size_t)nb * (size_t)g.n_expert_used;
            const size_t colq = (size_t)(g.n_embd / 32) * 36;
            const size_t colq2 = (size_t)(g.expert_ff / 32) * 36;
            cu(cudaMalloc((void**)&I.d_gxq, pairs * colq), "d_gxq");
            cu(cudaMalloc((void**)&I.d_gxq2, pairs * colq2), "d_gxq2");
            cu(cudaMalloc((void**)&I.d_gff, pairs * (size_t)g.expert_ff * sizeof(float)), "d_gff");
            cu(cudaMalloc((void**)&I.d_ge, pairs * (size_t)g.n_embd * sizeof(float)), "d_ge");
            if (stage_v2_on()) {
                cu(cudaMalloc((void**)&I.d_route3, pairs * 3 * sizeof(int)), "d_route3");
                I.d_list_tok = I.d_route3;
                I.d_old_pos = I.d_route3 + pairs;
                I.d_inv_pair = I.d_route3 + 2 * pairs;
            } else {
                cu(cudaMalloc((void**)&I.d_list_tok, pairs * sizeof(int)), "d_list_tok");
                cu(cudaMalloc((void**)&I.d_old_pos, pairs * sizeof(int)), "d_old_pos");
                cu(cudaMalloc((void**)&I.d_inv_pair, pairs * sizeof(int)), "d_inv_pair");
            }
            I.idx_host_b.assign(pairs, 0);
            I.list_tok.assign(pairs, 0);
            I.old_pos.assign(pairs, 0);
            I.inv_pair.assign(pairs, 0);
            I.route_pins((int64_t)pairs);
            cu(cudaMalloc((void**)&I.d_yb, (size_t)nb * (size_t)e * sizeof(float)), "d_yb");
            cu(cudaMalloc((void**)&I.d_qb, (size_t)nb * (size_t)(g.n_head * g.key_len) * sizeof(float)), "d_qb");
            cu(cudaMalloc((void**)&I.d_kb, (size_t)nb * (size_t)I.kv_dim * sizeof(float)), "d_kb");
            cu(cudaMalloc((void**)&I.d_vb, (size_t)nb * (size_t)I.kv_dim * sizeof(float)), "d_vb");
            cu(cudaMalloc((void**)&I.d_attnb, (size_t)nb * (size_t)(g.n_head * g.value_len) * sizeof(float)), "d_attnb");
            cu(cudaMalloc((void**)&I.d_routerb, (size_t)nb * (size_t)g.n_expert * sizeof(float)), "d_routerb");
            cu(cudaMalloc((void**)&I.d_wb, (size_t)nb * (size_t)g.n_expert_used * sizeof(float)), "d_wb");
            cu(cudaMalloc((void**)&I.d_idxb, (size_t)nb * (size_t)g.n_expert_used * sizeof(int)), "d_idxb");
            cu(cudaMalloc((void**)&I.d_ffb, (size_t)nb * (size_t)std::max(g.expert_ff, g.shared_ff) * sizeof(float)), "d_ffb");
            cu(cudaMalloc((void**)&I.d_moesb, (size_t)nb * (size_t)e * sizeof(float)), "d_moesb");
            I.idx_host_b.assign((size_t)nb * (size_t)g.n_expert_used, 0);
            I.route_pins((int64_t)((size_t)nb * (size_t)g.n_expert_used));
        }
        mp("batch");
        // STRATA_NEMO_KV_MIX: comma-separated "fmt[@a-b]" items, fmt = fp16 | fp8, applied in order (later items
        // win); an item without a range covers every attention layer (ordinals 0..attn_slot-1).  "fp8" alone is
        // the whole cache in E4M3 (the qwen4 fp8 mix).  W20 DEFAULT-SPEED: the fork default is the fp8 mix
        // (4k/32k output bit-exact against fp16 KV, kv 1176 -> 588 MiB, +104 slots); set STRATA_NEMO_KV_MIX=fp16
        // (or an empty value) to keep the plain fp16 cache.
        I.kv8_slot.assign((size_t)attn_slot, 0);
        const char* km_env = std::getenv("STRATA_NEMO_KV_MIX");
        if (const char* km = (km_env != nullptr) ? km_env : "fp8") {
            std::string s(km);
            for (size_t p = 0; p < s.size() && !s.empty();) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                std::string item = s.substr(p, q - p);
                p = q + 1;
                while (!item.empty() && item.front() == ' ') item.erase(item.begin());
                const size_t at = item.find('@');
                const std::string name = at == std::string::npos ? item : item.substr(0, at);
                if (name != "fp16" && name != "fp8") {
                    err = "STRATA_NEMO_KV_MIX: bad format '" + name + "'";
                    return false;
                }
                int lo = 0, hi = attn_slot - 1;
                if (at != std::string::npos) {
                    const std::string rng = item.substr(at + 1);
                    const size_t dash = rng.find('-');
                    try {
                        lo = std::stoi(dash == std::string::npos ? rng : rng.substr(0, dash));
                        hi = dash == std::string::npos ? lo : std::stoi(rng.substr(dash + 1));
                    } catch (...) {
                        err = "STRATA_NEMO_KV_MIX: bad range '" + rng + "'";
                        return false;
                    }
                }
                if (lo < 0 || hi > attn_slot - 1 || lo > hi) {
                    err = "STRATA_NEMO_KV_MIX: range out of 0.." + std::to_string(attn_slot - 1);
                    return false;
                }
                for (int s2 = lo; s2 <= hi; ++s2) I.kv8_slot[(size_t)s2] = name == "fp8" ? 1 : 0;
            }
        }
        I.kv8_n = 0;
        I.kv16_n = 0;
        I.kv8_ord.assign((size_t)attn_slot, -1);
        I.kv16_ord.assign((size_t)attn_slot, -1);
        for (int s2 = 0; s2 < attn_slot; ++s2) {
            if (I.kv8_slot[(size_t)s2]) I.kv8_ord[(size_t)s2] = I.kv8_n++;
            else I.kv16_ord[(size_t)s2] = I.kv16_n++;
        }
        I.kv_bytes = ((size_t)I.kv16_n * (size_t)I.kv_stride * sizeof(__half) * 2 + (size_t)I.kv8_n * (size_t)I.kv_stride * 2) *
                     (size_t)I.n_seqs;
        if (I.kv16_n > 0) {
            cu(cudaMalloc((void**)&I.d_kc, (size_t)I.n_seqs * (size_t)I.kv16_n * (size_t)I.kv_stride * sizeof(__half)), "d_kc");
            cu(cudaMalloc((void**)&I.d_vc, (size_t)I.n_seqs * (size_t)I.kv16_n * (size_t)I.kv_stride * sizeof(__half)), "d_vc");
        }
        if (I.kv8_n > 0) {
            cu(cudaMalloc((void**)&I.d_kc8, (size_t)I.n_seqs * (size_t)I.kv8_n * (size_t)I.kv_stride), "d_kc8");
            cu(cudaMalloc((void**)&I.d_vc8, (size_t)I.n_seqs * (size_t)I.kv8_n * (size_t)I.kv_stride), "d_vc8");
            const size_t sc_bytes = (size_t)I.n_seqs * (size_t)I.kv8_n * (size_t)max_ctx * (size_t)kvh0 * sizeof(__half);
            cu(cudaMalloc((void**)&I.d_ksc, sc_bytes), "d_ksc");
            cu(cudaMalloc((void**)&I.d_vsc, sc_bytes), "d_vsc");
            std::fprintf(stderr, "nemotron gpu: KV mix: %d fp8 + %d fp16 attention layers (kv %.1f MiB)\n",
                         I.kv8_n, I.kv16_n, (double)I.kv_bytes / 1048576.0);
        }
        {
            // NEMO-KVMIX: fp8 KV cells for the layers the mix picked, fp16 for the rest
            nf::report_kv_mix(I.kv8_n, I.kv16_n);
        }
        {
            // NEMO-MOE-ROUTING: the three prefill knobs W11/NEMO-DECODE left in env.hpp, reported as the route they arm
            nf::report_async_routing(route_async_on());
            nf::report_expert_prefetch(prefetch_depth());
            nf::report_band_prefill(band_chunks());
            nf::report_sparse_prefill(std::getenv("STRATA_NEMO_SPARSE"));
        }
        {
            // NEMO-STAGE: batch_set reports the same name again when the pool is really rebuilt, but the banner is
            // printed before any rebuild happens, so init has to carry the row.
            nf::report_staging_v2(stage_v2_on());
        }
        mp("kv");

        // mamba-2 state shape: conv state [d_conv-1][conv_dim], ssm state [n_head][head_dim][d_state]
        const int64_t conv_dim = (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state;
        const int64_t head_dim = (int64_t)g.ssm_inner / (int64_t)g.ssm_dt_rank;
        I.conv_state_per = ((int64_t)g.ssm_conv - 1) * conv_dim;
        I.ssm_state_per = head_dim * (int64_t)g.ssm_dt_rank * (int64_t)g.ssm_state;

        mp("pre-slots");
        // expert slots from the free VRAM
        size_t free_b = 0, total_b = 0;
        cu(cudaMemGetInfo(&free_b, &total_b), "mem info");
        const size_t reserve = (size_t)(64ull << 20);
        size_t budget = free_b > reserve ? (size_t)(vram_fraction * (double)(free_b - reserve)) : 0;
        if (reuse_v2_on()) {
            // NEMO-REUSE: the snapshot ring is allocated after the slot budget, so carve its bytes out of it
            const size_t reuse_b =
                (size_t)Impl::kReuseSlots * (size_t)mamba_slot * ((size_t)I.conv_state_per + (size_t)I.ssm_state_per) *
                sizeof(float);
            budget = budget > reuse_b ? budget - reuse_b : 0;
        }
        if (I.n_seqs > 1) {
            // STRATA_NEMOTRON_SEQS: the mamba state pools grow x n_seqs; carve the extra out of the slot budget
            const size_t extra = (size_t)(I.n_seqs - 1) * (size_t)mamba_slot *
                                 ((size_t)I.conv_state_per + (size_t)I.ssm_state_per) * sizeof(float);
            budget = budget > extra ? budget - extra : 0;
        }
        I.n_slots = slot_bytes ? (int64_t)(budget / slot_bytes) : 0;
        cu(cudaStreamCreate(&I.st_copy), "copy stream");
        I.slot_ev.resize((size_t)I.n_slots);
        for (size_t k = 0; k < I.slot_ev.size(); ++k)
            cu(cudaEventCreateWithFlags(&I.slot_ev[k], cudaEventDisableTiming), "slot ev");
        cu(cudaEventCreateWithFlags(&I.slots_free_ev, cudaEventDisableTiming), "slots free ev");
        cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free rec");
        for (int w = 0; w < Impl::kCopyWorkers; ++w) {
            I.copy_workers[w] = std::thread([&I, w]() {
                int64_t cur = 0;
                for (;;) {
                    Impl::StageJob job;
                    {
                        std::unique_lock<std::mutex> lk(I.copy_mu);
                        I.copy_cv.wait(lk, [&] { return I.copy_stop || I.job_pub > cur; });
                        if (I.copy_stop) return;
                        job = I.stage_jobs[(size_t)(cur % Impl::kStageJobs)];
                    }
                    if (!job.direct) std::memcpy(job.dst[w], job.src[w], job.sz[w]);   // a cached blob needs no copy
                    {
                        std::lock_guard<std::mutex> lk(I.copy_mu);
                        I.job_cur[w] = ++cur;
                    }
                    I.copy_cv.notify_all();
                }
            });
        }
        I.slices_free_b = free_b;
        I.slices_total_b = total_b;
        if (I.n_slots > 0) {
            cu(cudaMalloc((void**)&I.d_slots, (size_t)I.n_slots * slot_bytes), "d_slots");
            I.slots_bytes = (size_t)I.n_slots * slot_bytes;
        }
        I.slot_key.assign((size_t)I.n_slots, -1);
        I.slot_stamp.assign((size_t)I.n_slots, 0);
        I.slot_epochs.assign((size_t)I.n_slots, 0);
        I.gpolicy.init((int64_t)(g.n_trunk + (w.has_nextn ? 1u : 0u)) * g.n_expert);
        I.heat.assign((size_t)(g.n_trunk + (w.has_nextn ? 1u : 0u)) * (size_t)g.n_expert, 0);
        // STRATA_NEMOTRON_EXPERT_PROFILE=FILE: warm the LFU heat from an offline usage profile (lines "layer expert
        // count", built from STRATA_NEMOTRON_ROUTE_LOG): the hot experts are resident from the first step (the
        // qwen4 --expert-profile idea, no eviction of the warm set until real traffic overtakes it)
        if (const char* pf = std::getenv("STRATA_NEMOTRON_EXPERT_PROFILE")) {
            if (FILE* pfp = std::fopen(pf, "r")) {
                unsigned layer = 0, ex = 0;
                unsigned long long cnt = 0;
                const size_t nkey = I.heat.size();
                size_t loaded = 0;
                while (std::fscanf(pfp, "%u %u %llu", &layer, &ex, &cnt) == 3) {
                    const size_t key = (size_t)layer * (size_t)g.n_expert + ex;
                    if (key < nkey) {
                        I.heat[key] = (uint32_t)(cnt > 0xffffffffull ? 0xffffffffull : cnt);
                        ++loaded;
                    }
                }
                std::fclose(pfp);
                std::fprintf(stderr, "nemotron gpu: expert profile '%s' loaded: %zu keys into heat\n", pf, loaded);
            } else {
                std::fprintf(stderr, "nemotron gpu: expert profile '%s' is not readable, heat stays zero\n", pf);
            }
        }
        I.heat_init = I.heat;   // the CPU lane restores this layout on every reset (see GpuForward::reset)
        if (const char* lv = std::getenv("STRATA_NEMO_LIVE")) I.live_on = std::atoi(lv) != 0;
        slots_ = (uint64_t)I.n_slots;

        // mamba-2 state in VRAM: conv state [d_conv-1][conv_dim], ssm state [n_head][head_dim][d_state]
        {
            if (mamba_slot > 0) {
                const size_t nstate = (size_t)I.n_seqs * (size_t)mamba_slot;
                cu(cudaMalloc((void**)&I.d_conv_st, nstate * (size_t)I.conv_state_per * sizeof(float)), "d_conv_st");
                cu(cudaMalloc((void**)&I.d_ssm_st, nstate * (size_t)I.ssm_state_per * sizeof(float)), "d_ssm_st");
                cu(cudaMemsetAsync(I.d_conv_st, 0, nstate * (size_t)I.conv_state_per * sizeof(float), I.st), "zero conv_st");
                cu(cudaMemsetAsync(I.d_ssm_st, 0, nstate * (size_t)I.ssm_state_per * sizeof(float), I.st), "zero ssm_st");
                for (uint64_t il = 0; il < g.n_trunk; ++il) {
                    const int ms = I.layers[(size_t)il].mamba_slot;
                    if (ms >= 0) {
                        I.layers[(size_t)il].conv_st = I.d_conv_st + (size_t)ms * (size_t)I.conv_state_per;
                        I.layers[(size_t)il].ssm_st = I.d_ssm_st + (size_t)ms * (size_t)I.ssm_state_per;
                    }
                }
                // NEMO-REUSE: a device-side snapshot ring instead of host snapshots compared with memcmp
                nf::report_chat_reuse_v2(reuse_v2_on());
                if (reuse_v2_on()) {
                    // NEMO-REUSE: one device copy of the whole conv/ssm state per ring slot (no host snapshot)
                    I.reuse_slots.resize(Impl::kReuseSlots);
                    for (auto& S : I.reuse_slots) {
                        cu(cudaMalloc((void**)&S.d_conv, (size_t)mamba_slot * (size_t)I.conv_state_per * sizeof(float)), "reuse conv");
                        cu(cudaMalloc((void**)&S.d_ssm, (size_t)mamba_slot * (size_t)I.ssm_state_per * sizeof(float)), "reuse ssm");
                    }
                }
            }
        }
        // host state
        I.x_.assign((size_t)e, 0.0f);
        I.xn_.assign((size_t)e, 0.0f);
        I.out_.assign((size_t)e, 0.0f);
        I.tmp_.assign((size_t)((g.n_expert_used + 1) * e), 0.0f);
        I.router_.assign((size_t)g.n_expert, 0.0f);
        I.probs_.assign((size_t)g.n_expert, 0.0f);
        I.top_idx_.assign((size_t)g.n_expert, 0);
        logits_.assign((size_t)g.n_vocab, 0.0f);

        // W1 (STRATA_NEMO_CPU_LANE): the cpu miss-expert lane, off unless asked (gpu/cpu_lane.cu)
        cpu_lane::init(&w, &g);
        // warm the kernels' lazy bits once
        mp("end");
        cu(cudaStreamSynchronize(I.st), "sync after init");
        (void)e;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (impl_) { delete impl_; impl_ = nullptr; }
        return false;
    }
}

void GpuForward::resize_batch(int n) {
    if (!impl_ || n <= 0) return;
    impl_->batch_set(n);
    batch_cap_ = impl_->batch_cap;
    slots_ = (uint64_t)impl_->n_slots;
}
}  // namespace strata::nemotron
