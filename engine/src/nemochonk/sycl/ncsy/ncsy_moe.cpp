// ncsy_moe.cpp - the routed-expert layer: grouped prefill GEMMs and the batched / early-routed decode paths,
// with 4-tier expert residency (VRAM / pinned RAM / pageable RAM / pack file), dynamic VRAM promotion, and
// concurrent AVX2 CPU miss compute overlapped with GPU mixer + shared expert + VRAM-resident experts.
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cstring>

namespace ncsy {

#define GEMV_T2(tn, X, Y, M)                                                                    \
    do {                                                                                        \
        const Tensor& _t = T(tn);                                                               \
        if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));                   \
        mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                         \
    } while (0)

// Copy the slabs of `slots` (pair: scratch slot index, expert entry) from Tier 1/2/3 into VRAM scratch on qc.
void Engine::stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, int, sycl::event* done) {
    if (slots.empty()) return;
    const double t0 = now_s();
    // Tier 1 (pinned RAM): direct DMA to VRAM; Tier 2 (pageable RAM) / Tier 3 (pack file): copy into pinned staging first
    std::vector<int> non_pin;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        const int idx = static_cast<int>(slots[i].second - ents.data());
        if (!exp_host[idx]) non_pin.push_back(i);
    }
    if (!non_pin.empty()) {
        pool->run(static_cast<int>(non_pin.size()), [&](int c) {
            const auto& s = slots[non_pin[c]];
            const int idx = static_cast<int>(s.second - ents.data());
            const uint8_t* src = exp_page[idx] ? exp_page[idx] : (sec4 + s.second->body_off);
            std::memcpy(pin[s.first], src, s.second->body_bytes);
        });
    }
    static const bool fake = std::getenv("NCSY_FAKE_STAGE") != nullptr;
    for (const auto& s : slots) {
        const int idx = static_cast<int>(s.second - ents.data());
        const uint8_t* src = exp_host[idx];
        if (!fake) *done = qc.memcpy(scratch[s.first], src ? src : pin[s.first], s.second->body_bytes);
        if (exp_host[idx] || exp_page[idx]) ++n_ram_hit;
        else ++n_disk_hit;
    }
    if (fake) *done = qc.ext_oneapi_submit_barrier();
    if (o.prof) { prof.t["stage_host"] += now_s() - t0; prof.n["stage_host"] += 1; }
}

// Early ShortcutMoE phase 1 (called BEFORE mixer in run_block when T==1 && cpu_moe_on):
// Routes from pre-mixer xsc, reads back idx + zin, and immediately submits any non-VRAM experts to CpuMoePool!
void Engine::moe_early_start(int lid) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    const double t0 = now_s();
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xsc, glog, 1); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, 1, 3.16f);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xsc, zin, 1); }
    q.memcpy(idx_h, idx_d, 10 * sizeof(int32_t));
    q.memcpy(zin_h, zin, 768 * sizeof(float));
    q.wait();
    tick("moe_route", t0);

    EarlyMoeState& em = early_moe;
    em.active = true;
    em.slot = slot;
    em.nh = 0;
    em.nm = 0;
    bool need_rot1 = false;
    for (int j = 0; j < 10; ++j) {
        const int ei = slot * 512 + idx_h[j];
        em.eidx[j] = ei;
        if (exp_dev[ei]) {
            em.order[em.nh++] = j;
            touch_vram_expert(ei);
            ++n_hit;
        } else if (exp_host[ei]) {
            // Tier 1 (Pinned RAM): read directly by GPU gemv_multi over PCIe (zero staging copy, zero CPU bottleneck!)
            em.order[em.nh++] = j;
            record_miss_expert(ei);
            ++n_miss;
            ++n_ram_hit;
        } else {
            // Tier 2 (Pageable RAM) / Tier 3 (Pack file): compute concurrently on AVX2 CPU pool while GPU runs mixer + shared + Tier 0/1!
            em.miss_j[em.nm++] = j;
            record_miss_expert(ei);
            ++n_miss;
            const ExpertEntry& e = ents[ei];
            if ((e.flags & 1) && e.w1_code != C_MXFP4) need_rot1 = true;
        }
    }

    if (em.nm > 0) {
        if (need_rot1) {
            std::memcpy(em.z_rot, zin_h, 768 * sizeof(float));
            cpu_fwht128_buf(em.z_rot, 6);
        }
        for (int m = 0; m < em.nm; ++m) {
            const int j = em.miss_j[m];
            const int ei = em.eidx[j];
            const ExpertEntry& e = ents[ei];
            int tier = 3;
            const uint8_t* ptr = expert_host_ptr(ei, &tier);
            if (tier <= 2) ++n_ram_hit;
            else ++n_disk_hit;
            CpuMoeJob& job = em.jobs[m];
            job.slab = ptr;
            job.w2_off = e.w2_off;
            job.w1_code = e.w1_code;
            job.w2_code = e.w2_code;
            job.rot1 = ((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0;
            job.rot2 = ((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0;
            job.x_raw = zin_h;
            job.x_rot = em.z_rot;
            job.out = eo_cpu_h + static_cast<size_t>(m) * 768;
        }
        // Kick off CPU miss compute NOW so it runs completely in parallel with GPU mixer + shared + Tier 0/1 experts!
        cpu_moe->submit(em.jobs, em.nm);
    }
}

// Early ShortcutMoE phase 2 (called AFTER mixer & ffn_norm in run_block):
// Runs shared expert + Tier 0/1 (VRAM + Pinned RAM direct-PCIe) on GPU, joins Tier 2/3 CPU misses, uploads tiny outputs, and combines.
void Engine::moe_early_finish(int lid) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    EarlyMoeState& em = early_moe;
    em.active = false;
    double t0 = now_s();

    // Shared expert runs on GPU while CPU workers finish any Tier 2/3 missed routed experts
    GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, 1);
    relu2(q, hbuf, static_cast<size_t>(T(pf + "shared_experts.w1.weight").rows));
    GEMV_T2(pf + "shared_experts.w2.weight", hbuf, us, 1);

    // Tier 0 (VRAM) + Tier 1 (Pinned RAM direct-PCIe) routed experts run together in ONE GPU launch!
    if (em.nh > 0) {
        uint32_t m1 = 0, m2 = 0;
        for (int p = 0; p < em.nh; ++p) {
            const int j = em.order[p];
            const int ei = em.eidx[j];
            const ExpertEntry& e = ents[ei];
            const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
            if ((e.flags & 1) && e.w1_code != C_MXFP4) m1 |= 1u << p;
            if ((e.flags & 2) && e.w2_code != C_MXFP4) m2 |= 1u << p;
            items_h[p] = MultiItem{slab, xin10 + p * 768, h10 + p * 4096, e.w1_code, 0};
            items_h[10 + p] = MultiItem{slab + e.w2_off, h10 + p * 4096, eo + static_cast<size_t>(j) * 768, e.w2_code, 0};
        }
        q.memcpy(items_d, items_h, static_cast<size_t>(em.nh) * sizeof(MultiItem));
        q.memcpy(items_d + 10, items_h + 10, static_cast<size_t>(em.nh) * sizeof(MultiItem));
        replicate_row(q, zin, xin10, em.nh, 768);
        fwht128(q, xin10, static_cast<size_t>(em.nh) * 6, m1, 6);
        gemv_multi(q, items_d, em.nh, 4096, 768, e8p);
        relu2(q, h10, static_cast<size_t>(em.nh) * 4096);
        fwht128(q, h10, static_cast<size_t>(em.nh) * 32, m2, 32);
        gemv_multi(q, items_d + 10, em.nh, 768, 4096, e8p);
    }

    // Join concurrent CPU miss workers and upload only their tiny 768-float output vectors (3 KB each)
    if (em.nm > 0) {
        cpu_moe->wait();
        for (int m = 0; m < em.nm; ++m) {
            q.memcpy(eo + static_cast<size_t>(em.miss_j[m]) * 768, eo_cpu_h + static_cast<size_t>(m) * 768, 768 * sizeof(float));
        }
    }
    tick("moe_experts", t0);

    t0 = now_s();
    const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
    moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, 1); }
    add_out(q, uf, ur, us, static_cast<size_t>(D));
    tick("moe_shared", t0);
}

void Engine::moe_layer(int lid, int Tn) {
    static const bool simple = std::getenv("NCSY_SIMPLE_MOE") != nullptr;
    if (simple) { moe_layer_simple(lid, Tn); return; }
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    double t0 = now_s();
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, glog, Tn); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, Tn, 3.16f);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
    const bool dasync = Tn == 1 && uniform_flags && async_ok;
    const bool vasync = (Tn >= 2 && Tn <= 8) && uniform_flags && async_ok;
    if (!dasync && !vasync) q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t)).wait();
    tick("moe_route", t0);
    t0 = now_s();

    auto shared_expert = [&]() {
        GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
        relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
        GEMV_T2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
    };
    bool shared_done = false;

    if (dasync) {
        moe_prep_items(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d);
        fwht128_flagged_src<false>(q, zin, 0, xin10, 10, 6, f1_d);  // replicate z to the 10 rows + rotate
        static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
        if (!(abl & 1)) gemv_multi(q, items_d, 10, 4096, 768, e8p);
        if (!(abl & 4)) shared_expert();
        shared_done = true;
        fwht128_flagged_src<true>(q, h10, 4096, h10, 10, 32, f2_d);  // relu2 + rotate, in place
        if (!(abl & 2)) gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else if (vasync) {
        // ---- zero-sync deduplicated lossless batched verify MoE (T=2..8, 100% VRAM + Pinned RAM, bit-exact to T=1!) ----
        const int ntot = Tn * 10;
        moe_prep_items_dedup(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, bitems_d, bitems_d + ntot, d_nuniq, xin10, h10, eo, f1_d, f2_d, cnt_d, Tn);
        fwht128_verify_in(q, zin, xin10, Tn, f1_d);
        gemv_multi_batch(q, bitems_d, ntot, d_nuniq, 4096, 768, e8p);
        shared_expert();
        shared_done = true;
        fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, f2_d);
        gemv_multi_batch(q, bitems_d + ntot, ntot, d_nuniq, 768, 4096, e8p);
    } else if (Tn >= 2 && Tn <= 8 && uniform_flags) {
        // ---- deduplicated lossless verify MoE on Ultra (Tier 0 VRAM + Tier 1 Pinned RAM direct-PCIe, rare Tier 2/3 staged, bit-exact to T=1!) ----
        const int ntot = Tn * 10;
        int ord_gpu[80], ord_cold[80], ngpu = 0, ncold = 0;
        for (int p = 0; p < ntot; ++p) {
            const int ei = slot * 512 + idx_h[p];
            if (exp_dev[ei]) {
                ord_gpu[ngpu++] = p;
                touch_vram_expert(ei);
                ++n_hit;
            } else if (exp_host[ei]) {
                ord_gpu[ngpu++] = p;
                record_miss_expert(ei);
                ++n_miss;
                ++n_ram_hit;
            } else {
                ord_cold[ncold++] = p;
                record_miss_expert(ei);
                ++n_miss;
            }
        }
        // Build deduplicated Tier 0+1 items [0..nu_gpu) and deduplicated Tier 2/3 staged items [nu_gpu..nu_tot)
        std::vector<std::pair<int, const ExpertEntry*>> st;
        int sl_map[80];
        int n_unique_cold = 0;
        for (int c = 0; c < ncold; ++c) {
            const int ei = slot * 512 + idx_h[ord_cold[c]];
            int found = -1;
            for (int k = 0; k < n_unique_cold; ++k) if (st[k].second == &ents[ei]) { found = k; break; }
            if (found >= 0) sl_map[c] = found;
            else {
                sl_map[c] = n_unique_cold;
                st.push_back({n_unique_cold, &ents[ei]});
                ++n_unique_cold;
            }
        }
        for (int p = 0; p < ntot; ++p) {
            const ExpertEntry& e = ents[slot * 512 + idx_h[p]];
            rf1_h[p] = ((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0;
            rf2_h[p] = ((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0;
        }
        q.memcpy(rf1_d, rf1_h, static_cast<size_t>(ntot));
        q.memcpy(rf2_d, rf2_h, static_cast<size_t>(ntot));

        int seen_ei[80], nu_gpu = 0, nu_cold = 0;
        auto append_item = [&](int base_off, int& nu, int ei, const uint8_t* slab, int p) {
            const ExpertEntry& e = ents[ei];
            for (int u = 0; u < nu; ++u) {
                if (seen_ei[base_off + u] == ei && bitems_h[base_off + u].cnt < 4) {
                    const int c = bitems_h[base_off + u].cnt;
                    bitems_h[base_off + u].x[c] = xin10 + static_cast<size_t>(p) * 768;
                    bitems_h[base_off + u].y[c] = h10 + static_cast<size_t>(p) * 4096;
                    bitems_h[base_off + u].cnt = c + 1;
                    bitems_h[ntot + base_off + u].x[c] = h10 + static_cast<size_t>(p) * 4096;
                    bitems_h[ntot + base_off + u].y[c] = eo + static_cast<size_t>(p) * 768;
                    bitems_h[ntot + base_off + u].cnt = c + 1;
                    return;
                }
            }
            const int idx_u = base_off + nu;
            seen_ei[idx_u] = ei;
            BatchMultiItem m1{};
            m1.W = slab;
            m1.x[0] = xin10 + static_cast<size_t>(p) * 768;
            m1.y[0] = h10 + static_cast<size_t>(p) * 4096;
            m1.code = e.w1_code;
            m1.cnt = 1;
            bitems_h[idx_u] = m1;
            BatchMultiItem m2{};
            m2.W = slab + e.w2_off;
            m2.x[0] = h10 + static_cast<size_t>(p) * 4096;
            m2.y[0] = eo + static_cast<size_t>(p) * 768;
            m2.code = e.w2_code;
            m2.cnt = 1;
            bitems_h[ntot + idx_u] = m2;
            ++nu;
        };
        for (int k = 0; k < ngpu; ++k) {
            const int p = ord_gpu[k];
            const int ei = slot * 512 + idx_h[p];
            append_item(0, nu_gpu, ei, exp_dev[ei] ? exp_dev[ei] : exp_host[ei], p);
        }
        for (int c = 0; c < ncold; ++c) {
            const int p = ord_cold[c];
            const int ei = slot * 512 + idx_h[p];
            append_item(nu_gpu, nu_cold, ei, scratch[sl_map[c]], p);
        }
        const int nu_tot = nu_gpu + nu_cold;
        q.memcpy(bitems_d, bitems_h, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        q.memcpy(bitems_d + ntot, bitems_h + ntot, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        fwht128_verify_in(q, zin, xin10, Tn, rf1_d);
        if (nu_gpu > 0) gemv_multi_batch(q, bitems_d, nu_gpu, nullptr, 4096, 768, e8p);
        shared_expert();
        shared_done = true;
        if (nu_cold > 0) {
            sycl::event ev;
            stage_slots(st, 0, &ev);
            q.ext_oneapi_submit_barrier({ev});
            gemv_multi_batch(q, bitems_d + nu_gpu, nu_cold, nullptr, 4096, 768, e8p);
        }
        fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, rf2_d);
        gemv_multi_batch(q, bitems_d + ntot, nu_tot, nullptr, 768, 4096, e8p);
        if (ncold > 0) q.wait();  // protect scratch[] before next layer reuses it
    } else if (Tn == 1 && uniform_flags) {
        // ---- decode fallback (NCSY_CPU_MOE=0): hits first, misses staged on copy queue + dynamic cache ----
        const ExpertEntry* en[10];
        int order[10], nh = 0, nm = 0;
        for (int j = 0; j < 10; ++j) {
            const int ei = slot * 512 + idx_h[j];
            en[j] = &ents[ei];
            if (exp_dev[ei]) { order[nh++] = j; touch_vram_expert(ei); }
            else record_miss_expert(ei);
        }
        int miss_j[10];
        for (int j = 0; j < 10; ++j) if (!exp_dev[slot * 512 + idx_h[j]]) miss_j[nm++] = j;
        for (int m = 0; m < nm; ++m) order[nh + m] = miss_j[m];
        n_hit += nh; n_miss += nm;
        const uint8_t* slab[10];
        std::vector<std::pair<int, const ExpertEntry*>> st;
        for (int p = 0; p < 10; ++p) {
            const int j = order[p];
            if (p < nh) slab[p] = exp_dev[slot * 512 + idx_h[j]];
            else { slab[p] = scratch[p - nh]; st.push_back({p - nh, en[j]}); }
        }
        uint32_t m1 = 0, m2 = 0;
        for (int p = 0; p < 10; ++p) {
            const ExpertEntry* e = en[order[p]];
            if ((e->flags & 1) && e->w1_code != C_MXFP4) m1 |= 1u << p;
            if ((e->flags & 2) && e->w2_code != C_MXFP4) m2 |= 1u << p;
            items_h[p] = MultiItem{slab[p], xin10 + p * 768, h10 + p * 4096, e->w1_code, 0};
            items_h[10 + p] = MultiItem{slab[p] + e->w2_off, h10 + p * 4096, eo + static_cast<size_t>(order[p]) * 768, e->w2_code, 0};
        }
        q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
        replicate_row(q, zin, xin10, 10, 768);
        fwht128(q, xin10, 10 * 6, m1, 6);
        if (nh) gemv_multi(q, items_d, nh, 4096, 768, e8p);
        shared_expert();
        shared_done = true;
        if (nm) {
            sycl::event ev;
            stage_slots(st, 0, &ev);
            q.ext_oneapi_submit_barrier({ev});
            gemv_multi(q, items_d + nh, nm, 4096, 768, e8p);
        }
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else {
        // ---- prefill / small-batch verify: experts sorted by (resident first, then streamed rounds), grouped GEMMs ----
        std::vector<std::vector<int32_t>> byexp(512);
        for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx_h[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
        std::vector<int> res, mis;
        for (int e = 0; e < 512; ++e) {
            if (byexp[e].empty()) continue;
            const int ei = slot * 512 + e;
            if (exp_dev[ei]) { res.push_back(e); touch_vram_expert(ei); }
            else { mis.push_back(e); if (Tn <= 8) record_miss_expert(ei); }
        }
        // Order missed experts by tier (Pinned RAM -> Pageable RAM -> File) so early rounds are zero-CPU-copy DMA!
        std::stable_sort(mis.begin(), mis.end(), [&](int a, int b) {
            const int ea = slot * 512 + a, eb = slot * 512 + b;
            const int ta = exp_host[ea] ? 1 : (exp_page[ea] ? 2 : 3);
            const int tb = exp_host[eb] ? 1 : (exp_page[eb] ? 2 : 3);
            return ta < tb;
        });
        n_hit += res.size(); n_miss += mis.size();
        const bool use_x = Tn >= 32 && !no_xmx;
        const int kBank = kScratch / 2;
        std::vector<std::vector<int>> rounds;
        rounds.push_back(res);
        for (size_t i = 0; i < mis.size(); i += kBank) rounds.push_back(std::vector<int>(mis.begin() + i, mis.begin() + std::min(mis.size(), i + kBank)));
        bool i8all = use_x && i8pf;
        if (i8all)
            for (const auto& rd : rounds)
                for (int e : rd) {
                    const ExpertEntry* en = &ents[slot * 512 + e];
                    for (int c : {en->w1_code, en->w2_code})
                        if (c != C_E8P && c != C_S3K && c != C_MXFP4) i8all = false;
                }
        const int tile_rows = i8all ? 64 : (use_x ? 32 : 8);
        std::vector<Tile> t1, t2;
        std::vector<int> r_rs(rounds.size()), r_re(rounds.size()), r_t1b(rounds.size()), r_t1e(rounds.size());
        std::vector<std::vector<std::pair<int, const ExpertEntry*>>> r_stage(rounds.size());
        int Rall = 0;
        for (size_t r = 0; r < rounds.size(); ++r) {
            r_rs[r] = Rall;
            r_t1b[r] = static_cast<int>(t1.size());
            int si = 0;
            for (int e : rounds[r]) {
                const ExpertEntry* en = &ents[slot * 512 + e];
                const uint8_t* slab;
                if (r == 0) slab = exp_dev[slot * 512 + e];
                else {
                    const int sl = static_cast<int>((r - 1) % 2) * kBank + si++;
                    slab = scratch[sl];
                    r_stage[r].push_back({sl, en});
                }
                const int row0 = Rall;
                const int R = static_cast<int>(byexp[e].size());
                const uint8_t f1 = ((en->flags & 1) && en->w1_code != C_MXFP4) ? 1 : 0;
                const uint8_t f2 = ((en->flags & 2) && en->w2_code != C_MXFP4) ? 1 : 0;
                for (int p : byexp[e]) {
                    rows_h[Rall] = p / 10;
                    pos_h[Rall] = p;
                    rf1_h[Rall] = f1;
                    rf2_h[Rall] = f2;
                    ++Rall;
                }
                for (int m0 = 0; m0 < R; m0 += tile_rows) {
                    const int nr = std::min(tile_rows, R - m0);
                    t1.push_back(Tile{slab, en->w1_code, row0 + m0, nr, 0});
                    t2.push_back(Tile{slab + en->w2_off, en->w2_code, row0 + m0, nr, 0});
                }
            }
            r_re[r] = Rall;
            r_t1e[r] = static_cast<int>(t1.size());
        }
        const size_t ntl = t1.size();
        if (2 * ntl > tiles_cap) throw std::runtime_error("tile buffer too small");
        std::memcpy(tiles_h, t1.data(), ntl * sizeof(Tile));
        std::memcpy(tiles_h + ntl, t2.data(), ntl * sizeof(Tile));
        // Persistent pinned host buffers -> async H2D without q.wait() stall!
        q.memcpy(tiles_d, tiles_h, 2 * ntl * sizeof(Tile));
        q.memcpy(rows_d, rows_h, static_cast<size_t>(Rall) * sizeof(int32_t));
        q.memcpy(pos_d, pos_h, static_cast<size_t>(Rall) * sizeof(int32_t));
        q.memcpy(rf1_d, rf1_h, static_cast<size_t>(Rall));
        q.memcpy(rf2_d, rf2_h, static_cast<size_t>(Rall));

        gather_rows(q, zin, rows_d, xall, Rall, 768);
        fwht128_flagged(q, xall, Rall, 6, rf1_d);
        const bool i8e = i8all;
        if (use_x && !i8e) to_half(q, xall, xall_h, static_cast<size_t>(Rall) * 768);  // skip redundant fp16 cast when i8 XMX active!
        if (i8e) quant_rows64(q, xall, xq_all, sx_all, Rall, 768);
        std::vector<sycl::event> ev_round(rounds.size()), ev_copy_round(rounds.size());
        auto launch_round = [&](size_t r) {
            const int rs = r_rs[r], nr = r_re[r] - r_rs[r];
            if (nr == 0) return;
            if (r > 0) q.ext_oneapi_submit_barrier({ev_copy_round[r]});
            const bool ri8 = i8e;
            static const int i8abl = std::getenv("NCSY_I8ABL") ? std::atoi(std::getenv("NCSY_I8ABL")) : 0;
            if (ri8 && i8abl == 2) {}
            else if (ri8) gemm_grouped_i8(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d, tile_rows);
            else if (use_x) gemm_grouped_xmx(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall_h, y1, nullptr, e8p);
            else gemm_grouped(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall, y1, nullptr, e8p);
            if (!ri8) {
                relu2(q, y1 + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                fwht128_flagged(q, y1 + static_cast<size_t>(rs) * 4096, nr, 32, rf2_d + rs);
            }
            if (ri8) {
                if (i8abl != 1) relu2_fwht_quant(q, y1 + static_cast<size_t>(rs) * 4096, y1q + static_cast<size_t>(rs) * 4096, y1s + static_cast<size_t>(rs) * 64, nr, 4096, rf2_d + rs);
                if (i8abl != 2) gemm_grouped_i8(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d, tile_rows);
            } else if (use_x) {
                to_half(q, y1 + static_cast<size_t>(rs) * 4096, y1_h + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                gemm_grouped_xmx(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1_h, eo, pos_d, e8p);
            } else gemm_grouped(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1, eo, pos_d, e8p);
            ev_round[r] = q.ext_oneapi_submit_barrier();
        };
        auto issue_copy = [&](size_t r) {
            if (r == 0 || r >= rounds.size() || r_stage[r].empty()) return;
            if (r >= 3) {
                ev_copy_round[r - 2].wait();
                qc.ext_oneapi_submit_barrier({ev_round[r - 2]});
            }
            stage_slots(r_stage[r], 0, &ev_copy_round[r]);
        };
        // Enqueue GPU resident experts + shared expert FIRST so GPU is 100% busy before host staging runs!
        launch_round(0);
        if (!shared_done) { shared_expert(); shared_done = true; }
        issue_copy(1);
        for (size_t r = 1; r < rounds.size(); ++r) {
            launch_round(r);
            issue_copy(r + 1);
        }
        const double tw = now_s();
        q.wait();
        if (o.prof) { prof.t["moe_gpu_wait"] += now_s() - tw; prof.n["moe_gpu_wait"] += 1; }
    }
    tick("moe_experts", t0);
    t0 = now_s();
    {
        const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
        if (Tn == 1) moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
        else { moe_combine(q, eo, wts, zr, Tn); rms_rows(q, zr, rnw, zn, Tn, 768, 1e-5f); }
    }
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    if (!shared_done) shared_expert();
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

}  // namespace ncsy
