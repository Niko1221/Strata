// ncsy_moe.cpp - the routed-expert layer: grouped prefill GEMMs and the batched / early-routed decode paths,
// with 4-tier expert residency (VRAM / pinned RAM / pageable RAM / pack file), dynamic VRAM promotion, and
// concurrent AVX2 CPU miss compute overlapped with GPU mixer + shared expert + VRAM-resident experts.
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cstring>

namespace ncsy {

// Copy the slabs of `slots` (pair: scratch slot index, expert entry) from Tier 1/2/3 into VRAM scratch on qc.
void Engine::stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, int, sycl::event* done) {
    if (slots.empty()) return;
    const double t0 = now_s();
    // Tier 1 (pinned RAM): direct DMA to VRAM when already in device layout; otherwise stage/transpose into pin[] first
    std::vector<int> non_pin;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        const int idx = static_cast<int>(slots[i].second - ents.data());
        const bool direct = exp_host[idx] != nullptr && (!is_gguf || exp_host_soa || gguf_dma_soa);
        if (!direct) non_pin.push_back(i);
    }
    if (!non_pin.empty()) {
        pool->run(static_cast<int>(non_pin.size()), [&](int c) {
            const auto& s = slots[non_pin[c]];
            const int idx = static_cast<int>(s.second - ents.data());
            if (is_gguf) {
                gguf_stage_expert_host(idx, pin[s.first]);
            } else {
                const uint8_t* src = exp_page[idx] ? exp_page[idx] : (sec4 + s.second->body_off);
                std::memcpy(pin[s.first], src, s.second->body_bytes);
            }
        });
    }
    static const bool fake = std::getenv("NCSY_FAKE_STAGE") != nullptr;
    for (const auto& s : slots) {
        const int idx = static_cast<int>(s.second - ents.data());
        const bool direct = exp_host[idx] != nullptr && (!is_gguf || exp_host_soa || gguf_dma_soa);
        const uint8_t* src = direct ? exp_host[idx] : pin[s.first];
        const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(idx / 512)]) : static_cast<size_t>(s.second->body_bytes);
        if (!fake) *done = qc.memcpy(scratch[s.first], src, bb);
        if (exp_host[idx] || exp_page[idx]) ++n_ram_hit;
        else ++n_disk_hit;
    }
    if (fake) *done = qc.ext_oneapi_submit_barrier();
    if (o.prof) { prof.t["stage_host"] += now_s() - t0; prof.n["stage_host"] += 1; }
}

// Early ShortcutMoE phase 1 (called BEFORE mixer in run_block when Tn=1..8 && cpu_moe_on):
// Routes from pre-mixer xsc and initiates async D2H of idx + zin with ZERO q.wait() so GPU immediately runs mixer!
void Engine::moe_early_start(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    const double t0 = now_s();
    route_moe(pf, xsc, Tn);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xsc, zin, Tn); }
    // Issue #12329: always copy zin_h when Tn == 1 OR Tn >= 7 with non-resident experts so overflow CPU fallback
    // never reads stale zin_h, and retain both D2H events so moe_early_finish synchronizes both transfers.
    if (Tn == 1 || (Tn >= 7 && n_resident < static_cast<int>(ents.size()))) {
        early_moe.ev_idx = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        early_moe.ev_route = q.memcpy(zin_h, zin, static_cast<size_t>(Tn) * 768 * sizeof(float));
        early_moe.has_ev_idx = true;
    } else {
        early_moe.ev_route = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        early_moe.has_ev_idx = false;
    }
    early_moe.active = true;
    early_moe.slot = slot;
    early_moe.Tn = Tn;
    tick("moe_route", t0);
}

// Early ShortcutMoE phase 2 (called AFTER mixer & ffn_norm in run_block for Tn=1..8):
// Enqueues shared expert FIRST, waits ONLY on pre-mixer ev_route (zero GPU drain!).
// - Tn==1: offloads Tier 2/3 misses to concurrent AVX2 CpuMoePool in parallel with GPU mixer + shared + Tier 0/1!
// - Tn=2..8: immediately starts deduplicated qc PCIe DMA staging into 2-bank ping-pong scratch[] RIGHT AFTER ev_route
//   so cold slabs transfer 100% in parallel with GPU mixer + shared + Tier 0/1 W1, with ZERO q.wait()!
void Engine::moe_early_finish(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    EarlyMoeState& em = early_moe;
    em.active = false;
    const int slot = em.slot;
    const int ntot = Tn * 10;
    double t0 = now_s();

    // Enqueue shared expert BEFORE waiting on ev_route so GPU queue stays completely full!
    project_trunk(T(pf + "shared_experts.w1.weight"), xb, hbuf, Tn);
    project_trunk(T(pf + "shared_experts.w2.weight"), hbuf, us, Tn, true);

    // Wait ONLY for the pre-mixer route + D2H copies (GPU is busy executing mixer + shared_expert right now!)
    if (em.has_ev_idx) em.ev_idx.wait();
    em.ev_route.wait();

    // Acquire a 4-slot pinned host ring slot (4 layers old -> already completed on GPU)
    const int vslot = vring_idx;
    vring_idx = (vring_idx + 1) % kVring;
    if (vring_used[vslot]) vring_ev[vslot].wait();

    int ord_gpu[80], cpu_p[CpuMoePool::MAX_JOBS], ord_ovf[80];
    int ngpu = 0, nm_cpu = 0, novf = 0;
    bool need_rot1[8] = {};
    // For Tn==1: AVX2 CPU miss compute hides latency behind GPU mixer+shared+Tier0/1.
    // For Tn>=2: deduplicated qc PCIe DMA into ping-pong scratch[] + GPU gemv_multi_batch is ~3x faster than CPU!
#ifdef _WIN32
    static const int stage_pinned = std::getenv("NCSY_STAGE_PINNED") ? std::atoi(std::getenv("NCSY_STAGE_PINNED")) : 0;
#else
    static const int stage_pinned = std::getenv("NCSY_STAGE_PINNED") ? std::atoi(std::getenv("NCSY_STAGE_PINNED")) : 1;
#endif
    const int eff_stage_pinned = (is_gguf && !exp_host_soa) ? 1 : stage_pinned;
    const int cpu_cap = (Tn == 1) ? 10 : 0;
    for (int p = 0; p < ntot; ++p) {
        const int eid = idx_h[p];
        if (eid < 0 || eid >= 512) {
            throw std::runtime_error("invalid routed expert id " + std::to_string(eid) + " at layer " + std::to_string(lid));
        }
        const int ei = slot * 512 + eid;
        if (exp_dev[ei]) {
            ord_gpu[ngpu++] = p;
            touch_vram_expert(ei);
            ++n_hit;
        } else if (exp_host[ei] && !eff_stage_pinned) {
            // Tier 1 (Pinned RAM): read directly by GPU over PCIe (zero staging copy!)
            ord_gpu[ngpu++] = p;
            record_miss_expert(ei);
            ++n_miss;
            ++n_ram_hit;
        } else if (exp_host[ei] && eff_stage_pinned) {
            // Tier 1 staged via qc.memcpy() DMA into 2-bank ping-pong scratch[] (or CPU AVX2 on Tn==1)
            record_miss_expert(ei);
            ++n_miss;
            if (Tn == 1 && eff_stage_pinned == 1 && nm_cpu < cpu_cap) {
                cpu_p[nm_cpu++] = p;
                const ExpertEntry& e = ents[ei];
                if (!is_gguf && (e.flags & 1) && e.w1_code != C_MXFP4) need_rot1[p / 10] = true;
            } else if (Tn >= 2 && novf < kScratch) {
                ord_ovf[novf++] = p;
            } else if (!is_gguf || exp_host_soa) {
                ord_gpu[ngpu++] = p;
                ++n_ram_hit;
            } else if (nm_cpu < CpuMoePool::MAX_JOBS) {
                cpu_p[nm_cpu++] = p;
            } else {
                ord_ovf[novf++] = p;
            }
        } else {
            // Tier 2 (Pageable RAM) / Tier 3 (Pack file)
            record_miss_expert(ei);
            ++n_miss;
            if (nm_cpu < cpu_cap || (novf >= kScratch && nm_cpu < CpuMoePool::MAX_JOBS)) {
                cpu_p[nm_cpu++] = p;
                const ExpertEntry& e = ents[ei];
                if (!is_gguf && (e.flags & 1) && e.w1_code != C_MXFP4) need_rot1[p / 10] = true;
            } else {
                ord_ovf[novf++] = p;
            }
        }
    }

    // Kick off CPU miss compute NOW so it runs completely in parallel with GPU mixer + shared + Tier 0/1 experts!
    if (nm_cpu > 0) {
        // A separate index event means ev_route already copied the inputs.
        // Otherwise fetch only the span assigned to CPU workers, in token order.
        if (!em.has_ev_idx) {
            const size_t start = static_cast<size_t>(cpu_p[0] / 10) * 768;
            const size_t end = static_cast<size_t>(cpu_p[nm_cpu - 1] / 10 + 1) * 768;
            qc.memcpy(zin_h + start, zin + start, (end - start) * sizeof(float)).wait_and_throw();
        }
        for (int t = 0; t < Tn; ++t) {
            if (need_rot1[t]) {
                std::memcpy(em.z_rot[t], zin_h + static_cast<size_t>(t) * 768, 768 * sizeof(float));
                cpu_fwht128_buf(em.z_rot[t], 6);
            }
        }
        float* eo_cpu = eo_cpu_ring_h[vslot];
        for (int m = 0; m < nm_cpu; ++m) {
            const int p = cpu_p[m];
            const int t = p / 10;
            const int ei = slot * 512 + idx_h[p];
            const ExpertEntry& e = ents[ei];
            int tier = 3;
            const uint8_t* ptr = expert_host_ptr(ei, &tier);
            if (tier <= 2) ++n_ram_hit;
            else ++n_disk_hit;
            CpuMoeJob& job = em.jobs[m];
            const bool soa = gguf_dma_soa && tier == 1;
            job.soa1 = soa ? cpu_soa16_kernel(e.w1_code) : nullptr;
            job.soa2 = soa ? cpu_soa16_kernel(e.w2_code) : nullptr;
            if (is_gguf && tier == 3) {
                gguf_split_ptrs(ei, job.slab, job.w2_ptr);
            } else {
                job.slab = ptr;
                job.w2_ptr = soa ? ptr + layer_w2_off[slot] : nullptr;
            }
            job.w2_off = e.w2_off;
            job.w1_code = e.w1_code;
            job.w2_code = e.w2_code;
            job.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            job.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            job.x_raw = zin_h + static_cast<size_t>(t) * 768;
            job.x_rot = em.z_rot[t];
            job.out = eo_cpu + static_cast<size_t>(m) * 768;
        }
        n_cpu_jobs += nm_cpu;
        cpu_moe->submit(em.jobs, nm_cpu);
    }

    if (Tn == 1) {
        // Fast T=1 decode path: Tier 0+1 in one launch using pinned ring slot
        if (ngpu > 0) {
            MultiItem* ih = items_ring_h[vslot];
            if (is_gguf) {
                const int c1 = layer_w1_code[static_cast<size_t>(slot)];
                const int c2 = layer_w2_code[static_cast<size_t>(slot)];
                const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
                for (int k = 0; k < ngpu; ++k) {
                    const int j = ord_gpu[k];
                    const int ei = slot * 512 + idx_h[j];
                    const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
                    if (!slab) throw std::runtime_error("null expert slab on GPU dispatch (ei=" + std::to_string(ei) + ")");
                    ih[k] = MultiItem{slab, zin, h10 + k * 4096, c1, 0};
                    ih[10 + k] = MultiItem{slab + w2o, h10 + k * 4096, eo + static_cast<size_t>(j) * 768, c2, 0};
                }
                sycl::event ev_it1 = q.memcpy(items_d, ih, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                sycl::event ev_it2 = q.memcpy(items_d + 10, ih + 10, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                q.ext_oneapi_submit_barrier({ev_it1, ev_it2});
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d, ngpu, 4096, 768, iq_qraw, true, iq_tbl);
                iq_relu2_quant_x(q, h10, ngpu, 4096, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c2, items_d + 10, ngpu, 768, 4096, iq_qraw, false, iq_tbl);
            } else {
                uint32_t m1 = 0, m2 = 0;
                bool mx1 = bmg_mx4, mx2 = bmg_mx4;
                const int second = bmg_mx4 ? ngpu : 10;
                for (int k = 0; k < ngpu; ++k) {
                    const int j = ord_gpu[k];
                    const int ei = slot * 512 + idx_h[j];
                    const ExpertEntry& e = ents[ei];
                    const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
                    if (!slab) throw std::runtime_error("null expert slab on GPU dispatch (ei=" + std::to_string(ei) + ")");
                    if ((e.flags & 1) && e.w1_code != C_MXFP4) m1 |= 1u << k;
                    if ((e.flags & 2) && e.w2_code != C_MXFP4) m2 |= 1u << k;
                    mx1 &= e.w1_code == C_MXFP4;
                    mx2 &= e.w2_code == C_MXFP4;
                    ih[k] = MultiItem{slab, xin10 + k * 768, h10 + k * 4096, e.w1_code, 0};
                    ih[second + k] = MultiItem{slab + e.w2_off, h10 + k * 4096, eo + static_cast<size_t>(j) * 768, e.w2_code, 0};
                }
                if (mx1) {
                    for (int k = 0; k < ngpu; ++k) ih[k].x = zin;
                }
                if (bmg_mx4) {
                    sycl::event ev_it = q.memcpy(items_d, ih, 2 * ngpu * sizeof(MultiItem));
                    q.ext_oneapi_submit_barrier({ev_it});
                } else {
                    sycl::event ev_it1 = q.memcpy(items_d, ih, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                    sycl::event ev_it2 = q.memcpy(items_d + 10, ih + 10, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                    q.ext_oneapi_submit_barrier({ev_it1, ev_it2});
                }
                if (mx1) {
                    mx4_experts<4096, 2>(q, items_d, ngpu);
                } else {
                    replicate_row(q, zin, xin10, ngpu, 768);
                    fwht128(q, xin10, static_cast<size_t>(ngpu) * 6, m1, 6);
                    gemv_multi(q, items_d, ngpu, 4096, 768, e8p);
                }
                relu2(q, h10, static_cast<size_t>(ngpu) * 4096);
                if (mx2) {
                    mx4_experts<768, 4>(q, items_d + ngpu, ngpu);
                } else {
                    fwht128(q, h10, static_cast<size_t>(ngpu) * 32, m2, 32);
                    gemv_multi(q, items_d + second, ngpu, 768, 4096, e8p);
                }
            }
        }
    } else if (ngpu > 0 || novf > 0) {
        // Deduplicated T=2..8 verify path: Tier 0+1 on GPU (+ rare >32 overflow via 2-bank ping-pong scratch, ZERO q.wait()!)
        BatchMultiItem* bh = bitems_ring_h[vslot];
        uint8_t* f1h = rf1_ring_h[vslot];
        uint8_t* f2h = rf2_ring_h[vslot];
        std::memset(f1h, 0, static_cast<size_t>(ntot));
        std::memset(f2h, 0, static_cast<size_t>(ntot));

        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        int seen_ei[80], nu_gpu = 0, nu_ovf = 0;
        auto append_item = [&](int base_off, int& nu, int ei, const uint8_t* slab, int p) {
            const ExpertEntry& e = ents[ei];
            const bool raw = is_gguf || (bmg_mx4 && e.w1_code == C_MXFP4);
            const float* xp1 = raw ? (zin + static_cast<size_t>(p / 10) * 768) : (xin10 + static_cast<size_t>(p) * 768);
            f1h[p] = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            f2h[p] = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            for (int u = 0; u < nu; ++u) {
                if (seen_ei[base_off + u] == ei && bh[base_off + u].cnt < 4) {
                    const int c = bh[base_off + u].cnt;
                    bh[base_off + u].x[c] = xp1;
                    bh[base_off + u].y[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[base_off + u].cnt = c + 1;
                    bh[ntot + base_off + u].x[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[ntot + base_off + u].y[c] = eo + static_cast<size_t>(p) * 768;
                    bh[ntot + base_off + u].cnt = c + 1;
                    return;
                }
            }
            const int idx_u = base_off + nu;
            seen_ei[idx_u] = ei;
            BatchMultiItem m1{};
            m1.W = slab;
            m1.x[0] = xp1;
            m1.y[0] = h10 + static_cast<size_t>(p) * 4096;
            m1.code = is_gguf ? gg_c1 : e.w1_code;
            m1.cnt = 1;
            bh[idx_u] = m1;
            BatchMultiItem m2{};
            m2.W = slab + (is_gguf ? gg_w2o : e.w2_off);
            m2.x[0] = h10 + static_cast<size_t>(p) * 4096;
            m2.y[0] = eo + static_cast<size_t>(p) * 768;
            m2.code = is_gguf ? gg_c2 : e.w2_code;
            m2.cnt = 1;
            bh[ntot + idx_u] = m2;
            ++nu;
        };

        for (int k = 0; k < ngpu; ++k) {
            const int p = ord_gpu[k];
            const int ei = slot * 512 + idx_h[p];
            const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
            if (!slab) throw std::runtime_error("null expert slab on batch GPU dispatch (ei=" + std::to_string(ei) + ")");
            append_item(0, nu_gpu, ei, slab, p);
        }

        std::vector<std::pair<int, const ExpertEntry*>> st;
        int bank = -1;
        bool use_both_banks = false;
        if (novf > 0) {
            int sl_map[80];
            int n_unique_ovf = 0;
            for (int c = 0; c < novf; ++c) {
                const int ei = slot * 512 + idx_h[ord_ovf[c]];
                int found = -1;
                for (int k = 0; k < n_unique_ovf; ++k) if (st[k].second == &ents[ei]) { found = k; break; }
                if (found >= 0) sl_map[c] = found;
                else {
                    sl_map[c] = n_unique_ovf;
                    st.push_back({n_unique_ovf, &ents[ei]});
                    ++n_unique_ovf;
                }
            }
            n_staged += n_unique_ovf;
            if (n_unique_ovf <= 32) {
                bank = vbank_idx;
                vbank_idx ^= 1;
                if (vbank_used[bank]) vbank_ev[bank].wait();
                for (auto& pr : st) pr.first += bank * 32;
                for (int c = 0; c < novf; ++c) {
                    const int p = ord_ovf[c];
                    const int ei = slot * 512 + idx_h[p];
                    append_item(nu_gpu, nu_ovf, ei, scratch[bank * 32 + sl_map[c]], p);
                }
            } else {
                use_both_banks = true;
                if (vbank_used[0]) vbank_ev[0].wait();
                if (vbank_used[1]) vbank_ev[1].wait();
                for (int c = 0; c < novf; ++c) {
                    const int p = ord_ovf[c];
                    const int ei = slot * 512 + idx_h[p];
                    append_item(nu_gpu, nu_ovf, ei, scratch[sl_map[c]], p);
                }
            }
        }

        const int nu_tot = nu_gpu + nu_ovf;
        // The resident and staged lists can have different codecs. Test
        // each W1 launch and the combined W2 independently after dedup.
        auto only_mx = [&](int start, int n) {
            return bmg_mx4 && std::all_of(bh + start, bh + start + n,
                                          [](const BatchMultiItem& item) { return item.code == C_MXFP4; });
        };
        const bool mx_hot = only_mx(0, nu_gpu);
        const bool mx_cold = only_mx(nu_gpu, nu_ovf);
        const bool mx_out = only_mx(ntot, nu_tot);
        const int second = bmg_mx4 ? nu_tot : ntot;
        if (bmg_mx4) {
            if (nu_tot < ntot) std::memmove(bh + nu_tot, bh + ntot, nu_tot * sizeof(BatchMultiItem));
            sycl::event ev_bt = q.memcpy(bitems_d, bh, 2 * nu_tot * sizeof(BatchMultiItem));
            q.ext_oneapi_submit_barrier({ev_bt});
        } else {
            sycl::event ev_bt1 = q.memcpy(bitems_d, bh, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
            sycl::event ev_bt2 = q.memcpy(bitems_d + ntot, bh + ntot, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
            q.ext_oneapi_submit_barrier({ev_bt1, ev_bt2});
        }
        if (is_gguf) {
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            if (nu_gpu > 0) iq_esimd_moe_batch(q, gg_c1, bitems_d, nu_gpu, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            if (nu_ovf > 0) {
                sycl::event ev_st;
                stage_slots(st, 0, &ev_st);
                q.ext_oneapi_submit_barrier({ev_st});
                iq_esimd_moe_batch(q, gg_c1, bitems_d + nu_gpu, nu_ovf, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            }
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, gg_c2, bitems_d + ntot, nu_tot, nullptr, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            if (!mx_hot || !mx_cold) q.memcpy(rf1_d, f1h, static_cast<size_t>(ntot));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(ntot));
            if (!mx_hot || !mx_cold) fwht128_verify_in(q, zin, xin10, Tn, rf1_d);
            auto first = [&](const BatchMultiItem* list, int n, bool mx) {
                if (mx) mx4_experts<4096, 4>(q, list, n);
                else gemv_multi_batch(q, list, n, nullptr, 4096, 768, e8p);
            };
            if (nu_gpu > 0) first(bitems_d, nu_gpu, mx_hot);
            if (nu_ovf > 0) {
                sycl::event ev_st;
                stage_slots(st, 0, &ev_st);
                q.ext_oneapi_submit_barrier({ev_st});
                first(bitems_d + nu_gpu, nu_ovf, mx_cold);
            }
            // The vectorized verify activation and scalar relu2 can round
            // differently, even if all the transform flags are zero.
            fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, rf2_d);
            if (mx_out) mx4_experts<768, 2>(q, bitems_d + second, nu_tot);
            else gemv_multi_batch(q, bitems_d + second, nu_tot, nullptr, 768, 4096, e8p);
        }
        if (nu_ovf > 0) {
            sycl::event ev_done = q.ext_oneapi_submit_barrier();
            if (use_both_banks) {
                vbank_ev[0] = vbank_ev[1] = ev_done;
                vbank_used[0] = vbank_used[1] = true;
            } else {
                vbank_ev[bank] = ev_done;
                vbank_used[bank] = true;
            }
        }
    }

    // Join concurrent CPU miss workers and upload only their tiny 768-float output vectors (3 KB each)
    if (nm_cpu > 0) {
        cpu_moe->wait();
        const float* eo_cpu = eo_cpu_ring_h[vslot];
        for (int m = 0; m < nm_cpu; ++m) {
            q.memcpy(eo + static_cast<size_t>(cpu_p[m]) * 768, eo_cpu + static_cast<size_t>(m) * 768, 768 * sizeof(float));
        }
    }
    vring_ev[vslot] = q.ext_oneapi_submit_barrier();
    vring_used[vslot] = true;
    tick("moe_experts", t0);

    t0 = now_s();
    const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
    const Tensor& tup = T(pf + "routed_expert_up_proj.weight");
    if (xe2.norm3_on && is_xe2_iq(tup.code) && Tn > 1) {
        moe_combine(q, eo, wts, zr, Tn);
        xe2.norm3_rms_q8k(q, zr, rnw, nullptr, Tn, 768, 1e-5f);
        xe2.iq_gemm_prequant(q, tup.code, tup.dev, ur, Tn, tup.rows, tup.cols);
    } else {
        if (Tn == 1) moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
        else { moe_combine(q, eo, wts, zr, Tn); rms_rows(q, zr, rnw, zn, Tn, 768, 1e-5f); }
        mm(tup.code, tup.dev, tup.rows, tup.cols, zn, ur, Tn);
    }
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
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
    const bool dasync = Tn == 1 && uniform_flags && async_ok;
    const bool vasync = (Tn >= 2 && Tn <= 8) && uniform_flags && async_ok;
    const bool early_pf = pf_early_active;
    pf_early_active = false;

    auto shared_expert = [&]() {
        project_trunk(T(pf + "shared_experts.w1.weight"), xb, hbuf, Tn);
        project_trunk(T(pf + "shared_experts.w2.weight"), hbuf, us, Tn, true);
    };
    bool shared_done = false;

    if (early_pf) {
        // Early-routed prefill: enqueue shared_expert FIRST so GPU stays 100% busy executing mixer+shared while we wait ONLY on pre-mixer ev_pf_route!
        shared_expert();
        shared_done = true;
        ev_pf_route.wait();
    } else {
        route_moe(pf, xa, Tn);
        { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
        if (!dasync && !vasync) q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t)).wait();
        tick("moe_route", t0);
    }
    t0 = now_s();

    if (dasync) {
        moe_prep_items(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d);
        static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
            if (!(abl & 1)) iq_esimd_moe_multi(q, c1, items_d, 10, 4096, 768, iq_qraw, true, iq_tbl);
            if (!(abl & 4)) shared_expert();
            shared_done = true;
            iq_relu2_quant_x(q, h10, 10, 4096, iq_qraw, nullptr, nullptr);
            if (!(abl & 2)) iq_esimd_moe_multi(q, c2, items_d + 10, 10, 768, 4096, iq_qraw, false, iq_tbl);
        } else {
            fwht128_flagged_src<false>(q, zin, 0, xin10, 10, 6, f1_d);  // replicate z to the 10 rows + rotate
            if (!(abl & 1)) gemv_multi(q, items_d, 10, 4096, 768, e8p);
            if (!(abl & 4)) shared_expert();
            shared_done = true;
            fwht128_flagged_src<true>(q, h10, 4096, h10, 10, 32, f2_d);  // relu2 + rotate, in place
            if (!(abl & 2)) gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
        }
    } else if (vasync) {
        // ---- zero-sync deduplicated lossless batched verify MoE (T=2..8, 100% VRAM + Pinned RAM, bit-exact to T=1!) ----
        const int ntot = Tn * 10;
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            moe_prep_items_dedup(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, bitems_d, bitems_d + ntot, d_nuniq, zin, h10, eo, f1_d, f2_d, cnt_d, Tn, true);
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, c1, bitems_d, ntot, d_nuniq, 4096, 768, zin, iq_qraw, iq_tbl);
            shared_expert();
            shared_done = true;
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, c2, bitems_d + ntot, ntot, d_nuniq, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            moe_prep_items_dedup(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, bitems_d, bitems_d + ntot, d_nuniq, xin10, h10, eo, f1_d, f2_d, cnt_d, Tn);
            fwht128_verify_in(q, zin, xin10, Tn, f1_d);
            gemv_multi_batch(q, bitems_d, ntot, d_nuniq, 4096, 768, e8p);
            shared_expert();
            shared_done = true;
            fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, f2_d);
            gemv_multi_batch(q, bitems_d + ntot, ntot, d_nuniq, 768, 4096, e8p);
        }
    } else if (Tn >= 2 && Tn <= 8 && uniform_flags) {
        // ---- deduplicated lossless verify MoE fallback (NCSY_CPU_MOE=0): 4-slot pinned ring + 2-bank ping-pong scratch, ZERO q.wait()! ----
        const int ntot = Tn * 10;
        const int vslot = vring_idx;
        vring_idx = (vring_idx + 1) % kVring;
        if (vring_used[vslot]) vring_ev[vslot].wait();
        BatchMultiItem* bh = bitems_ring_h[vslot];
        uint8_t* f1h = rf1_ring_h[vslot];
        uint8_t* f2h = rf2_ring_h[vslot];

        int ord_gpu[80], ord_cold[80], ngpu = 0, ncold = 0;
        for (int p = 0; p < ntot; ++p) {
            const int ei = slot * 512 + idx_h[p];
            if (exp_dev[ei]) {
                ord_gpu[ngpu++] = p;
                touch_vram_expert(ei);
                ++n_hit;
            } else if (exp_host[ei] && (!is_gguf || exp_host_soa)) {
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
        int bank = -1;
        bool use_both_banks = false;
        if (n_unique_cold > 0) {
            if (n_unique_cold <= 32) {
                bank = vbank_idx;
                vbank_idx ^= 1;
                if (vbank_used[bank]) vbank_ev[bank].wait();
                for (auto& pr : st) pr.first += bank * 32;
            } else {
                use_both_banks = true;
                if (vbank_used[0]) vbank_ev[0].wait();
                if (vbank_used[1]) vbank_ev[1].wait();
            }
        }
        for (int p = 0; p < ntot; ++p) {
            const ExpertEntry& e = ents[slot * 512 + idx_h[p]];
            f1h[p] = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            f2h[p] = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
        }

        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        int seen_ei[80], nu_gpu = 0, nu_cold = 0;
        auto append_item = [&](int base_off, int& nu, int ei, const uint8_t* slab, int p) {
            const ExpertEntry& e = ents[ei];
            const float* xp1 = is_gguf ? (zin + static_cast<size_t>(p / 10) * 768) : (xin10 + static_cast<size_t>(p) * 768);
            for (int u = 0; u < nu; ++u) {
                if (seen_ei[base_off + u] == ei && bh[base_off + u].cnt < 4) {
                    const int c = bh[base_off + u].cnt;
                    bh[base_off + u].x[c] = xp1;
                    bh[base_off + u].y[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[base_off + u].cnt = c + 1;
                    bh[ntot + base_off + u].x[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[ntot + base_off + u].y[c] = eo + static_cast<size_t>(p) * 768;
                    bh[ntot + base_off + u].cnt = c + 1;
                    return;
                }
            }
            const int idx_u = base_off + nu;
            seen_ei[idx_u] = ei;
            BatchMultiItem m1{};
            m1.W = slab;
            m1.x[0] = xp1;
            m1.y[0] = h10 + static_cast<size_t>(p) * 4096;
            m1.code = is_gguf ? gg_c1 : e.w1_code;
            m1.cnt = 1;
            bh[idx_u] = m1;
            BatchMultiItem m2{};
            m2.W = slab + (is_gguf ? gg_w2o : e.w2_off);
            m2.x[0] = h10 + static_cast<size_t>(p) * 4096;
            m2.y[0] = eo + static_cast<size_t>(p) * 768;
            m2.code = is_gguf ? gg_c2 : e.w2_code;
            m2.cnt = 1;
            bh[ntot + idx_u] = m2;
            ++nu;
        };
        for (int k = 0; k < ngpu; ++k) {
            const int p = ord_gpu[k];
            const int ei = slot * 512 + idx_h[p];
            const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
            if (!slab) throw std::runtime_error("null expert slab on batch GPU dispatch (ei=" + std::to_string(ei) + ")");
            append_item(0, nu_gpu, ei, slab, p);
        }
        const int bank_off = (bank >= 0) ? (bank * 32) : 0;
        for (int c = 0; c < ncold; ++c) {
            const int p = ord_cold[c];
            const int ei = slot * 512 + idx_h[p];
            append_item(nu_gpu, nu_cold, ei, scratch[bank_off + sl_map[c]], p);
        }
        const int nu_tot = nu_gpu + nu_cold;
        q.memcpy(bitems_d, bh, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        q.memcpy(bitems_d + ntot, bh + ntot, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        if (is_gguf) {
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            if (nu_gpu > 0) iq_esimd_moe_batch(q, gg_c1, bitems_d, nu_gpu, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            shared_expert();
            shared_done = true;
            if (nu_cold > 0) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_batch(q, gg_c1, bitems_d + nu_gpu, nu_cold, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            }
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, gg_c2, bitems_d + ntot, nu_tot, nullptr, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            q.memcpy(rf1_d, f1h, static_cast<size_t>(ntot));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(ntot));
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
        }
        sycl::event ev_done = q.ext_oneapi_submit_barrier();
        vring_ev[vslot] = ev_done;
        vring_used[vslot] = true;
        if (nu_cold > 0) {
            if (use_both_banks) { vbank_ev[0] = vbank_ev[1] = ev_done; vbank_used[0] = vbank_used[1] = true; }
            else { vbank_ev[bank] = ev_done; vbank_used[bank] = true; }
        }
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
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
            for (int p = 0; p < 10; ++p) {
                items_h[p] = MultiItem{slab[p], zin, h10 + p * 4096, c1, 0};
                items_h[10 + p] = MultiItem{slab[p] + w2o, h10 + p * 4096, eo + static_cast<size_t>(order[p]) * 768, c2, 0};
            }
            q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
            if (nh) {
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d, nh, 4096, 768, iq_qraw, true, iq_tbl);
            }
            shared_expert();
            shared_done = true;
            if (nm) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d + nh, nm, 4096, 768, iq_qraw, true, iq_tbl);
            }
            iq_relu2_quant_x(q, h10, 10, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_multi(q, c2, items_d + 10, 10, 768, 4096, iq_qraw, false, iq_tbl);
        } else {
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
        }
    } else {
        // ---- prefill / small-batch verify: 2-slot pinned descriptor ring + bucketed XMX / GGUF ESIMD + persistent 2-bank events (ZERO q.wait()!) ----
        const int pfslot = pf_ring_idx;
        pf_ring_idx = (pf_ring_idx + 1) % kPfring;
        if (pf_ring_used[pfslot]) pf_ring_ev[pfslot].wait();
        Tile* th = tiles_ring_h[pfslot];
        int32_t* rh = rows_ring_h[pfslot];
        int32_t* ph = pos_ring_h[pfslot];
        uint8_t* f1h = rf1_ring_pf_h[pfslot];
        uint8_t* f2h = rf2_ring_pf_h[pfslot];

        // Flat CSR counting-sort by expert id (eliminates 512 per-layer heap vectors while preserving exact (t,j) order)
        int exp_cnt[512] = {};
        const int ntot_pf = Tn * 10;
        for (int p = 0; p < ntot_pf; ++p) ++exp_cnt[idx_h[p]];
        int exp_off[513];
        exp_off[0] = 0;
        for (int e = 0; e < 512; ++e) exp_off[e + 1] = exp_off[e] + exp_cnt[e];
        int exp_cur[512];
        std::memcpy(exp_cur, exp_off, 512 * sizeof(int));
        std::vector<int32_t> byexp_flat(static_cast<size_t>(ntot_pf));
        for (int p = 0; p < ntot_pf; ++p) {
            const int e = idx_h[p];
            byexp_flat[static_cast<size_t>(exp_cur[e]++)] = p;
        }
        std::vector<int> res, mis;
        res.reserve(512);
        mis.reserve(512);
        for (int e = 0; e < 512; ++e) {
            if (exp_cnt[e] == 0) continue;
            const int ei = slot * 512 + e;
            if (exp_dev[ei]) { res.push_back(e); touch_vram_expert(ei); }
            else { mis.push_back(e); if (Tn <= 8) record_miss_expert(ei); else heat_add(ei, 1.0); }
            heat_add(ei, static_cast<double>(exp_cnt[e]) - 1.0);
        }
        std::stable_sort(mis.begin(), mis.end(), [&](int a, int b) {
            const int ea = slot * 512 + a, eb = slot * 512 + b;
            const int ta = exp_host[ea] ? 1 : (exp_page[ea] ? 2 : 3);
            const int tb = exp_host[eb] ? 1 : (exp_page[eb] ? 2 : 3);
            return ta < tb;
        });
        n_hit += res.size(); n_miss += mis.size();
        const bool use_x = !is_gguf && Tn >= 32 && !no_xmx;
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
                        if (c != C_E8P && c != C_S3K && c != C_MXFP4 && c != C_E8P4 && c != C_S3K4) i8all = false;
                }
        // Short prompts leave too few routed rows per expert to fill 32-row
        // tiles. Keep the narrow buckets even for interleaved weights.
        const bool reg_i8 = i8all && stage_host && Tn > 48;
        const int tile_rows = is_gguf || reg_i8 ? 32 : (i8all ? 64 : (use_x ? 32 : 8));
        const bool bucket_tiles = is_gguf || (i8all && !reg_i8);
        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        std::vector<Tile> t1, t2;
        std::vector<int> r_rs(rounds.size()), r_re(rounds.size()), r_t1b(rounds.size()), r_t1e(rounds.size());
        std::vector<int> r_ab(rounds.size()), r_an(rounds.size()), r_bb(rounds.size()), r_bn(rounds.size()), r_cb(rounds.size()), r_cn(rounds.size());
        std::vector<std::vector<std::pair<int, const ExpertEntry*>>> r_stage(rounds.size());
        int Rall = 0;
        for (size_t r = 0; r < rounds.size(); ++r) {
            r_rs[r] = Rall;
            r_t1b[r] = static_cast<int>(t1.size());
            int si = 0;
            std::vector<Tile> t1a, t2a, t1b, t2b, t1c, t2c;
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
                const int R = exp_cnt[e];
                const uint8_t f1 = is_gguf ? 0 : (((en->flags & 1) && en->w1_code != C_MXFP4) ? 1 : 0);
                const uint8_t f2 = is_gguf ? 0 : (((en->flags & 2) && en->w2_code != C_MXFP4) ? 1 : 0);
                const int eb = exp_off[e], ee = exp_off[e + 1];
                for (int bi = eb; bi < ee; ++bi) {
                    const int p = byexp_flat[static_cast<size_t>(bi)];
                    rh[Rall] = p / 10;
                    ph[Rall] = p;
                    f1h[Rall] = f1;
                    f2h[Rall] = f2;
                    ++Rall;
                }
                for (int m0 = 0; m0 < R; m0 += tile_rows) {
                    const int nr = std::min(tile_rows, R - m0);
                    Tile u1{slab, is_gguf ? gg_c1 : en->w1_code, row0 + m0, nr, 0};
                    Tile u2{slab + (is_gguf ? gg_w2o : en->w2_off), is_gguf ? gg_c2 : en->w2_code, row0 + m0, nr, 0};
                    if (is_gguf) {
                        if (nr <= 8) { t1a.push_back(u1); t2a.push_back(u2); }
                        else if (nr <= 16) { t1b.push_back(u1); t2b.push_back(u2); }
                        else { t1c.push_back(u1); t2c.push_back(u2); }
                    } else if (bucket_tiles) {
                        if (nr <= 16) { t1a.push_back(u1); t2a.push_back(u2); }
                        else if (nr <= 32) { t1b.push_back(u1); t2b.push_back(u2); }
                        else { t1c.push_back(u1); t2c.push_back(u2); }
                    } else {
                        t1.push_back(u1);
                        t2.push_back(u2);
                    }
                }
            }
            if (bucket_tiles) {
                r_ab[r] = static_cast<int>(t1.size()); r_an[r] = static_cast<int>(t1a.size());
                t1.insert(t1.end(), t1a.begin(), t1a.end()); t2.insert(t2.end(), t2a.begin(), t2a.end());
                r_bb[r] = static_cast<int>(t1.size()); r_bn[r] = static_cast<int>(t1b.size());
                t1.insert(t1.end(), t1b.begin(), t1b.end()); t2.insert(t2.end(), t2b.begin(), t2b.end());
                r_cb[r] = static_cast<int>(t1.size()); r_cn[r] = static_cast<int>(t1c.size());
                t1.insert(t1.end(), t1c.begin(), t1c.end()); t2.insert(t2.end(), t2c.begin(), t2c.end());
            }
            r_re[r] = Rall;
            r_t1e[r] = static_cast<int>(t1.size());
        }
        const size_t ntl = t1.size();
        if (2 * ntl > tiles_cap) throw std::runtime_error("tile buffer too small");
        std::memcpy(th, t1.data(), ntl * sizeof(Tile));
        std::memcpy(th + ntl, t2.data(), ntl * sizeof(Tile));
        q.memcpy(tiles_d, th, 2 * ntl * sizeof(Tile));
        q.memcpy(rows_d, rh, static_cast<size_t>(Rall) * sizeof(int32_t));
        q.memcpy(pos_d, ph, static_cast<size_t>(Rall) * sizeof(int32_t));
        if (!is_gguf) {
            q.memcpy(rf1_d, f1h, static_cast<size_t>(Rall));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(Rall));
        }
        // A layer has at most 512 different experts. The descriptor
        // source follows the tile ring and the device list is reused in
        // order on q. A missing host mapping keeps the usual staging path.
        // Let the copy queue handle misses until the grouped work can hide
        // the cost of staging the next round in the compute kernel.
        bool stream = reg_i8 && Tn >= 480 && rounds.size() > 1 && !rounds[0].empty() &&
                      !std::getenv("NCSY_I8ABL") && mis.size() <= 512;
        if (stream) {
            StageCopy* buffer = stage_host + pfslot * 512;
            size_t used = 0;
            for (size_t r = 1; stream && r < rounds.size(); ++r) {
                for (const auto& [sl, en] : r_stage[r]) {
                    const auto* src = exp_host[en - ents.data()];
                    if (!src || !scratch[sl] || (reinterpret_cast<uintptr_t>(src) & 15u)) {
                        stream = false;
                        break;
                    }
                    buffer[used++] = {src, scratch[sl], en->body_bytes};
                }
            }
            if (stream) {
                q.memcpy(stage_list, buffer, used * sizeof(StageCopy));
                n_ram_hit += used;
            }
        }
        pf_ring_ev[pfslot] = q.ext_oneapi_submit_barrier();
        pf_ring_used[pfslot] = true;

        if (reg_i8) {
            expert_input_i8<true, true>(q, zin, xq_all, sx_all, Rall, 768, rf1_d, Rall, rows_d);
        } else if (!is_gguf) {
            gather_rows(q, zin, rows_d, xall, Rall, 768);
            fwht128_flagged(q, xall, Rall, 6, rf1_d);
        }
        const bool i8e = i8all;
        if (use_x && !i8e) to_half(q, xall, xall_h, static_cast<size_t>(Rall) * 768);
        if (i8e && !reg_i8) quant_rows64(q, xall, xq_all, sx_all, Rall, 768);
        std::vector<sycl::event> ev_copy_round(rounds.size());
        auto launch_round = [&](size_t r) {
            const int rs = r_rs[r], nr = r_re[r] - r_rs[r];
            if (nr == 0) return;
            if (r > 0 && !stream) q.ext_oneapi_submit_barrier({ev_copy_round[r]});
            if (is_gguf) {
                auto run_gguf_bucket = [&](int tbeg, int tcnt, int NT) {
                    if (tcnt <= 0) return;
                    const size_t per_tile_w2 = static_cast<size_t>(NT >> 3) * (4096u / 32u);
                    const int max_batch = std::max(1, static_cast<int>(iq_moe_qt8_cap / per_tile_w2));
                    for (int off = 0; off < tcnt; off += max_batch) {
                        const int sub = std::min(max_batch, tcnt - off);
                        const Tile* td1 = tiles_d + tbeg + off;
                        const Tile* td2 = tiles_d + ntl + tbeg + off;
                        iq_quant_moe_tiles(q, zin, rows_d, td1, sub, NT, 768, false, iq_qt8);
                        iq_esimd_moe_grouped_bucket(q, gg_c1, td1, sub, NT, 4096, 768, iq_qt8, y1, nullptr, false, iq_tbl);
                        iq_quant_moe_tiles(q, y1, nullptr, td2, sub, NT, 4096, true, iq_qt8);
                        iq_esimd_moe_grouped_bucket(q, gg_c2, td2, sub, NT, 768, 4096, iq_qt8, eo, pos_d, true, iq_tbl);
                    }
                };
                run_gguf_bucket(r_ab[r], r_an[r], 8);
                run_gguf_bucket(r_bb[r], r_bn[r], 16);
                run_gguf_bucket(r_cb[r], r_cn[r], 32);
            } else {
                const bool ri8 = i8e;
                static const int i8abl = std::getenv("NCSY_I8ABL") ? std::atoi(std::getenv("NCSY_I8ABL")) : 0;
                if (ri8 && i8abl == 2) {}
                else if (ri8) {
#ifndef NCSY_DG2
                    if (reg_i8) {
                        const int next = stream && r + 1 < rounds.size() ? static_cast<int>(r_stage[r + 1].size()) : 0;
                        compact_grouped<4096>(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], xq_all, sx_all, y1, nullptr, i8tab_d, Rall,
                                              next ? stage_list + r * kBank : nullptr, next);
                    } else
#endif
                    {
                        if (r_an[r]) gemm_grouped_i8_bucket<1, 2>(q, tiles_d + r_ab[r], r_an[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                        if (r_bn[r]) gemm_grouped_i8_bucket<1, 4>(q, tiles_d + r_bb[r], r_bn[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                        if (r_cn[r]) gemm_grouped_i8_bucket<2, 4>(q, tiles_d + r_cb[r], r_cn[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                    }
                }
                else if (use_x) gemm_grouped_xmx(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall_h, y1, nullptr, e8p);
                else gemm_grouped(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall, y1, nullptr, e8p);
                if (!ri8) {
                    relu2(q, y1 + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                    fwht128_flagged(q, y1 + static_cast<size_t>(rs) * 4096, nr, 32, rf2_d + rs);
                }
                if (ri8) {
                    if (i8abl != 1) {
                        const size_t offset = static_cast<size_t>(rs) * 4096;
                        if (reg_i8) expert_input_i8<true>(q, y1 + offset, y1q + offset, y1s + rs, nr, 4096, rf2_d + rs, Rall);
                        else expert_input_i8(q, y1 + offset, y1q + offset, y1s + static_cast<size_t>(rs) * 64, nr, 4096, rf2_d + rs);
                    }
                    if (i8abl != 2) {
#ifndef NCSY_DG2
                        if (reg_i8) {
                            compact_grouped<768>(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], y1q, y1s, eo, pos_d, i8tab_d, Rall);
                        } else
#endif
                        {
                            if (r_an[r]) gemm_grouped_i8_bucket<1, 2>(q, tiles_d + ntl + r_ab[r], r_an[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                            if (r_bn[r]) gemm_grouped_i8_bucket<1, 4>(q, tiles_d + ntl + r_bb[r], r_bn[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                            if (r_cn[r]) gemm_grouped_i8_bucket<2, 4>(q, tiles_d + ntl + r_cb[r], r_cn[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                        }
                    }
                } else if (use_x) {
                    to_half(q, y1 + static_cast<size_t>(rs) * 4096, y1_h + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                    gemm_grouped_xmx(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1_h, eo, pos_d, e8p);
                } else gemm_grouped(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1, eo, pos_d, e8p);
            }
            if (r > 0) {
                const int bank = static_cast<int>((r - 1) & 1);
                pf_bank_q_ev[bank] = q.ext_oneapi_submit_barrier();
                pf_bank_used[bank] = true;
            }
        };
        auto issue_copy = [&](size_t r) {
            if (stream || r == 0 || r >= rounds.size() || r_stage[r].empty()) return;
            const int bank = static_cast<int>((r - 1) & 1);
            if (pf_bank_used[bank]) {
                pf_bank_qc_ev[bank].wait();
                qc.ext_oneapi_submit_barrier({pf_bank_q_ev[bank]});
            }
            stage_slots(r_stage[r], 0, &ev_copy_round[r]);
            pf_bank_qc_ev[bank] = ev_copy_round[r];
        };
        // Enqueue GPU resident experts + shared expert FIRST so GPU is 100% busy before host staging runs!
        launch_round(0);
        if (!shared_done) { shared_expert(); shared_done = true; }
        issue_copy(1);
        for (size_t r = 1; r < rounds.size(); ++r) {
            launch_round(r);
            issue_copy(r + 1);
        }
        if (o.prof) {
            const double tw = now_s();
            q.wait();
            prof.t["moe_gpu_wait"] += now_s() - tw;
            prof.n["moe_gpu_wait"] += 1;
        }
    }
    tick("moe_experts", t0);
    t0 = now_s();
    {
        const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
        const Tensor& tup = T(pf + "routed_expert_up_proj.weight");
        if (xe2.norm3_on && is_xe2_iq(tup.code) && Tn > 1) {
            moe_combine(q, eo, wts, zr, Tn);
            xe2.norm3_rms_q8k(q, zr, rnw, nullptr, Tn, 768, 1e-5f);
            xe2.iq_gemm_prequant(q, tup.code, tup.dev, ur, Tn, tup.rows, tup.cols);
        } else {
            if (Tn == 1) moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
            else { moe_combine(q, eo, wts, zr, Tn); rms_rows(q, zr, rnw, zn, Tn, 768, 1e-5f); }
            mm(tup.code, tup.dev, tup.rows, tup.cols, zn, ur, Tn);
        }
    }
    if (!shared_done) shared_expert();
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

}  // namespace ncsy
