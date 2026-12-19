// ncsy_moe.cpp - the routed-expert layer: grouped prefill GEMMs and the batched decode path, with asynchronous host->VRAM streaming of the
// experts that are not resident (pinned staging filled by a thread pool, copied on a second queue while the resident experts compute).
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cstring>

namespace ncsy {

#define GEMV_T2(tn, X, Y, M)                                                                            do {                                                                                                    const Tensor& _t = T(tn);                                                                           if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));                               mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                       } while (0)

// Copy the slabs of `slots` (pair: scratch slot index, expert entry) from the mapped pack into pinned memory (thread pool) and enqueue the
// pinned -> VRAM copies on the copy queue; `done` is the event of the last copy.
void Engine::stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, int, sycl::event* done) {
    if (slots.empty()) return;
    const double t0 = now_s();
    // experts of the RAM tier are copied to VRAM straight from pinned RAM; the others are read from the mapped pack into pinned staging first
    std::vector<int> cold;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) if (!exp_host[slots[i].second - ents.data()]) cold.push_back(i);
    pool->run(static_cast<int>(cold.size()), [&](int c) {
        const auto& s = slots[cold[c]];
        std::memcpy(pin[s.first], sec4 + s.second->body_off, s.second->body_bytes);
    });
    static const bool fake = std::getenv("NCSY_FAKE_STAGE") != nullptr;  // timing experiment only: skip the copies (wrong output)
    for (const auto& s : slots) {
        const uint8_t* src = exp_host[s.second - ents.data()];
        if (!fake) *done = qc.memcpy(scratch[s.first], src ? src : pin[s.first], s.second->body_bytes);
        ++(src ? n_ram_hit : n_disk_hit);
    }
    if (fake) *done = qc.ext_oneapi_submit_barrier();
    if (o.prof) { prof.t["stage_host"] += now_s() - t0; prof.n["stage_host"] += 1; }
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
    // decode with every non-resident expert in pinned host RAM: no host round trip, the expert pointers are picked on the device (kernels read the
    // pinned slabs over PCIe); otherwise the routed ids are read back and the missing slabs are staged
    const bool dasync = Tn == 1 && uniform_flags && async_ok;
    std::vector<int32_t> idx(static_cast<size_t>(Tn) * 10);
    if (!dasync) q.memcpy(idx.data(), idx_d, idx.size() * 4).wait();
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
        static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output): 1 skip w1, 2 skip w2, 4 skip shared
        if (!(abl & 1)) gemv_multi(q, items_d, 10, 4096, 768, e8p);
        if (!(abl & 4)) shared_expert();
        shared_done = true;
        fwht128_flagged_src<true>(q, h10, 4096, h10, 10, 32, f2_d);  // relu2 + rotate, in place
        if (!(abl & 2)) gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else if (Tn == 1 && uniform_flags) {
        // ---- decode: hits first, misses streamed on the copy queue while the hits and the shared expert compute ----
        const ExpertEntry* en[10];
        int order[10], nh = 0, nm = 0;
        for (int j = 0; j < 10; ++j) { en[j] = &ents[slot * 512 + idx[j]]; }
        for (int j = 0; j < 10; ++j) if (exp_dev[slot * 512 + idx[j]]) order[nh++] = j;
        int miss_j[10];
        for (int j = 0; j < 10; ++j) if (!exp_dev[slot * 512 + idx[j]]) miss_j[nm++] = j;
        for (int m = 0; m < nm; ++m) order[nh + m] = miss_j[m];
        n_hit += nh; n_miss += nm;
        const uint8_t* slab[10];
        std::vector<std::pair<int, const ExpertEntry*>> st;
        for (int p = 0; p < 10; ++p) {
            const int j = order[p];
            if (p < nh) slab[p] = exp_dev[slot * 512 + idx[j]];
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
            gemv_multi(q, items_d + nh, nm, 4096, 768, e8p);  // items nh..9 (pointer offset keeps their x/y/W)
        }
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else {
        // ---- prefill chunk: experts sorted by (resident first, then streamed rounds), grouped GEMMs ----
        std::vector<std::vector<int32_t>> byexp(512);
        for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
        std::vector<int> res, mis;
        for (int e = 0; e < 512; ++e) {
            if (byexp[e].empty()) continue;
            (exp_dev[slot * 512 + e] ? res : mis).push_back(e);
        }
        n_hit += res.size(); n_miss += mis.size();
        const bool use_x = Tn >= 32 && !no_xmx;  // XMX grouped GEMMs (32-row tiles) for real prefill chunks
        // rounds: 0 = resident, then groups of 32 streamed experts (two banks of 32 scratch slots)
        const int kBank = kScratch / 2;
        std::vector<std::vector<int>> rounds;
        rounds.push_back(res);
        for (size_t i = 0; i < mis.size(); i += kBank) rounds.push_back(std::vector<int>(mis.begin() + i, mis.begin() + std::min(mis.size(), i + kBank)));
        bool i8all = use_x && i8pf;  // int8 XMX expert GEMMs (64-row tiles) when every expert of the chunk is E8P / S3_K / MXFP4
        if (i8all)
            for (const auto& rd : rounds)
                for (int e : rd) {
                    const ExpertEntry* en = &ents[slot * 512 + e];
                    for (int c : {en->w1_code, en->w2_code})
                        if (c != C_E8P && c != C_S3K && c != C_MXFP4) i8all = false;
                }
        const int tile_rows = i8all ? 64 : (use_x ? 32 : 8);
        std::vector<int32_t> rows_all, pos_all;
        std::vector<uint8_t> rf1, rf2;
        std::vector<Tile> t1, t2;
        std::vector<int> r_rs(rounds.size()), r_re(rounds.size()), r_t1b(rounds.size()), r_t1e(rounds.size());
        std::vector<std::vector<std::pair<int, const ExpertEntry*>>> r_stage(rounds.size());
        rows_all.reserve(static_cast<size_t>(Tn) * 10); pos_all.reserve(static_cast<size_t>(Tn) * 10);
        for (size_t r = 0; r < rounds.size(); ++r) {
            r_rs[r] = static_cast<int>(rows_all.size());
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
                const int row0 = static_cast<int>(rows_all.size());
                const int R = static_cast<int>(byexp[e].size());
                const uint8_t f1 = ((en->flags & 1) && en->w1_code != C_MXFP4) ? 1 : 0;
                const uint8_t f2 = ((en->flags & 2) && en->w2_code != C_MXFP4) ? 1 : 0;
                for (int p : byexp[e]) { rows_all.push_back(p / 10); pos_all.push_back(p); rf1.push_back(f1); rf2.push_back(f2); }
                for (int m0 = 0; m0 < R; m0 += tile_rows) {
                    const int nr = std::min(tile_rows, R - m0);
                    t1.push_back(Tile{slab, en->w1_code, row0 + m0, nr, 0});
                    t2.push_back(Tile{slab + en->w2_off, en->w2_code, row0 + m0, nr, 0});
                }
            }
            r_re[r] = static_cast<int>(rows_all.size());
            r_t1e[r] = static_cast<int>(t1.size());
        }
        const size_t ntl = t1.size();
        if (2 * ntl > tiles_cap) throw std::runtime_error("tile buffer too small");
        std::memcpy(tiles_h, t1.data(), ntl * sizeof(Tile));
        std::memcpy(tiles_h + ntl, t2.data(), ntl * sizeof(Tile));
        q.memcpy(tiles_d, tiles_h, 2 * ntl * sizeof(Tile));
        q.memcpy(rows_d, rows_all.data(), rows_all.size() * 4);
        q.memcpy(pos_d, pos_all.data(), pos_all.size() * 4);
        q.memcpy(rf1_d, rf1.data(), rf1.size());
        q.memcpy(rf2_d, rf2.data(), rf2.size());
        q.wait();  // the host vectors above are local
        const int Rall = static_cast<int>(rows_all.size());
        gather_rows(q, zin, rows_d, xall, Rall, 768);
        fwht128_flagged(q, xall, Rall, 6, rf1_d);
        if (use_x) to_half(q, xall, xall_h, static_cast<size_t>(Rall) * 768);
        const bool i8e = i8all;
        if (i8e) quant_rows64(q, xall, xq_all, sx_all, Rall, 768);  // quantized once, shared by every expert tile of the chunk
        std::vector<sycl::event> ev_round(rounds.size()), ev_copy_round(rounds.size());
        auto launch_round = [&](size_t r) {
            const int rs = r_rs[r], nr = r_re[r] - r_rs[r];
            if (nr == 0) return;
            if (r > 0) q.ext_oneapi_submit_barrier({ev_copy_round[r]});
            const bool ri8 = i8e;
            static const int i8abl = std::getenv("NCSY_I8ABL") ? std::atoi(std::getenv("NCSY_I8ABL")) : 0;  // timing experiments only (wrong output)
            if (ri8 && i8abl == 2) {}
            else if (ri8) gemm_grouped_i8(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
            else if (use_x) gemm_grouped_xmx(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall_h, y1, nullptr, e8p);
            else gemm_grouped(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall, y1, nullptr, e8p);
            if (!ri8) {
                relu2(q, y1 + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                fwht128_flagged(q, y1 + static_cast<size_t>(rs) * 4096, nr, 32, rf2_d + rs);
            }
            if (ri8) {
                if (i8abl != 1) relu2_fwht_quant(q, y1 + static_cast<size_t>(rs) * 4096, y1q + static_cast<size_t>(rs) * 4096, y1s + static_cast<size_t>(rs) * 64, nr, 4096, rf2_d + rs);
                if (i8abl != 2) gemm_grouped_i8(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
            } else if (use_x) {
                to_half(q, y1 + static_cast<size_t>(rs) * 4096, y1_h + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                gemm_grouped_xmx(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1_h, eo, pos_d, e8p);
            } else gemm_grouped(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1, eo, pos_d, e8p);
            ev_round[r] = q.ext_oneapi_submit_barrier();
        };
        // the copies of round r+1 are issued right after the kernels of round r are enqueued (two banks of scratch slots)
        auto issue_copy = [&](size_t r) {
            if (r == 0 || r >= rounds.size() || r_stage[r].empty()) return;
            if (r >= 3) {  // same banks (scratch + pinned staging) as round r-2: its copies must have landed (host) and its kernels have finished (copy queue)
                ev_copy_round[r - 2].wait();
                qc.ext_oneapi_submit_barrier({ev_round[r - 2]});
            }
            stage_slots(r_stage[r], 0, &ev_copy_round[r]);
        };
        issue_copy(1);
        launch_round(0);
        if (!shared_done) { shared_expert(); shared_done = true; }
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
