// gpu: batched prefill - moe_batch_old and moe_batch

#include "internal.hpp"
#include "kernels_moe.cuh"

namespace strata::nemotron {

void GpuForward::Impl::moe_batch_old(uint64_t il, int n) {
    ++slot_epoch;   // same epoch guard as the grouped path: this layer's slots are never its own victims
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    k_gate_f32_b<<<dim3((unsigned)n_exp, (unsigned)n), 256, 0, st>>>(L.gate, d_xnb, d_routerb, (int)e, (int)n_exp);
    k_moe_topk<<<(unsigned)n, 256, 0, st>>>(d_routerb, L.gbias, d_idxb, d_wb, (int)n_exp, (int)used,
                                            (float)g->expert_weights_scale, (int)g->expert_weights_norm);
    cu(cudaMemcpyAsync(idx_host_b.data(), d_idxb, (size_t)n * (size_t)used * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
    sync();
    if (live_on) gpolicy.observe((int)(il * n_exp), idx_host_b.data(), (int)(n * used), (int)n, true);

    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t xq_col = (size_t)(e / 32) * 36;   // one q8_1 column of the e-wide activation
    for (int i = 0; i < n; ++i) {
        const uint8_t* xcol = reinterpret_cast<const uint8_t*>(d_xqb) + (size_t)i * xq_col;
        for (int64_t j = 0; j < used; ++j) {
            const int ex = idx_host_b[(size_t)i * (size_t)used + (size_t)j];
            const int s = expert_slot(il, ex);
            const uint8_t* slot = d_slots + (size_t)s * (size_t)slot_bytes;
            const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
            strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot, xcol, d_ff, (int)e, (int)ff, 1, st);
            k_relu_sqr_quantize_q8_1<<<(unsigned)((ff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)ff);
            strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr, d_xq2,
                                         d_ge + ((size_t)i * (size_t)used + (size_t)j) * (size_t)e, (int)ff, (int)e, 1, st);
        }
    }
    // shared expert for all n tokens at once
    mmvq_cols(L.up_shexp, d_xqb, d_ffb, n);
    k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                               (int)(n * sff));
    mmvq_cols(L.down_shexp, d_xq2b, d_moesb, n);
    k_moe_accum_b<<<dim3((unsigned)((e + 255) / 256), (unsigned)n), 256, 0, st>>>(d_moesb, d_ge, d_wb, d_xb, (int)used, (int)e);
}

void GpuForward::Impl::moe_batch(uint64_t il, int n) {
    static const int moe_mode = std::getenv("STRATA_NEMOTRON_MOE_MODE") ? std::atoi(std::getenv("STRATA_NEMOTRON_MOE_MODE")) : 1;
    if (moe_mode == 0) return moe_batch_old(il, n);
    ++slot_epoch;   // the slots this layer reserves or hits stay protected from eviction until its kernels drained
    {
        // diagnostic: router input dump (gpu_lNN_xn.bin) and CPU-input force (STRATA_NEMOTRON_GATE_FORCE_X=DIR)
        const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
        bool want = !ls || !*ls;
        if (ls && *ls) {
            for (const char* p = ls; *p;) {
                char* ep = nullptr;
                const long v = std::strtol(p, &ep, 10);
                if (ep == p) break;
                if (v == (long)il) want = true;
                p = (*ep == ',') ? ep + 1 : ep;
            }
        }
        const int64_t e_ = (int64_t)g->n_embd;
        const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP");
        if (want && dd && *dd) {
            std::vector<float> hx((size_t)n * (size_t)e_);
            cu(cudaMemcpy(hx.data(), d_xnb, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump xn");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_xn.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(hx.data(), 1, hx.size() * sizeof(float), fp); std::fclose(fp); }
        }
        const char* fx = std::getenv("STRATA_NEMOTRON_GATE_FORCE_X");
        if (want && fx && *fx) {
            std::vector<float> hx((size_t)n * (size_t)e_);
            bool okf = true;
            for (int i = 0; i < n && okf; ++i) {
                char path[1024];
                std::snprintf(path, sizeof path, "%s/cpu_l%02d_p%d_xn.bin", fx, (int)il, i);
                FILE* fp = std::fopen(path, "rb");
                if (fp) {
                    okf = std::fread(hx.data() + (size_t)i * (size_t)e_, sizeof(float), (size_t)e_, fp) == (size_t)e_;
                    std::fclose(fp);
                } else {
                    okf = false;
                }
            }
            if (okf) cu(cudaMemcpy(d_xnb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "force xn");
            else std::fprintf(stderr, "gate force-x: no cpu xn for layer %llu\n", (unsigned long long)il);
        }
    }
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    k_gate_f32_b<<<dim3((unsigned)n_exp, (unsigned)n), 256, 0, st>>>(L.gate, d_xnb, d_routerb, (int)e, (int)n_exp);
    k_moe_topk<<<(unsigned)n, 256, 0, st>>>(d_routerb, L.gbias, d_idxb, d_wb, (int)n_exp, (int)used,
                                            (float)g->expert_weights_scale, (int)g->expert_weights_norm);
    const int64_t pairs = (int64_t)n * used;
    const bool v2 = stage_v2_on();   // STRATA_NEMO_STAGE_V2=1: packed single H2D of the grouping block + arm/commit staging
    const size_t colq = (size_t)(e / 32) * 36;
    const size_t colq2 = (size_t)(ff / 32) * 36;
    static const bool prof_mo = std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr &&
                                std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    static const long kMoeTrack = 16;   // expert groups whose up/relu/down get their own events
    static double mgacc[7] = {0, 0, 0, 0, 0, 0, 0}, mhacc[7] = {0, 0, 0, 0, 0, 0, 0}, mgspan = 0.0;
    static long mtracked = 0;
    // the kernel curve is steep below T=256 (8.38 TF/s at T=64 against 14.66 at T=384), so a layer whose groups are
    // uneven costs time the average-T estimate hides; this histogram says which side of the cliff the real batches run
    static long long k_hist[5] = {0, 0, 0, 0, 0};   // k<64, 64..127, 128..255, 256..511, >=512
    static long long k_rows = 0, k_groups = 0, k_rows_b[5] = {0, 0, 0, 0, 0};
    static int k_min = 2147483647, k_max = 0;
    static int msamples = 0;
    int mslot = -1;
    if (prof_mo) {
        moe_ev.drain([&](const double* g, const double* h, int n) {
            if (n < 4) return;
            // slot layout: [pre-shared when the routing is async] gather | (up,relu,down) x tr | rest | accum | tail
            const int off = route_async_on() ? 1 : 0;
            const int tr = (n - 4 - off) / 3;
            if (off) { mgacc[6] += g[0]; mhacc[6] += h[0]; }   // the shared chain now runs before the host sort
            mgacc[0] += g[off]; mhacc[0] += h[off];
            for (int i = 0; i < tr; ++i) {
                mgacc[1] += g[off + 1 + 3 * i]; mhacc[1] += h[off + 1 + 3 * i];
                mgacc[2] += g[off + 2 + 3 * i]; mhacc[2] += h[off + 2 + 3 * i];
                mgacc[3] += g[off + 3 + 3 * i]; mhacc[3] += h[off + 3 + 3 * i];
            }
            mgacc[4] += g[off + 1 + 3 * tr]; mhacc[4] += h[off + 1 + 3 * tr];   // the groups after the tracked window
            mgacc[5] += g[off + 2 + 3 * tr]; mhacc[5] += h[off + 2 + 3 * tr];   // group accumulation
            if (!off) { mgacc[6] += g[3 + 3 * tr]; mhacc[6] += h[3 + 3 * tr]; } // shared expert + residual add
            double gs = 0.0;
            for (int i = 0; i < n; ++i) gs += g[i];
            mgspan += gs;
            mtracked += tr; ++msamples;
        });
        mslot = moe_ev.begin(st);
    }
    // the buckets follow the chronological slot order, not the argument: the shared chain runs before the group loop
    // in the async routing arm and after it in the serial one, and the labels must mean the same thing in both
    auto mm = [&](int) { if (mslot >= 0) moe_ev.mark(mslot, st); };
    // The shared chain reads d_xqb and writes d_moesb, none of which the grouped path touches, so it can occupy the
    // GPU while the host reads the expert ids back; the pinned copies keep the read-back off the compute stream, so
    // the wait covers gate+topk only instead of everything queued before it.
    const bool route_async = route_ready();
    if (route_async) {
        cu(cudaEventRecord(route_ev, st), "route ev");
        cu(cudaStreamWaitEvent(st_route, route_ev, 0), "route ev wait");
        cu(cudaMemcpyAsync(idx_pin, d_idxb, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, st_route), "idx d2h pin");
        cu(cudaEventRecord(route_d2h, st_route), "route d2h");
        tc_prefill_cols(L.up_shexp, d_xqb, d_ffb, n);
        k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                                   (int)(n * sff));
        tc_prefill_cols(L.down_shexp, d_xq2b, d_moesb, n);
        mm(6);
        cu(cudaEventSynchronize(route_d2h), "route d2h sync");
        std::memcpy(idx_host_b.data(), idx_pin, (size_t)pairs * sizeof(int));
    } else {
        cu(cudaMemcpyAsync(idx_host_b.data(), d_idxb, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
        sync();
    }
    // observe once per layer chunk (the alesha nc_engine.cu:1674 pattern): the GPU router's ids, before the
    // diagnostics below can overwrite idx_host_b
    if (live_on) gpolicy.observe((int)(il * n_exp), idx_host_b.data(), (int)pairs, (int)n, true);
    // diagnostic: MoE routing dump (STRATA_NEMOTRON_MOE_DUMP=DIR, STRATA_NEMOTRON_MOE_DUMP_LAYERS=24,27)
    if (const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP")) {
        if (*dd) {
            const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
            bool want = !ls || !*ls;
            if (ls && *ls) {
                for (const char* p = ls; *p;) {
                    char* ep = nullptr;
                    const long v = std::strtol(p, &ep, 10);
                    if (ep == p) break;
                    if (v == (long)il) want = true;
                    p = (*ep == ',') ? ep + 1 : ep;
                }
            }
            if (want) {
                std::vector<float> hr((size_t)n * (size_t)n_exp), hw((size_t)n * (size_t)used);
                std::vector<int> hi((size_t)n * (size_t)used);
                cu(cudaMemcpy(hr.data(), d_routerb, hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump router");
                cu(cudaMemcpy(hi.data(), d_idxb, hi.size() * sizeof(int), cudaMemcpyDeviceToHost), "mdump idx");
                cu(cudaMemcpy(hw.data(), d_wb, hw.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump w");
                auto wr = [&](const char* suf, const void* data, size_t bytes) {
                    char path[1024];
                    std::snprintf(path, sizeof path, "%s/gpu_l%02d_%s.bin", dd, (int)il, suf);
                    FILE* fp = std::fopen(path, "wb");
                    if (fp) { std::fwrite(data, 1, bytes, fp); std::fclose(fp); }
                };
                wr("router", hr.data(), hr.size() * sizeof(float));
                wr("idx", hi.data(), hi.size() * sizeof(int));
                wr("w", hw.data(), hw.size() * sizeof(float));
            }
        }
    }

    // diagnostic A: force the CPU router (indices + weights) for the listed layers, GPU expert math unchanged
    if (const char* fd = std::getenv("STRATA_NEMOTRON_MOE_FORCE_DIR")) {
        if (*fd) {
            const char* ls = std::getenv("STRATA_NEMOTRON_MOE_FORCE_LAYERS");
            bool want = !ls || !*ls;
            if (ls && *ls) {
                for (const char* p = ls; *p;) {
                    char* ep = nullptr;
                    const long v = std::strtol(p, &ep, 10);
                    if (ep == p) break;
                    if (v == (long)il) want = true;
                    p = (*ep == ',') ? ep + 1 : ep;
                }
            }
            if (want) {
                std::vector<float> hw((size_t)n * (size_t)used);
                bool okf = true;
                for (int i = 0; i < n && okf; ++i) {
                    char p1[1024], p2[1024];
                    std::snprintf(p1, sizeof p1, "%s/cpu_l%02d_p%d_idx.bin", fd, (int)il, i);
                    std::snprintf(p2, sizeof p2, "%s/cpu_l%02d_p%d_w.bin", fd, (int)il, i);
                    FILE* f1 = std::fopen(p1, "rb");
                    FILE* f2 = std::fopen(p2, "rb");
                    if (f1 && f2) {
                        okf = std::fread(idx_host_b.data() + (size_t)i * used, sizeof(int), (size_t)used, f1) == (size_t)used &&
                              std::fread(hw.data() + (size_t)i * used, sizeof(float), (size_t)used, f2) == (size_t)used;
                    } else {
                        okf = false;
                    }
                    if (f1) std::fclose(f1);
                    if (f2) std::fclose(f2);
                }
                if (okf) {
                    cu(cudaMemcpy(d_wb, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "force w");
                } else {
                    std::fprintf(stderr, "force-cpu routing: no dump for layer %llu\n", (unsigned long long)il);
                }
            }
        }
    }
    // group the (token, expert) pairs by expert: the grouped row r holds the original pair order[r], and
    // the expert groups are the runs of equal expert ids inside it. Counting sort over the n_exp buckets keeps
    // the stable order of std::stable_sort (pairs of an expert stay in pair order) at O(pairs).
    std::vector<int> cnt((size_t)n_exp + 1, 0);
    for (int64_t p = 0; p < pairs; ++p) cnt[(size_t)idx_host_b[(size_t)p] + 1]++;
    for (int64_t ex = 0; ex < n_exp; ++ex) cnt[(size_t)ex + 1] += cnt[(size_t)ex];
    // the grouped rows are runs of equal expert ids, and the pins are reused one layer later: the routing wait of
    // that layer happens before this sort writes them again, so no in-flight H2D can be overwritten. STAGE-V2
    // writes all three arrays into one pinned buffer and uploads them with a single H2D.
    int* lt = v2 ? route_pack_pin : (route_async ? list_pin : list_tok.data());
    int* op = v2 ? route_pack_pin + pairs : (route_async ? old_pin : old_pos.data());
    int* ip = v2 ? route_pack_pin + 2 * pairs : (route_async ? inv_pin : inv_pair.data());
    for (int64_t p = 0; p < pairs; ++p) {
        const int ex = idx_host_b[(size_t)p];
        const int r = cnt[(size_t)ex]++;
        lt[(size_t)r] = (int)(p / used);
        op[(size_t)r] = (int)p;
        ip[(size_t)p] = r;
    }
    if (v2) {
        cu(cudaMemcpyAsync(d_route3, route_pack_pin, (size_t)pairs * 3 * sizeof(int), cudaMemcpyHostToDevice, st),
           "route pack h2d");
    } else {
        cu(cudaMemcpyAsync(d_list_tok, lt, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "list tok");
        cu(cudaMemcpyAsync(d_old_pos, op, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "old pos");
        cu(cudaMemcpyAsync(d_inv_pair, ip, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "inv pair");
    }

    const double loop_t0 = prof_mo ? EvProf::now_ms() : 0.0;
    long ngrp = 0;
    const int gather_bpr = (int)((colq + 255) / 256);
    k_gather_cols<<<(unsigned)((size_t)pairs * (size_t)gather_bpr), 256, 0, st>>>((const uint8_t*)d_xqb, d_gxq,
                                                                                 v2 ? d_route3 : d_list_tok,
                                                                                 (int)pairs, (int)colq, gather_bpr);
    // a rejected launch used to be invisible here: the gather is the first kernel after the routing sort, so an
    // oversized grid left the previous group's columns in d_gxq and the layer produced plausible-looking garbage
    if (const cudaError_t le = cudaGetLastError(); le != cudaSuccess) {
        static bool warned_launch = false;
        if (!warned_launch) {
            warned_launch = true;
            std::fprintf(stderr, "nemotron gpu: moe batch %lld x %d gather launch failed: %s\n",
                         (long long)pairs, (int)used, cudaGetErrorString(le));
        }
    }
    mm(0);

    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    static const bool no_tc = std::getenv("STRATA_NEMOTRON_NO_TC") != nullptr;
    // the grouped rows are runs of equal expert ids in increasing ex and cnt holds the run ends, so the whole
    // expert sequence is known before the first upload — that is what lets the staging run ahead of the compute
    std::vector<int> g_ex;
    std::vector<int64_t> g_r0;
    g_ex.reserve((size_t)n_exp);
    g_r0.reserve((size_t)n_exp);
    for (int64_t ex = 0; ex < n_exp; ++ex) {
        const int64_t a = ex ? (int64_t)cnt[(size_t)ex - 1] : 0;
        if ((int64_t)cnt[(size_t)ex] > a) { g_ex.push_back((int)ex); g_r0.push_back(a); }
    }
    const int ngroups = (int)g_ex.size();
    // a prefetched slot may only be overwritten when it holds another layer's weights: with fewer slots than experts
    // the LRU would evict weights that the already queued kernels of this layer still read
    int depth = std::min(prefetch_depth(), kStage - 2);
    if (depth > 0 && n_slots < n_exp) {
        static bool warned_narrow = false;
        if (!warned_narrow) {
            std::fprintf(stderr, "nemotron gpu: %lld expert slots below %lld experts, slot prefetch disabled\n",
                         (long long)n_slots, (long long)n_exp);
            warned_narrow = true;
        }
        depth = 0;
    }
    std::vector<int> g_slot((size_t)ngroups, -1);
    std::vector<int64_t> g_job((size_t)ngroups, -1);
    std::vector<uint8_t> g_pend;   // STAGE-V2: fresh groups whose copy Round deferred - serialized at consumption
    if (v2 && depth > 0) {
        round.begin(std::min(depth, ngroups));
        g_pend.assign((size_t)ngroups, 0);
    }
    int pf = 0;
    for (int gi = 0; gi < ngroups; ++gi) {
        while (pf < ngroups && pf <= gi + depth) {
            bool fresh = false;
            g_slot[(size_t)pf] = slot_reserve(il, g_ex[(size_t)pf], &fresh);
            if (fresh) {
                if (!g_pend.empty() && !round.eligible()) g_pend[(size_t)pf] = 1;
                else g_job[(size_t)pf] = slot_publish(il, g_ex[(size_t)pf], g_slot[(size_t)pf]);
            }
            ++pf;
        }
        const int64_t r0 = g_r0[(size_t)gi];
        const int64_t r1 = gi + 1 < ngroups ? g_r0[(size_t)gi + 1] : pairs;
        const int64_t k = r1 - r0;
        if (prof_mo) {
            static const int kBEdges[] = {64, 128, 256, 512};
            int b = 0;
            while (b < 4 && k >= kBEdges[b]) ++b;
            ++k_hist[b];
            k_rows_b[b] += (long long)k;
            k_rows += (long long)k;
            ++k_groups;
            k_min = std::min(k_min, (int)k);
            k_max = std::max(k_max, (int)k);
        }
        const int64_t off = r0;
        const int sl = g_slot[(size_t)gi];
        if (!g_pend.empty() && g_pend[(size_t)gi]) {
            g_job[(size_t)gi] = slot_publish(il, g_ex[(size_t)gi], sl);
            slot_finish(sl, g_job[(size_t)gi]);
        } else if (g_job[(size_t)gi] >= 0) {
            if (v2) slot_commit(sl, g_job[(size_t)gi]);
            else slot_finish(sl, g_job[(size_t)gi]);
        }
        const uint8_t* slot = d_slots + (size_t)sl * (size_t)slot_bytes;
        const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
        const auto st_up = strata::kernels::dense_i8_tc_prefill_from_q8(
            d_gxq + (size_t)off * colq, (int)lw.ffn_up_exps->type, slot, d_gff + (size_t)off * (size_t)ff, k, ff, e, ff, 0.0f, st);
        if (std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr && st_up != strata::kernels::DenseI8PrefillStatus::Submitted) {
            static int fb_up_n = 0;
            if (fb_up_n++ < 5) {
                std::printf("UP fallback: status=%d k=%lld type=%d\n", (int)st_up, (long long)k, (int)lw.ffn_up_exps->type);
                std::fflush(stdout);
            }
        }
        if (no_tc || st_up != strata::kernels::DenseI8PrefillStatus::Submitted) {
            for (int64_t r = 0; r < k; ++r)
                strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot,
                                             d_gxq + (size_t)(off + r) * colq, d_gff + (size_t)(off + r) * (size_t)ff,
                                             (int)e, (int)ff, 1, st);
        }
        const bool mtrack = mslot >= 0 && ngrp < kMoeTrack;
        if (mtrack) mm(2);
        k_relu_sqr_quantize_q8_1<<<(unsigned)(((size_t)k * (size_t)ff + 255) / 256), 256, 0, st>>>(
            d_gff + (size_t)off * (size_t)ff, reinterpret_cast<NemQ81*>(d_gxq2 + (size_t)off * colq2), (int)(k * ff));
        if (mtrack) mm(1);
        const auto st_dn = strata::kernels::dense_i8_tc_prefill_from_q8(
            d_gxq2 + (size_t)off * colq2, (int)lw.ffn_down_exps->type, dn_ptr, d_ge + (size_t)off * (size_t)e, k, e, ff, e, 0.0f, st);
        if (no_tc || st_dn != strata::kernels::DenseI8PrefillStatus::Submitted) {
            for (int64_t r = 0; r < k; ++r)
                strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr,
                                             d_gxq2 + (size_t)(off + r) * colq2, d_ge + (size_t)(off + r) * (size_t)e,
                                             (int)ff, (int)e, 1, st);
        }
        if (mtrack) mm(3);
        if (prof_mo) ++ngrp;
    }
                                // the grouped rows go back into the original (token, top-k) pair order, so the proven accumulation
    // (shared expert + weighted expert rows) can be reused unchanged
    mm(5);
    k_moe_group_accum<<<dim3((unsigned)((e + 255) / 256), (unsigned)n), 256, 0, st>>>(d_ge, v2 ? d_route3 + 2 * pairs : d_inv_pair,
                                                                                     d_wb, d_xb, (int)used, (int)e);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_xb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump moexb1");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_moexb1.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    mm(4);
    if (!route_async) {
        tc_prefill_cols(L.up_shexp, d_xqb, d_ffb, n);
        k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                               (int)(n * sff));
        tc_prefill_cols(L.down_shexp, d_xq2b, d_moesb, n);
    }
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_moesb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump shared");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_shared.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_moesb, (int)(n * e));
    mm(9);
    if (prof_mo) {
        static int mwin = 0;
        static double w_loop = 0.0, p_slot = 0.0, p_stage = 0.0, p_copy = 0.0, p_dma = 0.0, p_sw = 0.0;
        static long long w_groups = 0, p_bytes = 0;
        w_loop += EvProf::now_ms() - loop_t0;
        w_groups += ngrp;
        if (++mwin % 23 == 0 && msamples) {
            const double d = (double)msamples, wd = (double)mwin;
            std::printf("moe gpu ms/batch: gather=%.1f up+slot=%.1f relu=%.1f down=%.1f rest=%.1f accum=%.1f shared=%.1f "
                        "| span=%.1f  (%d samples, %.1f of %.1f groups tracked)\n",
                        mgacc[0] / d, mgacc[1] / d, mgacc[2] / d, mgacc[3] / d, mgacc[4] / d, mgacc[5] / d, mgacc[6] / d,
                        mgspan / d, msamples, (double)mtracked / d, (double)w_groups / wd);
            std::printf("moe host ms/batch: gather=%.1f up+slot=%.1f relu=%.1f down=%.1f rest=%.1f accum=%.1f shared=%.1f "
                        "| loop=%.1f\n",
                        mhacc[0] / d, mhacc[1] / d, mhacc[2] / d, mhacc[3] / d, mhacc[4] / d, mhacc[5] / d, mhacc[6] / d,
                        w_loop / wd);
            std::printf("moe staging ms/batch: slot_host=%.1f stage_wait=%.1f copy_wait=%.1f dma_enq=%.1f stream_wait=%.1f "
                        "| h2d=%.2f GB\n",
                        (slot_host_ms - p_slot) / wd, (stage_wait_ms - p_stage) / wd, (copy_wait_ms - p_copy) / wd,
                        (dma_enq_ms - p_dma) / wd, (stream_wait_ms - p_sw) / wd,
                        (double)(staged_bytes - p_bytes) / (wd * 1073741824.0));
            const double mean_k = k_groups ? (double)k_rows / (double)k_groups : 0.0;
            std::printf("moe group k: %lld groups, mean %.0f, min %d, max %d, buckets <64/%lld 64-127/%lld "
                        "128-255/%lld 256-511/%lld >=512/%lld\n",
                        k_groups, mean_k, k_min == 2147483647 ? 0 : k_min, k_max,
                        k_hist[0], k_hist[1], k_hist[2], k_hist[3], k_hist[4]);
            std::printf("moe group rows: %lld%% in k<64, %lld%% in 64-127, %lld%% in 128-255, %lld%% in 256-511, "
                        "%lld%% in >=512\n",
                        k_rows ? 100 * k_rows_b[0] / k_rows : 0, k_rows ? 100 * k_rows_b[1] / k_rows : 0,
                        k_rows ? 100 * k_rows_b[2] / k_rows : 0, k_rows ? 100 * k_rows_b[3] / k_rows : 0,
                        k_rows ? 100 * k_rows_b[4] / k_rows : 0);
            std::fflush(stdout);
            p_slot = slot_host_ms; p_stage = stage_wait_ms; p_copy = copy_wait_ms; p_dma = dma_enq_ms; p_sw = stream_wait_ms;
            p_bytes = staged_bytes;
            for (int k = 0; k < 7; ++k) { mgacc[k] = 0.0; mhacc[k] = 0.0; }
            mgspan = 0.0; mtracked = 0; msamples = 0; mwin = 0; w_loop = 0.0; w_groups = 0;
            k_rows = 0; k_groups = 0; k_min = 2147483647; k_max = 0;
            for (int b = 0; b < 5; ++b) { k_hist[b] = 0; k_rows_b[b] = 0; }
        }
    }
    }
}  // namespace strata::nemotron
