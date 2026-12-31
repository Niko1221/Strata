// gpu: decode MoE - the router read-back, the VRAM slot round, the CPU lane and the dynamic-k path

#include "internal.hpp"
#include "cpu_lane.hpp"
#include "kernels_moe.cuh"
#include "kernels_dynk.cuh"

namespace strata::nemotron {

void GpuForward::Impl::moe_row(uint64_t il, const float* xn, const uint8_t* xq, float* xrow) {
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;
    // STRATA_NEMOTRON_MOE_PROF=1: decode MoE phase timers per step (gate+route+sync, hit mmvq, miss load+mmvq, shared)
    static const bool mprof = std::getenv("STRATA_NEMOTRON_MOE_PROF") != nullptr;
    static double mp_gate = 0, mp_hits = 0, mp_miss = 0, mp_sh = 0;
    static long mp_n = 0, mp_since = 0, mp_hit_n = 0, mp_miss_n = 0;
    static uint64_t mp_hc_h = 0, mp_hc_m = 0;
    static long mp_lf = 0, mp_lt = 0;   // lane rank counters of the last printed step
    auto mp_now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mp_t = mprof ? mp_now() : 0.0;

    k_gate_f32<<<(unsigned)n_exp, 256, 0, st>>>(L.gate, xn, d_router, (int)e, (int)n_exp);
    static const bool dynk = dynk_on();
    if (dynk) {   // one kernel, one read-back: [k_eff | used ids | used weights | the kept mass]
        k_moe_topk_dk<<<1, 256, 0, st>>>(d_router, L.gbias, d_route, d_w, (int)n_exp, (int)used,
                                         (float)g->expert_weights_scale, (int)g->expert_weights_norm,
                                         dynk_keep(), dynk_theta());
        cu(cudaMemcpyAsync(route_host.data(), d_route, ((size_t)used * 2 + 2) * sizeof(int),
                           cudaMemcpyDeviceToHost, st), "route d2h");
    } else {
        k_moe_topk<<<1, 256, 0, st>>>(d_router, L.gbias, d_idx, d_w, (int)n_exp, (int)used, (float)g->expert_weights_scale,
                                      (int)g->expert_weights_norm);
        cu(cudaMemcpyAsync(idx_host.data(), d_idx, (size_t)used * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
        // the lane mass gate reads the weights on the host; with dynk they already ride in the route packet
        if (cpu_lane::enabled())
            cu(cudaMemcpyAsync(w_host.data(), d_w, (size_t)used * sizeof(float), cudaMemcpyDeviceToHost, st), "lane w d2h");
    }
    const bool clane = cpu_lane::enabled();
    if (clane) cu(cudaMemcpyAsync(cpu_lane::host_x(), xn, (size_t)e * sizeof(float), cudaMemcpyDeviceToHost, st), "cpu lane x d2h");
    sync();
    if (mprof) { mp_gate += mp_now() - mp_t; mp_t = mp_now(); }
    const int ku = dynk ? route_host[0] : (int)used;      // the experts this token actually gets
    const int* idxs = dynk ? route_host.data() + 1 : idx_host.data();
    // the weight of the i-th expert of this row: the lane mass gate picks its truncated experts from it
    const float* wvs = dynk ? reinterpret_cast<const float*>(route_host.data() + 1 + used) : w_host.data();
    float mass = 0.0f;   // the total router weight of the row: the lane gate compares each expert with its mean
    for (int i = 0; i < ku; ++i) mass += wvs[i];
    static long dk_light = 0, dk_all = 0;
    static int dk_hist[11] = {};   // deciles of the mass the first `keep` ranks carry
    if (dynk) {
        ++dk_all;
        const float fr = *reinterpret_cast<const float*>(route_host.data() + 1 + used * 2);
        ++dk_hist[fr <= 0.0f ? 0 : (fr >= 1.0f ? 10 : (int)(fr * 10.0f))];
        if (ku < (int)used) ++dk_light;
    }
    // STRATA_NEMOTRON_ROUTE_LOG=path: one line "layer ex ex ex ex ex ex" per decode MoE layer (router analysis)
    static const char* rlog = std::getenv("STRATA_NEMOTRON_ROUTE_LOG");
    static FILE* rfp = nullptr;
    static bool rl_open = false;
    if (rlog && !rl_open) {
        rl_open = true;
        rfp = std::fopen(rlog, "w");
    }
    if (rfp) {
        std::fprintf(rfp, "%llu", (unsigned long long)il);
        for (int64_t i = 0; i < ku; ++i) std::fprintf(rfp, " %d", idxs[i]);
        std::fputc('\n', rfp);
    }
    if (live_on) gpolicy.observe((int)(il * n_exp), idxs, ku, 1, false);
    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    // hits first: their mmvq runs on the GPU while the host copies the missed experts and queues their DMA.  The
    // misses are published as a batch, so all four workers start on them before the first hit kernel is enqueued.
    int cpu_i[16];
    int nc = 0;
    {
        int hit_i[16], miss_i[16];
        int dslot[16];
        int64_t djob[16];
        int cpu_ex[16];
        float cpu_w[16];
        const bool pf = n_slots >= n_exp;
        int nh = 0, nm = 0;
        for (int64_t i = 0; i < ku; ++i) {
            bool fresh = false;
            const int ex = idxs[i];
            if (clane) {   // a miss the CPU lane takes reserves no VRAM slot: no copy workers, no H2D of the weights
                const int key = (int)il * (int)n_exp + ex;
                if (slot_map.find(key) == slot_map.end() && cpu_lane::take_miss((int)il, ex)) {
                    ++heat[(size_t)key];
                    ++misses;
                    cpu_i[nc] = (int)i;
                    cpu_ex[nc] = ex;
                    cpu_w[nc] = wvs[i];
                    ++nc;
                    continue;
                }
            }
            dslot[i] = slot_reserve(il, ex, &fresh);
            if (!fresh) hit_i[nh++] = (int)i;
            else {
                djob[i] = pf ? slot_publish(il, ex, dslot[i]) : -1;
                miss_i[nm++] = (int)i;
            }
        }
        if (nc) cpu_lane::submit(il, cpu_ex, nc, cpu_w, mass, ku);
        if (mprof) { mp_hit_n += nh; mp_miss_n += nm; }
        for (int pass = 0; pass < 2; ++pass) {
            const int cnt = pass == 0 ? nh : nm;
            const int* lst = pass == 0 ? hit_i : miss_i;
            const double mp_p = mprof ? mp_now() : 0.0;
            for (int q = 0; q < cnt; ++q) {
                const int64_t i = (int64_t)lst[q];
                const int s = dslot[i];
                if (pass) {   // only the misses upload; their staging started during the hit kernels when slots allow
                    if (djob[i] < 0) djob[i] = slot_publish(il, idxs[i], s);
                    slot_finish(s, djob[i]);
                }
                const uint8_t* slot = d_slots + (size_t)s * (size_t)slot_bytes;
                const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
                strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot, xq, d_ff, (int)e, (int)ff, 1, st);
                k_relu_sqr_quantize_q8_1<<<(unsigned)((ff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)ff);
                strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr, d_xq2, d_moe_out + (size_t)i * (size_t)e,
                                             (int)ff, (int)e, 1, st);
            }
            if (mprof) { sync(); (pass == 0 ? mp_hits : mp_miss) += mp_now() - mp_p; }
        }
    }
    // shared expert: up_shexp -> relu^2 -> down_shexp; it runs before the CPU wait so the GPU computes the
    // shared path while the CPU pool counts the misses of this layer
    if (mprof) mp_t = mp_now();
    strata::kernels::native_mmvq(L.up_shexp.type, L.up_shexp.w, xq, d_ff, (int)e, (int)sff, 1, st);
    k_relu_sqr_quantize_q8_1<<<(unsigned)((sff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)sff);
    strata::kernels::native_mmvq(L.down_shexp.type, L.down_shexp.w, d_xq2, d_moe_out + (size_t)used * (size_t)e,
                                 (int)sff, (int)e, 1, st);
    if (nc) {   // the CPU results join d_moe_out before the fixed-order accumulate
        cpu_lane::wait();
        for (int k = 0; k < nc; ++k)
            cu(cudaMemcpyAsync(d_moe_out + (size_t)cpu_i[k] * (size_t)e, cpu_lane::out(k),
                               (size_t)e * sizeof(float), cudaMemcpyHostToDevice, st), "cpu lane out h2d");
    }
    if (dynk) k_moe_accum_dk<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_moe_out, d_moe_out + (size_t)used * (size_t)e, d_w, xrow, ku, (int)e);
    else k_moe_accum<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_moe_out, d_w, xrow, (int)used, (int)e);
    if (mprof) {
        sync();
        mp_sh += mp_now() - mp_t;
        ++mp_n;
        if (++mp_since == 23) {   // 23 MoE layers per decode step
            mp_since = 0;
            long lane_f = 0, lane_t = 0;
            double lane_mm = 0.0, lane_mn = 0.0;
            cpu_lane::rank_counts(lane_f, lane_t, lane_mm, lane_mn);
            std::printf("moe prof per step (ms): gate+route+sync %.2f hits %.2f misses %.2f shared %.2f | slots hit %ld miss %ld; pinned cache hit %llu miss %llu; dynk light %ld/%ld; lane rank full %ld trunc %ld; lane mass share mean %.3f min %.3f\n",
                        mp_gate, mp_hits, mp_miss, mp_sh, mp_hit_n, mp_miss_n,
                        (unsigned long long)(hc_hits - mp_hc_h), (unsigned long long)(hc_misses - mp_hc_m),
                        dk_light, dk_all, lane_f - mp_lf, lane_t - mp_lt, lane_mm, lane_mn);
            mp_lf = lane_f;
            mp_lt = lane_t;
            std::fflush(stdout);
            if (dynk) {   // where the top-keep mass of the light-token test sits, per decile
                std::printf("dynk keep %d mass deciles:", dynk_keep());
                for (int b = 0; b < 11; ++b) std::printf(" %d", dk_hist[b]);
                std::printf(" of %ld\n", dk_all);
            }
            mp_gate = mp_hits = mp_miss = mp_sh = 0;
            mp_hit_n = mp_miss_n = 0;
            mp_hc_h = hc_hits;
            mp_hc_m = hc_misses;
        }
    }
}

void GpuForward::Impl::moe(uint64_t il) {
    ++slot_epoch;   // the slots this layer reserves or hits stay protected from eviction until its kernels drained
    moe_row(il, d_xn, (const uint8_t*)d_xq, d_x);
}

}  // namespace strata::nemotron
