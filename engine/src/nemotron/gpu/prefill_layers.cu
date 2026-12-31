// gpu: batched prefill - mamba_batch and attn_batch

#include "internal.hpp"
#include "fa.cuh"
#include "sparse_fa.cuh"
#include "kernels_attn.cuh"
#include "kernels_moe.cuh"
#include "kernels_mamba.cuh"

namespace strata::nemotron {


// ---------------------------------------------------------------- batched prefill (up to kMaxBatch tokens per call)
void GpuForward::Impl::mamba_batch(uint64_t il, int n) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t d_inner = (int64_t)g->ssm_inner;
    const int64_t d_state = (int64_t)g->ssm_state;
    const int64_t n_group = (int64_t)g->ssm_group;
    const int64_t n_head = (int64_t)g->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
    const int64_t gs = d_inner / n_group;

    static const bool prof_m = std::getenv("STRATA_NEMOTRON_PROF_MAMBA") != nullptr &&
                               std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    static double gacc[7] = {0, 0, 0, 0, 0, 0, 0}, hacc[7] = {0, 0, 0, 0, 0, 0, 0};
    static int msample = 0, mbatch = 0;
    int ms = -1;
    if (prof_m) {
        mamba_ev.drain([&](const double* g, const double* h, int n) {
            for (int k = 0; k < 7 && k < n; ++k) { gacc[k] += g[k]; hacc[k] += h[k]; }
            ++msample;
        });
        ms = mamba_ev.begin(st);
    }
    auto pm = [&](int) { if (ms >= 0) mamba_ev.mark(ms, st); };
    pm(-1);
    tc_prefill_cols(L.ssm_in, d_xqb, d_projb, n);
    pm(0);
    k_mamba_conv_b<<<(unsigned)((conv_dim + 255) / 256), 256, 0, st>>>(d_projb, L.cw, L.cb, L.conv_st, d_xbcm, n, (int)d_inner,
                                                                     (int)conv_dim, (int)d_conv, (int)d_in_proj);
    pm(1);
    if (d_state == 128 && head_dim * 8 <= 1024) {
        k_mamba_scan_b_128<<<(unsigned)n_head, (unsigned)(head_dim * 8), 0, st>>>(d_projb, d_xbcm, L.dt_b, L.A, L.D, L.ssm_st, d_attnb,
                                                                              n, (int)n_head, (int)head_dim, (int)n_group,
                                                                              (int)(d_inner + conv_dim), (int)d_inner,
                                                                              (int)(d_inner + n_group * d_state), (int)d_in_proj,
                                                                              (int)conv_dim);
    } else {
        k_mamba_scan_b<<<(unsigned)n_head, (unsigned)(head_dim * 16), 0, st>>>(d_projb, d_xbcm, L.dt_b, L.A, L.D, L.ssm_st, d_attnb, n,
                                                                      (int)n_head, (int)head_dim, (int)d_state, (int)n_group,
                                                                      (int)(d_inner + conv_dim), (int)d_inner,
                                                                      (int)(d_inner + n_group * d_state), (int)d_in_proj,
                                                                      (int)conv_dim);
    }
    pm(2);
    k_mamba_norm_b<<<dim3((unsigned)n_group, (unsigned)n), (unsigned)gs, 0, st>>>(d_projb, d_attnb, L.nw, d_ynormb, n,
                                                                                (int)d_inner, (int)gs, (float)g->eps,
                                                                                (int)d_in_proj);
    pm(3);
    strata::kernels::quantize_q8_1_rows(d_ynormb, n, d_inner, d_xqb, st);
    pm(4);
    tc_prefill_cols(L.ssm_out, d_xqb, d_yb, n);
    pm(5);
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_yb, (int)(n * e));
    pm(7);
    if (prof_m && ++mbatch % 23 == 0 && msample) {
        const double d = (double)msample;
        std::printf("mamba gpu ms/batch: in=%.1f conv=%.1f scan=%.1f norm=%.1f quant=%.1f out=%.1f add=%.1f (%d samples)\n",
                    gacc[0] / d, gacc[1] / d, gacc[2] / d, gacc[3] / d, gacc[4] / d, gacc[5] / d, gacc[6] / d, msample);
        std::printf("mamba host ms/batch: in=%.1f conv=%.1f scan=%.1f norm=%.1f quant=%.1f out=%.1f add=%.1f\n",
                    hacc[0] / d, hacc[1] / d, hacc[2] / d, hacc[3] / d, hacc[4] / d, hacc[5] / d, hacc[6] / d);
        std::fflush(stdout);
        for (int k = 0; k < 7; ++k) { gacc[k] = 0.0; hacc[k] = 0.0; }
        msample = 0;
    }
}

void GpuForward::Impl::attn_batch(uint64_t il, int n) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const int64_t qdim = n_head * klen;
    const int as = (int)L.attn_slot;
    const bool kv8 = kv8_slot[(size_t)as] != 0;
    const int ksl = kv8 ? (cur_seq * kv8_n + kv8_ord[(size_t)as]) : (cur_seq * kv16_n + kv16_ord[(size_t)as]);
    __half* kc = kv8 ? nullptr : d_kc + (size_t)ksl * (size_t)kv_stride;
    __half* vc = kv8 ? nullptr : d_vc + (size_t)ksl * (size_t)kv_stride;
    uint8_t* kc8 = kv8 ? d_kc8 + (size_t)ksl * (size_t)kv_stride : nullptr;
    uint8_t* vc8 = kv8 ? d_vc8 + (size_t)ksl * (size_t)kv_stride : nullptr;
    __half* ksc = kv8 ? d_ksc + (size_t)ksl * (size_t)max_ctx * (size_t)kvh : nullptr;
    __half* vsc = kv8 ? d_vsc + (size_t)ksl * (size_t)max_ctx * (size_t)kvh : nullptr;

    mmvq_cols(L.aq, d_xqb, d_qb, n);
    mmvq_cols(L.ak, d_xqb, d_kb, n);
    mmvq_cols(L.av, d_xqb, d_vb, n);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            auto dmp = [&](const void* src, size_t count, const char* suf) {
                std::vector<float> h(count);
                cu(cudaMemcpy(h.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost), "ldump qkv");
                char path[1024];
                std::snprintf(path, sizeof path, "%s/gpu_l%02d_%s.bin", dd, (int)il, suf);
                FILE* fp = std::fopen(path, "wb");
                if (fp) { std::fwrite(h.data(), sizeof(float), count, fp); std::fclose(fp); }
            };
            dmp(d_xnb, (size_t)n * (size_t)e, "attn_xn");
            dmp(d_qb, (size_t)n * (size_t)qdim, "attn_q");
            dmp(d_kb, (size_t)n * (size_t)kvd, "attn_k");
            dmp(d_vb, (size_t)n * (size_t)kvd, "attn_v");
        }
    }
    if (kv8) {
        k_kv_store8_b<<<dim3((unsigned)n, (unsigned)kvh), 128, 0, st>>>(d_kb, d_vb, kc8 + (size_t)pos * (size_t)kvd,
                                                                        vc8 + (size_t)pos * (size_t)kvd,
                                                                        ksc + (size_t)pos * (size_t)kvh,
                                                                        vsc + (size_t)pos * (size_t)kvh, (int)kvd, (int)klen);
    } else {
        const size_t total = (size_t)n * (size_t)kvd;
        k_kv_store_b<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(d_kb, d_vb, kc + (size_t)pos * (size_t)kvd,
                                                                      vc + (size_t)pos * (size_t)kvd, (int)kvd, n);
    }
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    // the TC flash-attention kernel wants the visible prefix packed by KV head
    {
        const int P = pos + n;
        const int pack_elems = (int)kvh * P * (int)klen;
        const unsigned pg = (unsigned)((pack_elems + 255) / 256);
        const int qelems = n * (int)qdim;
        const bool fa_on = std::getenv("STRATA_NEMOTRON_NO_FA") == nullptr;
        if (fa_on && !d_kpack) {
            // the decode-sized batch_set freed the pack buffers (see batch_set): a short step_many re-makes them
            int64_t kv_max = 1;
            for (size_t k2 = 0; k2 < g->kv_heads.size(); ++k2)
                if ((int64_t)g->kv_heads[k2] > kv_max) kv_max = (int64_t)g->kv_heads[k2];
            cu(cudaMalloc((void**)&d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->value_len * sizeof(__half)), "d_vpack");
        }
        if (fa_on) {
            if (kv8) {
                k_pack_kv8<<<pg, 256, 0, st>>>(kc8, ksc, d_kpack, (int)kvd, (int)kvh, (int)klen, P);
                k_pack_kv8<<<pg, 256, 0, st>>>(vc8, vsc, d_vpack, (int)kvd, (int)kvh, (int)vlen, P);
            } else {
                k_pack_kv<<<pg, 256, 0, st>>>(kc, d_kpack, (int)kvd, (int)kvh, (int)klen, P);
                k_pack_kv<<<pg, 256, 0, st>>>(vc, d_vpack, (int)kvd, (int)kvh, (int)vlen, P);
            }
            k_f32_to_f16<<<(unsigned)((qelems + 255) / 256), 256, 0, st>>>(d_qb, d_qh, qelems);
        }
        static const nemofa::Variant fa_tile = [] {
            // STRATA_NEMO_F16LO wins over STRATA_NEMOTRON_FA_TILE: the residual-softmax tile is the only variant
            // that carries a lo mirror, and it is off unless this is set to 1
            if (const char* fl = std::getenv("STRATA_NEMO_F16LO")) {
                if (std::strcmp(fl, "1") == 0) return nemofa::k4x32lo;
            }
            const char* fv = std::getenv("STRATA_NEMOTRON_FA_TILE");
            // 4x32 over 16x32, measured 2026-12-18 on two rounds each: 200k prefill 895.8 vs 831.9 tok/s, 32k plain
            // 1265.7 vs 1232.9. 4x32 takes 41 216 B of shared per 256-thread block against 98 816 B for the single
            // 1024-thread 16x32 block, so two blocks stay resident on an SM and one covers the other's slice barriers.
            if (!fv) return nemofa::k4x32;
            if (std::strcmp(fv, "8x32") == 0) return nemofa::k8x32;
            if (std::strcmp(fv, "8x64") == 0) return nemofa::k8x64;
            if (std::strcmp(fv, "4x32") == 0) return nemofa::k4x32;
            if (std::strcmp(fv, "4x64") == 0) return nemofa::k4x64;
            if (std::strcmp(fv, "16x16") == 0) return nemofa::k16x16;
            if (std::strcmp(fv, "12x64") == 0) return nemofa::k12x64;
            if (std::strcmp(fv, "8x16") == 0) return nemofa::k8x16;
            if (std::strcmp(fv, "4x16") == 0) return nemofa::k4x16;
            if (std::strcmp(fv, "2x32") == 0) return nemofa::k2x32;
            return nemofa::k16x32;
        }();
        nemofa::Shape fsh;
        const bool fsh_ok = nemofa::nemofa_shape(fa_tile, n, (int)kvh, &fsh);
        const dim3 grid = fsh.grid, block = fsh.block;
        static unsigned long long* d_faprof = nullptr;
        static unsigned long long* h_faprof = nullptr;   // pinned: the counters are fetched without a stream sync
        static cudaEvent_t fa_ev = nullptr;
        static bool fa_pending = false;
        static const bool fa_prof = std::getenv("STRATA_NEMOTRON_FA_PROF") != nullptr &&
                                    std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
        unsigned long long* fa_counters = nullptr;
        if (fa_prof) {
            if (fa_pending && cudaEventQuery(fa_ev) == cudaSuccess) {
                fa_pending = false;
                unsigned long long hp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                std::memcpy(hp, h_faprof, sizeof hp);
                const double ft = (double)(hp[0] + hp[1] + hp[2] + hp[3] + hp[4]) + 1.0;
                std::printf("fa prof n=%d P=%d: Kload %.1f%% QK %.1f%% Vload %.1f%% softmax %.1f%% PV %.1f%%\n", n, P,
                            100.0 * hp[0] / ft, 100.0 * hp[1] / ft, 100.0 * hp[2] / ft, 100.0 * hp[3] / ft,
                            100.0 * hp[4] / ft);
                std::fflush(stdout);
            }
            if (!fa_pending) {
                if (!d_faprof) {
                    cu(cudaMalloc((void**)&d_faprof, 8 * sizeof(unsigned long long)), "fa prof");
                    cu(cudaHostAlloc((void**)&h_faprof, 8 * sizeof(unsigned long long), cudaHostAllocDefault), "fa prof pin");
                    cu(cudaEventCreate(&fa_ev), "fa prof ev");
                }
                cu(cudaMemsetAsync(d_faprof, 0, 8 * sizeof(unsigned long long), st), "fa prof zero");
                fa_counters = d_faprof;
            }
        }
        // W9 SPARSE-NEMO: with STRATA_NEMO_SPARSE = k and a prefix past kSparseMinP the row blocks walk only
        // their selected blocks; any refusal (geometry, tile, shape, device) keeps the dense launch below
        bool ok = false;
        if (fa_on && fsh_ok) {
            const int stopk = nemosparse::sparse_topk();
            if (stopk > 0 && P > nemosparse::kSparseMinP) {
                if (!d_kpool)
                    cu(cudaMalloc((void**)&d_kpool,
                                        (size_t)nemosparse::kSparseMaxNb * 2 * (size_t)g->key_len * sizeof(__half)),
                       "d_kpool");
                const int qs_row = nemosparse::tile_qs(fa_tile);
                const int blist_stride = stopk + nemosparse::kSparseWin;
                if (!d_blist) {
                    const size_t rows = (size_t)((batch_cap + qs_row - 1) / qs_row) * 2;
                    cu(cudaMalloc((void**)&d_blist, rows * (size_t)blist_stride * sizeof(int)), "d_blist");
                }
                ok = nemosparse::nemosparse_launch(grid, block, st, d_qh, d_kpack, d_vpack, d_attnb, n, P, pos,
                                                   (int)n_head, (int)kvh, (int)klen, (int)max_ctx, kq_scale,
                                                   fa_tile, stopk, d_kpool, d_blist, blist_stride, fa_counters);
            }
        }
        if (!ok && fa_on && fsh_ok)
            ok = nemofa::nemofa_launch(grid, block, st, d_qh, d_kpack, d_vpack, d_attnb, n, P, pos,
                                       (int)n_head, (int)kvh, (int)klen, (int)max_ctx, kq_scale,
                                       fa_tile, fa_counters);
        if (fa_counters && ok) {
            cu(cudaMemcpyAsync(h_faprof, d_faprof, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st), "fa prof d2h");
            cu(cudaEventRecord(fa_ev, st), "fa prof ev");
            fa_pending = true;
        }
        if (!ok && kv8) throw std::runtime_error("nemotron gpu: KV fp8 needs the flash-attention prefill path");
        if (!ok) {
            // the kernel could not serve this geometry: the per-token path stays as the fallback
            for (int i = 0; i < n; ++i) {
                const int64_t n_pos = pos + i + 1;
                const unsigned tb = (unsigned)((n_pos + 127) / 128);
                k_attn_scores<<<dim3((unsigned)n_head, tb), 128, 0, st>>>(d_qb + (size_t)i * (size_t)qdim, kc, d_scores, (int)n_head,
                                                                  (int)kvh, (int)klen, (int)n_pos, kq_scale);
                k_attn_softmax<<<(unsigned)n_head, 256, 0, st>>>(d_scores, (int)n_pos, (int)n_head);
                k_attn_out<<<(unsigned)n_head, (unsigned)vlen, 0, st>>>(d_scores, vc, d_attnb + (size_t)i * (size_t)(n_head * vlen),
                                                               (int)n_head, (int)kvh, (int)vlen, (int)n_pos);
            }
        }
    }
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            const size_t cnt = (size_t)n * (size_t)(n_head * vlen);
            std::vector<float> h(cnt);
            cu(cudaMemcpy(h.data(), d_attnb, cnt * sizeof(float), cudaMemcpyDeviceToHost), "ldump pv");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_attn_pv.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), cnt, fp); std::fclose(fp); }
        }
    }
    strata::kernels::quantize_q8_1_rows(d_attnb, n, n_head * vlen, d_xqb, st);
    mmvq_cols(L.ao, d_xqb, d_yb, n);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_yb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump attnout");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_attnout.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_yb, (int)(n * e));
}
}  // namespace strata::nemotron
