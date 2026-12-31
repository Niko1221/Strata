// gpu: decode path - layer mamba/attn/moe, reset, step, step_many

#include "internal.hpp"
#include "cpu_lane.hpp"
#include "fa.cuh"
#include "kernels_attn.cuh"
#include "kernels_moe.cuh"
#include "kernels_mamba.cuh"

namespace strata::nemotron {

void GpuForward::Impl::mamba_row(uint64_t il, const uint8_t* xq, float* xrow) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t d_inner = (int64_t)g->ssm_inner;
    const int64_t d_state = (int64_t)g->ssm_state;
    const int64_t n_group = (int64_t)g->ssm_group;
    const int64_t n_head = (int64_t)g->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t gs = d_inner / n_group;

    strata::kernels::native_mmvq(L.ssm_in.type, L.ssm_in.w, xq, d_proj, (int)L.ssm_in.n_in, (int)L.ssm_in.n_out, 1, st);
    k_mamba_conv<<<(unsigned)((conv_dim + 255) / 256), 256, 0, st>>>(d_proj, L.cw, L.cb, L.conv_st, d_xbc, (int)d_inner,
                                                                    (int)conv_dim, (int)d_conv);
    k_mamba_scan<<<(unsigned)n_head, (unsigned)head_dim, 0, st>>>(d_proj, d_xbc, L.dt_b, L.A, L.D, L.ssm_st, d_yraw,
                                                                 (int)n_head, (int)head_dim, (int)d_state, (int)n_group,
                                                                 (int)(d_inner + conv_dim), (int)d_inner,
                                                                 (int)(d_inner + n_group * d_state));
    k_mamba_norm<<<(unsigned)n_group, (unsigned)gs, 0, st>>>(d_proj, d_yraw, L.nw, d_ynorm, (int)gs, (float)g->eps);
    strata::kernels::native_quantize_q8_1(d_ynorm, d_xq, (int)d_inner, 1, st);
    strata::kernels::native_mmvq(L.ssm_out.type, L.ssm_out.w, d_xq, d_y, (int)d_inner, (int)e, 1, st);
    k_add_dev<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(xrow, d_y, (int)e);
}

void GpuForward::Impl::mamba(uint64_t il) { mamba_row(il, (const uint8_t*)d_xq, d_x); }

void GpuForward::Impl::attn_row(uint64_t il, const uint8_t* xq, float* xrow) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const int64_t n_pos = pos + 1;
    const int as = (int)L.attn_slot;
    const bool kv8 = kv8_slot[(size_t)as] != 0;
    const int ksl = kv8 ? (cur_seq * kv8_n + kv8_ord[(size_t)as]) : (cur_seq * kv16_n + kv16_ord[(size_t)as]);
    __half* kc = kv8 ? nullptr : d_kc + (size_t)ksl * (size_t)kv_stride;
    __half* vc = kv8 ? nullptr : d_vc + (size_t)ksl * (size_t)kv_stride;
    __half* kc_pos = kv8 ? nullptr : kc + (size_t)pos * (size_t)kvd;
    __half* vc_pos = kv8 ? nullptr : vc + (size_t)pos * (size_t)kvd;
    uint8_t* kc8 = kv8 ? d_kc8 + (size_t)ksl * (size_t)kv_stride : nullptr;
    uint8_t* vc8 = kv8 ? d_vc8 + (size_t)ksl * (size_t)kv_stride : nullptr;
    __half* ksc = kv8 ? d_ksc + (size_t)ksl * (size_t)max_ctx * (size_t)kvh : nullptr;
    __half* vsc = kv8 ? d_vsc + (size_t)ksl * (size_t)max_ctx * (size_t)kvh : nullptr;

    strata::kernels::native_mmvq(L.aq.type, L.aq.w, xq, d_q, (int)L.aq.n_in, (int)L.aq.n_out, 1, st);
    strata::kernels::native_mmvq(L.ak.type, L.ak.w, xq, d_k, (int)L.ak.n_in, (int)L.ak.n_out, 1, st);
    strata::kernels::native_mmvq(L.av.type, L.av.w, xq, d_v, (int)L.av.n_in, (int)L.av.n_out, 1, st);
    if (kv8) {
        k_kv_store8<<<(unsigned)kvh, 128, 0, st>>>(d_k, d_v, kc8 + (size_t)pos * (size_t)kvd, vc8 + (size_t)pos * (size_t)kvd,
                                                   ksc + (size_t)pos * (size_t)kvh, vsc + (size_t)pos * (size_t)kvh,
                                                   (int)klen);
    } else {
        k_kv_store<<<(unsigned int)((kvd + 255) / 256), 256, 0, st>>>(d_k, d_v, kc_pos, vc_pos, (int)kvd);
    }
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    if (!kv8 && std::getenv("STRATA_NEMOTRON_OLD_DEC") != nullptr) {
        const unsigned int tb = (unsigned int)((n_pos + 127) / 128);
        k_attn_scores<<<dim3((unsigned int)n_head, tb), 128, 0, st>>>(d_q, kc, d_scores, (int)n_head, (int)kvh, (int)klen,
                                                                     (int)n_pos, kq_scale);
        k_attn_softmax<<<(unsigned int)n_head, 256, 0, st>>>(d_scores, (int)n_pos, (int)n_head);
        k_attn_out<<<(unsigned int)n_head, (unsigned int)vlen, 0, st>>>(d_scores, vc, d_attn, (int)n_head, (int)kvh,
                                                                      (int)vlen, (int)n_pos);
    } else {
        // TC decode attention (nemofa k1x64: the 16 heads in the m16 of mma) split over the prefix; the partials
        // (acc, m, l) combine with k_decode_attn_combine exactly like the float path's
        static const bool fa_dec_on = std::getenv("STRATA_NEMOTRON_NO_FA_DEC") == nullptr;
        static const int dec_split_env = std::getenv("STRATA_NEMOTRON_DEC_SPLIT") ? std::atoi(std::getenv("STRATA_NEMOTRON_DEC_SPLIT")) : 76;
        const int dec_split = dec_split_env > 0 ? dec_split_env : 76;   // 76 x 2 kv heads = 152 blocks: four 64-thread blocks per SM (shared 24 KiB each)
        const int per = ((int)n_pos + dec_split - 1) / dec_split;
        const size_t n_part = (size_t)dec_split * (size_t)kvh * 16;
        if (!d_dec_acc) {
            cu(cudaMalloc((void**)&d_dec_acc, n_part * 128 * sizeof(float)), "dec acc");
            cu(cudaMalloc((void**)&d_dec_m, n_part * sizeof(float)), "dec m");
            cu(cudaMalloc((void**)&d_dec_l, n_part * sizeof(float)), "dec l");
        }
        bool fa_dec = false;
        if (fa_dec_on) {
            k_f32_to_f16<<<(unsigned)((n_head * klen + 255) / 256), 256, 0, st>>>(d_q, d_qh, (int)(n_head * klen));
            fa_dec = nemofa::nemofa_launch(dim3((unsigned)dec_split, (unsigned)kvh), dim3(64), st, d_qh, kc, vc, d_attn, 1,
                                           (int)n_pos, (int)pos, (int)n_head, (int)kvh, (int)klen, (int)max_ctx, kq_scale,
                                           nemofa::k1x64, nullptr, (int)kvd, (int)klen, per, d_dec_acc, d_dec_m, d_dec_l,
                                           kc8, vc8, ksc, vsc);
        }
        if (!fa_dec && kv8) throw std::runtime_error("nemotron gpu: KV fp8 needs the flash-attention decode path");
        if (!fa_dec) {
            k_decode_attn_split<<<dim3((unsigned)dec_split, (unsigned)kvh), 256, 0, st>>>(d_q, kc, vc, (int)kvd, (int)n_pos,
                                                                                          dec_split, kq_scale, d_dec_acc,
                                                                                          d_dec_m, d_dec_l);
        }
        k_decode_attn_combine<<<(unsigned)kvh, 128, 0, st>>>(d_dec_acc, d_dec_m, d_dec_l, dec_split, (int)kvh, d_attn);
    }
    strata::kernels::native_quantize_q8_1(d_attn, d_xq, (int)(n_head * vlen), 1, st);
    strata::kernels::native_mmvq(L.ao.type, L.ao.w, d_xq, d_y, (int)L.ao.n_in, (int)L.ao.n_out, 1, st);
    k_add_dev<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(xrow, d_y, (int)e);
}

void GpuForward::Impl::attn(uint64_t il) { attn_row(il, (const uint8_t*)d_xq, d_x); }

// MTP draft: one pass of the nextn block on (token, the trunk hidden state of the last forward row) and the
// argmax of its logits - the predicted next token.  Block layout (Nemotron-H nextn block): the input join
// [enorm(emb), hnorm(h)] goes through eh_proj, then the attention half (NoPE GQA over its single token: the
// one-position fp16 KV path, where the softmax of one score returns v), then the MoE half through the trunk
// moe() (the nextn experts share the trunk slot pool), then shared_head_norm and the shared lm_head.
// The trunk KV cache and the mamba state are not touched; only the per-step scratch is used.
int32_t GpuForward::Impl::nextn_draft(int32_t token, float* logits_host) {
    if (!has_nextn || d_hidden_last == nullptr)
        throw std::runtime_error("nemotron gpu: nextn_draft without a nextn block or a previous forward");
    const Layer& L = layers[(size_t)g->n_trunk];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)g->n_trunk];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const float eps = (float)g->eps;

    // 1. the token's embedding row and the two input norms (host dequant of the embedding table row)
    dequant_row_to(embed_cpu, token, x_.data());
    cu(cudaMemcpyAsync(d_n_e, x_.data(), (size_t)e * sizeof(float), cudaMemcpyHostToDevice, st), "nextn emb h2d");
    k_rmsnorm_rows<<<1, 256, 0, st>>>(d_n_e, L.nextn_enorm, d_n_e2, (int)e, eps);
    k_rmsnorm_rows<<<1, 256, 0, st>>>(d_hidden_last, L.nextn_hnorm, d_n_h, (int)e, eps);
    // the join order of nextn.eh_proj is [enorm(emb), hnorm(hidden)]
    cu(cudaMemcpyAsync(d_n_join, d_n_e2, (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, st), "nextn join e");
    cu(cudaMemcpyAsync(d_n_join + e, d_n_h, (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, st), "nextn join h");
    strata::kernels::native_quantize_q8_1(d_n_join, d_n_q8, (int)(2 * e), 1, st);
    strata::kernels::native_mmvq(L.nextn_eh_proj.type, L.nextn_eh_proj.w, d_n_q8, d_n_s, (int)(2 * e), (int)e, 1, st);

    // 2. attention half: attn_norm -> q/k/v -> one-position fp16 KV row -> the trunk decode attention kernels
    k_rmsnorm_rows<<<1, 256, 0, st>>>(d_n_s, L.norm, d_n_cur, (int)e, eps);
    strata::kernels::native_quantize_q8_1(d_n_cur, d_n_q8, (int)e, 1, st);
    strata::kernels::native_mmvq(L.aq.type, L.aq.w, d_n_q8, d_q, (int)e, (int)(n_head * klen), 1, st);
    strata::kernels::native_mmvq(L.ak.type, L.ak.w, d_n_q8, d_k, (int)e, (int)kvd, 1, st);
    strata::kernels::native_mmvq(L.av.type, L.av.w, d_n_q8, d_v, (int)e, (int)kvd, 1, st);
    k_kv_store<<<(unsigned)((kvd + 255) / 256), 256, 0, st>>>(d_k, d_v, d_n_kc, d_n_vc, (int)kvd);
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    k_attn_scores<<<dim3((unsigned)n_head, 1u), 128, 0, st>>>(d_q, d_n_kc, d_scores, (int)n_head, (int)kvh,
                                                              (int)klen, 1, kq_scale);
    k_attn_softmax<<<(unsigned)n_head, 256, 0, st>>>(d_scores, 1, (int)n_head);
    k_attn_out<<<(unsigned)n_head, (unsigned)vlen, 0, st>>>(d_scores, d_n_vc, d_attn, (int)n_head, (int)kvh,
                                                            (int)vlen, 1);
    strata::kernels::native_quantize_q8_1(d_attn, d_n_q8b, (int)(n_head * vlen), 1, st);
    strata::kernels::native_mmvq(L.ao.type, L.ao.w, d_n_q8b, d_n_ao, (int)(n_head * vlen), (int)e, 1, st);
    k_add_dev<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_n_s, d_n_ao, (int)e);

    // 3. MoE half: post_attention_norm -> the trunk moe() on the nextn entry (layers[n_trunk]); it accumulates
    //    into d_x, so the nextn state is placed there first
    k_rmsnorm_rows<<<1, 256, 0, st>>>(d_n_s, L.post_norm, d_xn, (int)e, eps);
    strata::kernels::native_quantize_q8_1(d_xn, d_xq, (int)e, 1, st);
    cu(cudaMemcpyAsync(d_x, d_n_s, (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, st), "nextn state");
    moe((uint64_t)g->n_trunk);

    // 4. shared_head_norm and the shared lm_head -> host logits -> argmax
    k_rmsnorm_rows<<<1, 256, 0, st>>>(d_x, L.nextn_shared_norm, d_n_cur, (int)e, eps);
    strata::kernels::native_quantize_q8_1(d_n_cur, d_xq, (int)e, 1, st);
    strata::kernels::native_mmvq(head.type, head.w, d_xq, d_y, (int)e, (int)g->n_vocab, 1, st);
    d2h(logits_host, d_y, (int)g->n_vocab);
    sync();
    int32_t best = 0;
    for (int64_t i = 1; i < (int64_t)g->n_vocab; ++i)
        if (logits_host[i] > logits_host[best]) best = (int32_t)i;
    return best;
}

void GpuForward::reset() {
    pos_ = 0;
    if (!impl_) return;
    Impl& I = *impl_;
    // the qwen4 session_zero: no kernel or staging DMA of the previous request may outlive the state wipe
    cu(cudaStreamSynchronize(I.st), "reset sync");
    if (I.st_copy) cu(cudaStreamSynchronize(I.st_copy), "reset copy sync");
    for (const auto& L : I.layers) {
        if (L.conv_st)
            cu(cudaMemsetAsync(L.conv_st, 0, (size_t)I.conv_state_per * sizeof(float), I.st), "zero conv_st");
        if (L.ssm_st)
            cu(cudaMemsetAsync(L.ssm_st, 0, (size_t)I.ssm_state_per * sizeof(float), I.st), "zero ssm_st");
    }
    // the expert cache is request-independent state: the pinned hcache (bit-neutral - the same pack bytes) and,
    // with the CPU lane off, the VRAM slots and their LFU heat survive a reset like the qwen4 adaptive tier does
    if (cpu_lane::enabled()) {
        // With the lane on a slot hit goes through the GPU mmvq on Q8_1 activations and a lane miss through the
        // AVX2 IQ4_NL rows on Q8_0 ones, so the resident set chooses the arithmetic: a layout carried over from
        // the previous request answers the same prompt with different bits.  Put the slot cache back to its
        // start-of-process state and let the prefill that follows rebuild it from this prompt alone.
        I.slot_map.clear();
        I.n_loaded = 0;
        I.slot_key.assign((size_t)I.n_slots, -1);
        I.slot_stamp.assign((size_t)I.n_slots, 0);
        I.slot_epochs.assign((size_t)I.n_slots, 0);
        I.tick = 0;
        I.slot_epoch = 0;
        I.heat = I.heat_init;
    }
    I.snap_pos = -1;
    for (auto& S : I.reuse_slots) S.valid = false;
    hits_ = misses_ = 0;
    ++I.seq;   // NEMO-REUSE: the state changed, every saved slot goes stale
}

void GpuForward::step(int32_t token) {
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    I.pos = pos_;
    dequant_row_to(I.embed_cpu, token, I.x_.data());
    cu(cudaMemcpyAsync(I.d_x, I.x_.data(), (size_t)g.n_embd * sizeof(float), cudaMemcpyHostToDevice, I.st), "embed h2d");
    static const bool sprof = std::getenv("STRATA_NEMOTRON_STEP_PROF") != nullptr;
    double sp_attn = 0.0, sp_moe = 0.0, sp_mamba = 0.0;
    if (sprof) I.slot_host_ms = 0.0;
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        k_rmsnorm_rows<<<1, 256, 0, I.st>>>(I.d_x, I.layers[(size_t)il].norm, I.d_xn, (int)g.n_embd, (float)g.eps);
        strata::kernels::native_quantize_q8_1(I.d_xn, I.d_xq, (int)g.n_embd, 1, I.st);
        if (sprof) I.sync();
        const auto ts0 = std::chrono::steady_clock::now();
        if (lw.is_mamba) I.mamba(il);
        else if (lw.is_attn) I.attn(il);
        else I.moe(il);
        // the layer's kernels are enqueued on st: mark the slot rewrite point (slot_finish waits for it on
        // st_copy), the same guard step_many/prefill record — without it a decode slot can be overwritten
        // while the previous layer still reads it (nondeterministic ULP/argmax drift)
        cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free");
        if (sprof) {
            I.sync();
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            if (lw.is_attn) sp_attn += dt;
            else if (lw.is_mamba) sp_mamba += dt;
            else sp_moe += dt;
        }
    }
    k_rmsnorm_rows<<<1, 256, 0, I.st>>>(I.d_x, I.d_outnorm, I.d_xn, (int)g.n_embd, (float)g.eps);
    strata::kernels::native_quantize_q8_1(I.d_xn, I.d_xq, (int)g.n_embd, 1, I.st);
    strata::kernels::native_mmvq(I.head.type, I.head.w, I.d_xq, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
    I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
    I.d2h(I.x_.data(), I.d_x, (int)g.n_embd);
    I.sync();
    I.d_hidden_last = I.d_x;   // the trunk hidden state of this token (nextn_draft reads it)
    ++pos_;
    ++I.seq;
    hits_ = I.hits;
    misses_ = I.misses;
    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (sprof) {
        std::printf("step prof: attn %.2f moe %.2f mamba %.2f (sum %.2f) total %.2f ms; hits %llu misses %llu slots %lld; slot_host %.2f ms\n",
                    sp_attn, sp_moe, sp_mamba, sp_attn + sp_moe + sp_mamba, last_step_ms_,
                    (unsigned long long)hits_, (unsigned long long)misses_, (long long)slots_, I.slot_host_ms);
        std::fflush(stdout);
    }
}

void GpuForward::step_many(const int32_t* tokens, int n) {
    if (n <= 0) return;
    if (n == 1) {
        step(tokens[0]);
        return;
    }
    Impl& I = *impl_;
    if (n > I.batch_cap) {
        prefill(tokens, n, false);   // STRATA_NEMOTRON_BAND makes a whole-prompt call sweep the layers band-major
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    const int64_t e = (int64_t)g.n_embd;
    I.pos = pos_;
    for (int i = 0; i < n; ++i) {
        dequant_row_to(I.embed_cpu, tokens[i], I.x_.data());
        cu(cudaMemcpyAsync(I.d_xb + (size_t)i * (size_t)e, I.x_.data(), (size_t)e * sizeof(float), cudaMemcpyHostToDevice, I.st),
           "embed h2d");
    }
    // diagnostic: dump the batch residual stream rows as raw float32 (STRATA_NEMOTRON_LAYERDUMP=DIR)
    static const char* ldump = std::getenv("STRATA_NEMOTRON_LAYERDUMP");
    auto dump_xb = [&](const char* what) {
        if (!ldump || !*ldump) return;
        I.sync();
        std::vector<float> hb((size_t)n * (size_t)e);
        cu(cudaMemcpy(hb.data(), I.d_xb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump xb");
        char path[1024];
        std::snprintf(path, sizeof path, "%s/gpu_%s.bin", ldump, what);
        FILE* fp = std::fopen(path, "wb");
        if (fp) { std::fwrite(hb.data(), sizeof(float), hb.size(), fp); std::fclose(fp); }
    };
    dump_xb("e");
    const bool prof_on = I.prof && I.prof_left > 0;
    if (prof_on) cu(cudaEventRecord(I.prof_ev[0], I.st), "prof ev0");
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        k_rmsnorm_rows<<<(unsigned)n, 256, 0, I.st>>>(I.d_xb, I.layers[(size_t)il].norm, I.d_xnb, (int)e, (float)g.eps);
        if (const char* fx = std::getenv("STRATA_NEMOTRON_ATTN_FORCE_X")) {
            if (*fx) {
                const char* fl = std::getenv("STRATA_NEMOTRON_ATTN_FORCE_LAYER");
                const int flayer = fl ? std::atoi(fl) : 42;
                if ((int)il == flayer) {
                    std::vector<float> hx((size_t)n * (size_t)e);
                    bool okf = true;
                    for (int i = 0; i < n && okf; ++i) {
                        char path[1024];
                        std::snprintf(path, sizeof path, "%s/cpu_p%d_l%02d_attn_xn.bin", fx, i, (int)il);
                        FILE* fp = std::fopen(path, "rb");
                        if (fp) {
                            okf = std::fread(hx.data() + (size_t)i * (size_t)e, sizeof(float), (size_t)e, fp) == (size_t)e;
                            std::fclose(fp);
                        } else {
                            okf = false;
                        }
                    }
                    if (okf) cu(cudaMemcpy(I.d_xnb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "attn force xn");
                    else std::fprintf(stderr, "attn force-x: no cpu xn for layer %llu\n", (unsigned long long)il);
                }
            }
        }
        strata::kernels::quantize_q8_1_rows(I.d_xnb, n, e, I.d_xqb, I.st);
        if (lw.is_mamba) I.mamba_batch(il, n);
        else if (lw.is_attn) I.attn_batch(il, n);
        else I.moe_batch(il, n);
        cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free");
        {
            char dnm[16];
            std::snprintf(dnm, sizeof dnm, "l%02d", (int)il);
            dump_xb(dnm);
        }
        if (std::getenv("STRATA_NEMOTRON_TRACE") != nullptr) {
            I.sync();
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                std::printf("CUDA ERR at layer %llu: %s\n", (unsigned long long)il, cudaGetErrorString(ce));
                std::fflush(stdout);
                return;
            }
        }
        if (prof_on) cu(cudaEventRecord(I.prof_ev[(size_t)il + 1], I.st), "prof ev");
    }
    // final norm for all rows; the logits of the last token, and of every row for a verify batch (step_many_verify)
    k_rmsnorm_rows<<<(unsigned)n, 256, 0, I.st>>>(I.d_xb, I.d_outnorm, I.d_xnb, (int)e, (float)g.eps);
    strata::kernels::quantize_q8_1_rows(I.d_xnb, n, e, I.d_xqb, I.st);
    const int n_logit_rows = I.verify_on ? n : 1;
    if (I.verify_on) I.verify_logits.assign((size_t)n * (size_t)g.n_vocab, 0.0f);
    for (int i = n - n_logit_rows; i < n; ++i) {
        const void* xq_row = reinterpret_cast<const uint8_t*>(I.d_xqb) + (size_t)i * (size_t)(e / 32) * 36;
        strata::kernels::native_mmvq(I.head.type, I.head.w, xq_row, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
        float* dst = I.verify_on ? (I.verify_logits.data() + (size_t)i * (size_t)g.n_vocab) : logits_.data();
        I.d2h(dst, I.d_y, (int)g.n_vocab);
    }
    I.d2h(I.x_.data(), I.d_xb + (size_t)(n - 1) * (size_t)e, (int)e);
    I.d_hidden_last = I.d_xb + (size_t)(n - 1) * (size_t)e;   // the last row's trunk hidden (nextn_draft)
    I.sync();
    if (I.verify_on)
        std::memcpy(logits_.data(), I.verify_logits.data() + (size_t)(n - 1) * (size_t)g.n_vocab,
                    (size_t)g.n_vocab * sizeof(float));
    if (prof_on) {
        double sm = 0, sa = 0, sf = 0;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            float ms = 0.0f;
            cu(cudaEventElapsedTime(&ms, I.prof_ev[(size_t)il], I.prof_ev[(size_t)il + 1]), "elapsed");
            const LayerWeights& lw = w.layers[(size_t)il];
            if (lw.is_mamba) sm += ms;
            else if (lw.is_attn) sa += ms;
            else sf += ms;
        }
        const double tot = sm + sa + sf;
        std::printf("profile batch n=%d: mamba %.2f ms (%.2f/tok), attn %.2f (%.2f/tok), moe %.2f (%.2f/tok), total %.2f (%.2f/tok); hits %llu misses %llu\n",
                    n, sm, sm / n, sa, sa / n, sf, sf / n, tot, tot / n, (unsigned long long)I.hits, (unsigned long long)I.misses);
        std::fflush(stdout);
        if (std::getenv("STRATA_NEMOTRON_PROFILE_ALL") == nullptr && --I.prof_left == 0) I.prof = false;
    }
    pos_ += n;
    I.pos = pos_;
    ++I.seq;
    hits_ = I.hits;
    misses_ = I.misses;
    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void GpuForward::step_many_verify(const int32_t* tokens, int n) {
    if (!impl_) throw std::runtime_error("nemotron gpu: step_many_verify without init");
    Impl& I = *impl_;
    I.verify_on = true;
    logits_.resize((size_t)I.g->n_vocab);
    try {
        // the window runs through the decode kernels of every row (gpu/verify_rows.cu), so its logits are bitwise
        // the ones the same tokens produce one by one; STRATA_NEMO_MTP_TC=1 keeps the batched prefill route
        if (n >= 1 && n <= 8 && n <= I.batch_cap && pos_ + n <= I.max_ctx &&
            std::getenv("STRATA_NEMO_MTP_TC") == nullptr) {
            I.pos = pos_;
            I.verify_rows(tokens, n);
            pos_ = I.pos;
            std::memcpy(logits_.data(), I.verify_logits.data() + (size_t)(n - 1) * (size_t)I.g->n_vocab,
                        (size_t)I.g->n_vocab * sizeof(float));
        } else {
            step_many(tokens, n);
        }
    } catch (...) {
        I.verify_on = false;
        throw;
    }
    I.verify_on = false;
}

const std::vector<float>& GpuForward::verify_logits() const {
    static const std::vector<float> empty;
    return impl_ ? impl_->verify_logits : empty;
}

void GpuForward::save_verify_state() {
    if (!impl_) return;
    Impl& I = *impl_;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc && !I.d_verify_conv) cu(cudaMalloc((void**)&I.d_verify_conv, nc * sizeof(float)), "verify conv");
    if (ns && !I.d_verify_ssm) cu(cudaMalloc((void**)&I.d_verify_ssm, ns * sizeof(float)), "verify ssm");
    if (nc) cu(cudaMemcpyAsync(I.d_verify_conv, I.d_conv_st, nc * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "verify save conv");
    if (ns) cu(cudaMemcpyAsync(I.d_verify_ssm, I.d_ssm_st, ns * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "verify save ssm");
    I.verify_pos = pos_;
}

void GpuForward::restore_verify_state() {
    if (!impl_) return;
    Impl& I = *impl_;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc && I.d_verify_conv) cu(cudaMemcpyAsync(I.d_conv_st, I.d_verify_conv, nc * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "verify restore conv");
    if (ns && I.d_verify_ssm) cu(cudaMemcpyAsync(I.d_ssm_st, I.d_verify_ssm, ns * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "verify restore ssm");
    pos_ = I.verify_pos;
    I.pos = I.verify_pos;
    ++I.seq;   // the live state was rolled back; reuse slots keep their own snapshots and reload D2D on resume
}

const std::vector<float>& GpuForward::hidden() const {
    static const std::vector<float> empty;
    return impl_ ? impl_->x_ : empty;
}

bool GpuForward::has_nextn() const { return impl_ && impl_->has_nextn; }

int32_t GpuForward::nextn_draft(int32_t token) {
    if (!impl_ || !impl_->has_nextn) throw std::runtime_error("nemotron gpu: nextn_draft: the model has no nextn block");
    logits_.resize((size_t)impl_->g->n_vocab);
    return impl_->nextn_draft(token, logits_.data());
}
}  // namespace strata::nemotron
