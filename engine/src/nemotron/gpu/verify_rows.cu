// gpu: verify rows - the bitwise-exact verify window of the speculative drafter

#include "internal.hpp"
#include "kernels_moe.cuh"

namespace strata::nemotron {

namespace {

// n columns of one matrix through native_mmvq in passes of up to 8 (the validated column limit).  Unlike
// mmvq_cols this never takes the tensor-core route: the multi-column layout of native_mmvq is bitwise the
// single-column one (measured 28.12 with STRATA_NEMOTRON_BENCH_BITCMP: ncols 2, 4 and 8 differ 0 of
// 3712/7424/14848 outputs against the single-column run) while it reads the weights once for the window.
void mmvq_exact(int type, const void* wt, const void* xq, float* y, int64_t n_in, int64_t n_out, int n, cudaStream_t st) {
    const size_t colq = (size_t)(n_in / 32) * 36;
    for (int j = 0; j < n; j += 8) {
        const int nj = n - j < 8 ? n - j : 8;
        strata::kernels::native_mmvq(type, wt, (const uint8_t*)xq + (size_t)j * colq, y + (size_t)j * (size_t)n_out,
                                     (int)n_in, (int)n_out, nj, st);
    }
}

}  // namespace

// MoE layer of a verify window: the decode kernels and the decode expert route, one launch per (expert, rows)
// group.  The router, the relu^2 -> q8_1 activation and the accumulation run per window row exactly as in
// moe_row(), and the grouped rows are scattered back into the (token, top-k) pair order before k_moe_accum_b,
// whose sum order is the one k_moe_accum uses - so every row's hidden state is bitwise a sequential step()'s.
void GpuForward::Impl::verify_moe(uint64_t il, int n) {
    ++slot_epoch;   // the slots this layer touches stay protected from eviction until its kernels drained
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;
    const int64_t pairs = (int64_t)n * used;
    const size_t colq = (size_t)(e / 32) * 36;
    const size_t colq2 = (size_t)(ff / 32) * 36;
    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);

    k_gate_f32_b<<<dim3((unsigned)n_exp, (unsigned)n), 256, 0, st>>>(L.gate, d_xnb, d_routerb, (int)e, (int)n_exp);
    k_moe_topk<<<(unsigned)n, 256, 0, st>>>(d_routerb, L.gbias, d_idxb, d_wb, (int)n_exp, (int)used,
                                            (float)g->expert_weights_scale, (int)g->expert_weights_norm);
    cu(cudaMemcpyAsync(idx_host_b.data(), d_idxb, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, st), "verify idx d2h");
    sync();
    if (live_on) gpolicy.observe((int)(il * n_exp), idx_host_b.data(), (int)pairs, n, true);

    // the pairs sorted into runs of equal expert id: lt maps a grouped row to its window row, op back to its pair
    v_off.assign((size_t)n_exp + 1, 0);
    for (int64_t p = 0; p < pairs; ++p) ++v_off[(size_t)idx_host_b[(size_t)p] + 1];
    for (int64_t x = 0; x < n_exp; ++x) v_off[(size_t)x + 1] += v_off[(size_t)x];
    std::vector<int> cur = v_off;
    for (int64_t p = 0; p < pairs; ++p) {
        const int r = cur[(size_t)idx_host_b[(size_t)p]]++;
        list_pin[r] = (int)(p / used);
        old_pin[r] = (int)p;
    }
    cu(cudaMemcpyAsync(d_list_tok, list_pin, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "verify list tok");
    cu(cudaMemcpyAsync(d_old_pos, old_pin, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "verify old pos");
    const int gather_bpr = (int)((colq + 255) / 256);
    k_gather_cols<<<(unsigned)((size_t)pairs * (size_t)gather_bpr), 256, 0, st>>>((const uint8_t*)d_xqb, d_gxq,
                                                                                 d_list_tok, (int)pairs, (int)colq,
                                                                                 gather_bpr);
    if (!d_vgout) cu(cudaMalloc((void**)&d_vgout, (size_t)batch_cap * (size_t)used * (size_t)e * sizeof(float)), "d_vgout");

    for (int64_t ex = 0; ex < n_exp; ++ex) {
        const int64_t r0 = v_off[(size_t)ex], r1 = v_off[(size_t)ex + 1];
        if (r1 <= r0) continue;
        const int k = (int)(r1 - r0);
        bool fresh = false;
        const int sl = slot_reserve(il, (int)ex, &fresh);
        if (fresh) {
            const int64_t job = slot_publish(il, (int)ex, sl);
            slot_finish(sl, job);
        }
        const uint8_t* slot = d_slots + (size_t)sl * (size_t)slot_bytes;
        const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
        mmvq_exact((int)lw.ffn_up_exps->type, slot, d_gxq + (size_t)r0 * colq, d_gff + (size_t)r0 * (size_t)ff, e, ff, k, st);
        k_relu_sqr_quantize_q8_1<<<(unsigned)(((size_t)k * (size_t)ff + 255) / 256), 256, 0, st>>>(
            d_gff + (size_t)r0 * (size_t)ff, reinterpret_cast<NemQ81*>(d_gxq2 + (size_t)r0 * colq2), (int)(k * ff));
        mmvq_exact((int)lw.ffn_down_exps->type, dn_ptr, d_gxq2 + (size_t)r0 * colq2, d_vgout + (size_t)r0 * (size_t)e,
                   ff, e, k, st);
    }
    k_group_rows_to_pairs<<<dim3((unsigned)((e + 255) / 256), (unsigned)pairs), 256, 0, st>>>(d_vgout, d_old_pos, d_ge,
                                                                                             (int)pairs, (int)e);
    // the shared expert: one chain for the whole window, the same per-column arithmetic as moe_row's single call
    mmvq_exact(L.up_shexp.type, L.up_shexp.w, d_xqb, d_ffb, e, sff, n, st);
    k_relu_sqr_quantize_q8_1<<<(unsigned)(((size_t)n * (size_t)sff + 255) / 256), 256, 0, st>>>(
        d_ffb, reinterpret_cast<NemQ81*>(d_xq2b), (int)(n * sff));
    mmvq_exact(L.down_shexp.type, L.down_shexp.w, d_xq2b, d_moesb, sff, e, n, st);
    k_moe_accum_b<<<dim3((unsigned)((e + 255) / 256), (unsigned)n), 256, 0, st>>>(d_moesb, d_ge, d_wb, d_xb, (int)used,
                                                                                  (int)e);
}

// The whole verify window: n rows of one sequence at positions [pos, pos+n).  The parts that carry state between
// positions - the mamba recurrence and the attention over the prefix - run row by row through the same
// mamba_row/attn_row the single-token decode uses, so the state chain is the sequential one; everything that is
// per-token independent (the norms, the quantizes, the router, the experts, the head) runs over the window.
// Precondition: n <= 8 and pos + n <= max_ctx; the caller falls back otherwise.
void GpuForward::Impl::verify_rows(const int32_t* tokens, int n) {
    const int64_t e = (int64_t)g->n_embd;
    const int64_t colq = (e / 32) * 36;
    const int64_t base = pos;
    for (int i = 0; i < n; ++i) {
        dequant_row_to(embed_cpu, tokens[i], x_.data());
        cu(cudaMemcpyAsync(d_xb + (size_t)i * (size_t)e, x_.data(), (size_t)e * sizeof(float), cudaMemcpyHostToDevice, st),
           "verify embed h2d");
    }
    for (uint64_t il = 0; il < g->n_trunk; ++il) {
        const LayerWeights& lw = w->layers[(size_t)il];
        float* nrm = layers[(size_t)il].norm;
        for (int i = 0; i < n; ++i) {
            k_rmsnorm_rows<<<1, 256, 0, st>>>(d_xb + (size_t)i * (size_t)e, nrm, d_xnb + (size_t)i * (size_t)e, (int)e,
                                              (float)g->eps);
            strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e,
                                                  reinterpret_cast<uint8_t*>(d_xqb) + (size_t)i * (size_t)colq, (int)e, 1, st);
        }
        if (lw.is_mamba) {
            for (int i = 0; i < n; ++i)
                mamba_row(il, reinterpret_cast<const uint8_t*>(d_xqb) + (size_t)i * (size_t)colq, d_xb + (size_t)i * (size_t)e);
        } else if (lw.is_attn) {
            for (int i = 0; i < n; ++i) {
                pos = base + i;
                attn_row(il, reinterpret_cast<const uint8_t*>(d_xqb) + (size_t)i * (size_t)colq, d_xb + (size_t)i * (size_t)e);
            }
        } else {
            verify_moe(il, n);
        }
        cu(cudaEventRecord(slots_free_ev, st), "verify slots free");
    }
    pos = base + n;
    if (!d_vy) cu(cudaMalloc((void**)&d_vy, 8 * (size_t)g->n_vocab * sizeof(float)), "d_vy");
    for (int i = 0; i < n; ++i) {
        k_rmsnorm_rows<<<1, 256, 0, st>>>(d_xb + (size_t)i * (size_t)e, d_outnorm, d_xnb + (size_t)i * (size_t)e, (int)e,
                                          (float)g->eps);
        strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e,
                                              reinterpret_cast<uint8_t*>(d_xqb) + (size_t)i * (size_t)colq, (int)e, 1, st);
    }
    mmvq_exact(head.type, head.w, d_xqb, d_vy, e, (int64_t)g->n_vocab, n, st);
    verify_logits.assign((size_t)n * (size_t)g->n_vocab, 0.0f);
    d2h(verify_logits.data(), d_vy, (int)(n * g->n_vocab));
    d2h(x_.data(), d_xb + (size_t)(n - 1) * (size_t)e, (int)e);
    d_hidden_last = d_xb + (size_t)(n - 1) * (size_t)e;
    sync();
    ++seq;
}

}  // namespace strata::nemotron
