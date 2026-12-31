// gpu: prefill and band prefill

#include "internal.hpp"
#include "kernels_moe.cuh"

namespace strata::nemotron {

void GpuForward::prefill(const int32_t* tokens, int64_t n, bool timing) {
    Impl& I = *impl_;
    // STRATA_NEMOTRON_PBATCH widens the batched-prefill buffers for the whole prompt, which puts more rows into
    // every expert group: batch_cap * n_expert_used / n_expert, so 8192 is T=384 per expert where the kernel bench
    // measures 14.66/15.81 TFLOP/s against 16.08/19.60 at T=1024. It does not pay: the buffers are linear in
    // batch_cap and batch_set takes the expert slots out of whatever the wider buffers leave, so at ctx 40960 the
    // 508 prefill slots fall to 33 - below the 128 experts of one layer, which is what the band relies on. Measured
    // on the band: 32k prompt 1301 -> 1561 tok/s, 200k 921 -> 919. Shifting the chunk boundary is also not
    // bit-exact (32k logits cos 0.994, argmax stable): an experiment knob, not a faster default. A failed resize
    // restores the previous cap.
    if (const char* pb = std::getenv("STRATA_NEMOTRON_PBATCH")) {
        const int want = std::atoi(pb);
        if (want > I.batch_cap && want <= Impl::kMaxBatch) {
            const int old = I.batch_cap;
            try {
                resize_batch(want);
            } catch (...) {
                resize_batch(old);
            }
            if (timing) std::printf("pbatch %d -> %d (slots %lld)\n", old, I.batch_cap, (long long)I.n_slots);
        }
    }
    const int band = band_chunks();
    if (band >= 2 && n >= (int64_t)band * I.batch_cap && prefill_band(tokens, n, band, timing)) return;
    using clk = std::chrono::steady_clock;
    for (int64_t off = 0; off < n; off += I.batch_cap) {
        const int cn = (int)std::min<int64_t>(I.batch_cap, n - off);
        const auto ts = clk::now();
        step_many(tokens + off, cn);
        if (timing) {
            const double dt = std::chrono::duration<double>(clk::now() - ts).count();
            std::printf("prompt[%lld..%lld] %d tok %.2fs (%.1f ms/tok)\n", (long long)off, (long long)(off + cn - 1),
                        cn, dt, dt * 1000.0 / (double)cn);
        }
    }
}

// Band prefill: inside a band of chunks the layer loop runs outside the chunk loop, so an MoE layer meets all its
// chunks while its experts are resident once. The weights then cross PCIe once per band (128 experts x 9 MoE
// layers x 5.35 MiB = 6.09 GiB) instead of once per chunk (2836 slot misses x 5.35 MiB x 25 chunks = 419 GiB at
// 200k, measured 2026-12-18); the staging path is DRAM-bound at 6.4 GiB/s, so only the volume can be cut. The
// band's residual stream is what this costs in VRAM. No mamba snapshot is needed: each layer owns its own slot
// row, so the sweep leaves every layer at the band boundary, which is where the next band resumes. Chunk sizes,
// positions and per-chunk kernels are unchanged, so the logits must stay bit-exact.
bool GpuForward::prefill_band(const int32_t* tokens, int64_t n, int band, bool timing) {
    Impl& I = *impl_;
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    const int64_t e = (int64_t)g.n_embd;
    const int C = I.batch_cap;
    using clk = std::chrono::steady_clock;
    const auto t_all = clk::now();
    float* d_stream = nullptr;
    int nb = band;
    for (; nb >= 2; nb /= 2) {
        if (cudaMalloc((void**)&d_stream, (size_t)nb * C * (size_t)e * sizeof(float)) == cudaSuccess) break;
        cudaGetLastError();
        d_stream = nullptr;
    }
    if (!d_stream) {
        std::printf("band prefill: no room for a %d-chunk stream, using chunk-sequential\n", band);
        std::fflush(stdout);
        return false;
    }
    const bool prof_on = I.prof && I.prof_left > 0;
    double sm = 0, sa = 0, sf = 0;
    if (timing)
        std::printf("band prefill: %d chunks x %d tok = %.0f MiB, %lld bands for %lld tok\n", nb, C,
                    (double)nb * C * (double)e * 4.0 / 1048576.0,
                    (long long)((n + (int64_t)nb * C - 1) / ((int64_t)nb * C)), (long long)n);
    std::fflush(stdout);
    int64_t done = 0;
    while (done < n) {
        const int64_t left = n - done;
        const int64_t bt = left < (int64_t)nb * C ? left : (int64_t)nb * C;
        const int nch = (int)((bt + C - 1) / C);
        const auto ts = clk::now();
        for (int j = 0; j < nch; ++j) {
            const int64_t base = done + (int64_t)j * C;
            const int cn = (int)std::min<int64_t>(C, bt - (int64_t)j * C);
            for (int i = 0; i < cn; ++i) {
                dequant_row_to(I.embed_cpu, tokens[base + i], I.x_.data());
                cu(cudaMemcpyAsync(d_stream + ((size_t)j * C + i) * (size_t)e, I.x_.data(), (size_t)e * sizeof(float),
                                   cudaMemcpyHostToDevice, I.st), "band embed");
            }
        }
        if (prof_on) cu(cudaEventRecord(I.prof_ev[0], I.st), "band ev0");
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            for (int j = 0; j < nch; ++j) {
                const int cn = (int)std::min<int64_t>(C, bt - (int64_t)j * C);
                float* rows = d_stream + (size_t)j * C * (size_t)e;
                cu(cudaMemcpyAsync(I.d_xb, rows, (size_t)cn * (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, I.st),
                   "band in");
                I.pos = pos_ + (int64_t)j * C;   // pos_ is the position at the start of this band
                k_rmsnorm_rows<<<(unsigned)cn, 256, 0, I.st>>>(I.d_xb, I.layers[(size_t)il].norm, I.d_xnb, (int)e, (float)g.eps);
                strata::kernels::quantize_q8_1_rows(I.d_xnb, cn, e, I.d_xqb, I.st);
                if (lw.is_mamba) I.mamba_batch(il, cn);
                else if (lw.is_attn) I.attn_batch(il, cn);
                else I.moe_batch(il, cn);
                cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free");
                cu(cudaMemcpyAsync(rows, I.d_xb, (size_t)cn * (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, I.st),
                   "band out");
            }
            if (prof_on) cu(cudaEventRecord(I.prof_ev[(size_t)il + 1], I.st), "band ev");
        }
        // final norm and head for the last chunk of the band, as the chunk-sequential path does for every chunk
        const int j_last = nch - 1;
        const int cn_last = (int)std::min<int64_t>(C, bt - (int64_t)j_last * C);
        cu(cudaMemcpyAsync(I.d_xb, d_stream + (size_t)j_last * C * (size_t)e, (size_t)cn_last * (size_t)e * sizeof(float),
                           cudaMemcpyDeviceToDevice, I.st), "band tail");
        k_rmsnorm_rows<<<(unsigned)cn_last, 256, 0, I.st>>>(I.d_xb, I.d_outnorm, I.d_xnb, (int)e, (float)g.eps);
        strata::kernels::quantize_q8_1_rows(I.d_xnb, cn_last, e, I.d_xqb, I.st);
        {
            const void* xq_last = reinterpret_cast<const uint8_t*>(I.d_xqb) + (size_t)(cn_last - 1) * (size_t)(e / 32) * 36;
            strata::kernels::native_mmvq(I.head.type, I.head.w, xq_last, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
        }
        I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
        I.d2h(I.x_.data(), I.d_xb + (size_t)(cn_last - 1) * (size_t)e, (int)e);
        I.sync();
        if (prof_on) {
            for (uint64_t il = 0; il < g.n_trunk; ++il) {
                float ms = 0.0f;
                cu(cudaEventElapsedTime(&ms, I.prof_ev[(size_t)il], I.prof_ev[(size_t)il + 1]), "elapsed");
                const LayerWeights& lw = w.layers[(size_t)il];
                if (lw.is_mamba) sm += ms;
                else if (lw.is_attn) sa += ms;
                else sf += ms;
            }
        }
        const int64_t band_first = done;
        pos_ += bt;
        I.pos = pos_;
        done += bt;
        if (timing) {
            const double dt = std::chrono::duration<double>(clk::now() - ts).count();
            std::printf("band[%lld..%lld] %lld tok %.2fs (%.1f ms/tok)\n", (long long)band_first,
                        (long long)(done - 1), (long long)bt, dt, dt * 1000.0 / (double)bt);
            std::fflush(stdout);
        }
    }
    cudaFree(d_stream);
    if (prof_on) {
        const double tot = sm + sa + sf;
        std::printf("profile batch n=%lld: mamba %.2f ms (%.2f/tok), attn %.2f (%.2f/tok), moe %.2f (%.2f/tok), total %.2f (%.2f/tok); hits %llu misses %llu\n",
                    (long long)n, sm, sm / (double)n, sa, sa / (double)n, sf, sf / (double)n, tot, tot / (double)n,
                    (unsigned long long)I.hits, (unsigned long long)I.misses);
        std::fflush(stdout);
        if (std::getenv("STRATA_NEMOTRON_PROFILE_ALL") == nullptr && --I.prof_left == 0) I.prof = false;
    }
    hits_ = I.hits;
    misses_ = I.misses;
    ++I.seq;   // NEMO-REUSE: the band loop changed the state once per band, the counter only needs to move
    if (timing) {
        const double dt = std::chrono::duration<double>(clk::now() - t_all).count();
        std::printf("band prefill total: %.2fs (%lld tokens, %.1f tok/s)\n", dt, (long long)n, (double)n / (dt > 0.0 ? dt : 1.0));
        std::fflush(stdout);
    }
    return true;
}
}  // namespace strata::nemotron
