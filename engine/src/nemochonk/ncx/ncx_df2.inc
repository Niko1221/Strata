// ncx_df2.inc - Engine-side linear DFlash2 binding and eager tap capture.

static bool ncx_df2_ingest_forward(Engine& e, int64_t pos0, int rows, std::string& err) {
    if (!e.df2 || rows <= 0) return true;
    if (!e.df2_tap_buf) { err = "ncx df2: missing tap buffer"; return false; }
    cudaError_t sync_err = cudaStreamSynchronize(e.st);
    if (sync_err == cudaSuccess && e.st2) sync_err = cudaStreamSynchronize(e.st2);
    if (sync_err == cudaSuccess && e.st3) sync_err = cudaStreamSynchronize(e.st3);
    if (sync_err != cudaSuccess) {
        err = std::string("ncx df2: capture sync: ") + cudaGetErrorString(sync_err);
        return false;
    }
    const int tap_n = e.df2->n_taps() * H;
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int m = std::min(8, rows - r0);
        const float* src = e.df2_tap_buf + (size_t)r0 * tap_n;
        if (cudaMemcpyAsync(e.df2->landing(), src, (size_t)m * tap_n * sizeof(float),
                            cudaMemcpyDeviceToDevice, e.df2->stream()) != cudaSuccess) {
            err = std::string("ncx df2: landing copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!e.df2->context(e.df2->landing(), m, pos0 + r0, err)) return false;
    }
    return true;
}

// Only the tail of a long prompt needs to populate the fixed DFlash2 ring.  Early
// chunks use the ordinary target path; the first tail chunk is late enough that
// the ring still holds the complete attention window when prefill finishes.
static void ncx_df2_prefill_chunk(Engine& e, int remaining, int chunk) {
    if (!e.df2_enabled) return;
    const bool tail = remaining <= e.df2->ring_slots() + chunk;
    e.df2_capture = tail;
    e.df2_ingest_forward = tail;
}

static void ncx_df2_prefill_done(Engine& e) {
    if (!e.df2_enabled) return;
    e.df2_capture = true;
    e.df2_ingest_forward = true;
}

static void ncx_df2_capture_mixer(Engine& e, const Layer& l, int T) {
    if (!e.df2_capture || !e.df2 || !e.df2_tap_buf) return;
    const int b = (int)(&l - e.L.data());
    if (b < 0 || b >= (int)e.df2_tap_slots.size()) return;
    const int slot = e.df2_tap_slots[(size_t)b];
    if (slot < 0) return;
    if (T > e.df2_capture_rows) {
        std::fprintf(stderr, "ncx df2: rows %d exceed capture capacity %d\n", T, e.df2_capture_rows);
        std::exit(4);
    }
    const int64_t stride = (int64_t)e.df2->n_taps() * H;
    ncx::df2::launch_bf16_to_f32_strided((const uint16_t*)e.d_normed,
                                         e.df2_tap_buf + (size_t)slot * H, T, H, stride, e.st);
}

static void ncx_df2_capture_forward(Engine& e, int T, int pos0) {
    if (!e.df2_capture || !e.df2) return;
    if (T > e.df2_capture_rows) {
        std::fprintf(stderr, "ncx df2: forward rows %d exceed capture capacity %d\n", T, e.df2_capture_rows);
        std::exit(4);
    }
    const int final_slot = e.df2->n_taps() - 1;
    const int64_t stride = (int64_t)e.df2->n_taps() * H;
    ncx::df2::launch_bf16_to_f32_strided((const uint16_t*)e.d_final_h,
                                        e.df2_tap_buf + (size_t)final_slot * H, T, H, stride, e.st);
    if (e.df2_ingest_forward) {
        std::string err;
        if (!ncx_df2_ingest_forward(e, pos0, T, err)) {
            std::fprintf(stderr, "ncx df2: ingestion failed: %s\n", err.c_str());
            std::exit(2);
        }
    }
}

static bool ncx_df2_init(Engine& e, const std::string& path, std::string& err) {
    if (e.df2) { err = "ncx df2: already initialized"; return false; }
    if (e.peer || e.peer_pool || e.tp_on() || e.split_on()) {
        err = "ncx df2: peer/TP2/layer-split targets are not supported";
        return false;
    }
    if (e.pack.is_gguf) {
        err = "ncx df2: GGUF packed block ids do not carry original Megatron tap ids";
        return false;
    }
    if (e.pp_on) {
        err = "ncx df2: pipeline/super-batch prefill is not supported";
        return false;
    }
    std::unique_ptr<ncx::df2::LinearDrafter> d(new ncx::df2::LinearDrafter());
    if (!d->load(path, 0, err)) return false;
    if (d->hidden() != H || d->layers() < 1 || d->n_taps() < 2) {
        err = "ncx df2: target/drafter geometry mismatch"; return false;
    }
    if (!e.embed_t || e.embed_t->code != ncx::C_S8_K || e.embed_t->rows() != VOCAB || e.embed_t->cols() != H ||
        e.lm_head.code != ncx::C_S8_K || !e.lm_head.q || !e.lm_head.sc) {
        err = "ncx df2: this adapter requires S8_K target embedding and LM-head tensors"; return false;
    }
    if (d->reduction() != "next_layer_mix" && d->reduction() != "readout") {
        err = "ncx df2: requires next_layer_mix or readout taps"; return false;
    }
    if (d->target_layers() <= 0 || !d->capture_final_norm() || d->tap_layers().back() != d->target_layers()) {
        err = "ncx df2: missing final-norm target contract"; return false;
    }
    ncx::df2::LinearDrafter::Target target;
    target.embedding_host = e.emb_host.data();
    target.embedding_bytes = e.embed_t ? e.embed_t->bytes : 0;
    target.embedding_code = e.embed_t ? e.embed_t->code : 0;
    target.embedding_cols = H;
    target.embedding_fwht = e.embed_t ? e.embed_t->fwht : false;
    target.e8p = e.d_e8p;
    target.head_q = e.lm_head.q;
    target.head_sc = e.lm_head.sc;
    target.head_rows = VOCAB;
    target.head_cols = H;
    target.head_fwht = e.lm_head.fwht;
    if (!d->bind_target(target, err)) return false;

    std::vector<ncx::df2::host::TapLayer> tap_layers;
    tap_layers.reserve(e.L.size());
    int logical = 0;
    for (const Layer& l : e.L) {
        // DF2P taps name original Megatron sublayers.  The vector index is the
        // packed NCX block; l.lid is the original id from all_megatron_layer_ids.
        tap_layers.push_back({l.lid, l.mixer != 0});
        logical += (l.mixer != 0 ? 1 : 0) + (l.ffn != 0 ? 1 : 0);
    }
    std::vector<int> slots;
    if (!ncx::df2::host::map_target_taps(tap_layers, d->tap_layers(), d->target_layers(), slots, err)) return false;
    // This is a topology sanity check, not the tap lookup itself: E-only
    // Megatron entries can be omitted from the packed array.
    if (logical != d->target_layers()) {
        err = "ncx df2: logical target layer count mismatch"; return false;
    }
    std::fprintf(stderr, "[ncx] DFlash2 taps (original Megatron -> packed NCX):");
    for (int slot = 0; slot + 1 < d->n_taps(); ++slot) {
        for (size_t b = 0; b < slots.size(); ++b) {
            if (slots[b] == slot) std::fprintf(stderr, " %d->%zu", e.L[b].lid, b);
        }
    }
    std::fprintf(stderr, "; final-norm=%d\n", d->target_layers());
    const size_t rows = (size_t)std::max({8, e.Tmax, e.Tcap});
    const size_t bytes = rows * (size_t)d->n_taps() * H * sizeof(float);
    float* tap_buf = nullptr;
    if (cudaMalloc((void**)&tap_buf, bytes) != cudaSuccess) {
        err = std::string("ncx df2: tap allocation: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    e.df2 = d.release();
    e.df2_tap_buf = tap_buf;
    e.df2_tap_bytes = bytes;
    e.df2_tap_slots = std::move(slots);
    e.df2_capture_rows = (int)rows;
    e.df2_enabled = true;
    e.df2_capture = true;
    e.df2_ingest_forward = true;
    e.df2->reset();
    return true;
}
