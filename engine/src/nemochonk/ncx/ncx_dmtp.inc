// ncx_dmtp.inc - DMTP-5 speculative decoding on top of the ncx engine (included by ncx_main.cu, inside the anonymous namespace).
// Algorithm = the pack's reference `speculative_generate_dmtp5` (04_dmtp5_export_7gates_and_r2.py), with the verification done as ONE
// batched trunk forward of [y_cur, drafts...] and a GDP state rollback instead of sequential T=1 steps:
//   Pass 1: MTP block on (y_cur, h_cur) -> d0 through the 32K MXFP4 draft head
//   Pass 2: 4 parallel LoRA slots on (d0, h_cur) -> up to 4 more drafts (LiteTree top-8 bilinear rescoring, D-Cut confidence gate)
//   verify: trunk over [y_cur, d0..], accept the longest matching prefix, emit the first mismatching target token as the bonus.

static inline float h_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float h_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool Engine::load_dmtp(const std::string& path) {
    Mtp& m = mtp;
    std::string err;
    if (!m.pack.open(path, err)) { std::fprintf(stderr, "dmtp5 open: %s\n", err.c_str()); return false; }
    if (!m.pack.read_sec1(err)) { std::fprintf(stderr, "dmtp5 read: %s\n", err.c_str()); return false; }
    double t0 = now_s();
    size_t fb_before = 0, tb_before = 0;
    ncx_mem_info(&fb_before, &tb_before);
    const size_t used_before = tb_before - fb_before;

    m.hot_experts = std::getenv("NCX_MTP_HOT_EXPERTS") ? std::atoi(std::getenv("NCX_MTP_HOT_EXPERTS")) : 64;
    if (m.hot_experts <= 0 || m.hot_experts >= NEXP) m.hot_experts = NEXP;
    m.topk = std::getenv("NCX_MTP_TOPK") ? std::max(1, std::min(TOPK, std::atoi(std::getenv("NCX_MTP_TOPK")))) : 6;
    {
        int w_req = std::getenv("NCX_MTP_WINDOW") ? std::atoi(std::getenv("NCX_MTP_WINDOW"))
                                                  : ((arch.vram_bytes >= (size_t)36 << 30) ? 16384 : 8192);
        w_req = std::max(1024, std::min(32768, w_req));
        int wp2 = 1024;
        while ((wp2 << 1) <= w_req) wp2 <<= 1;
        m.W_mtp = wp2;
    }

    P = &m.pack;
    m.norm_e = up_bf16("mtp_norm_e.weight", 1, H);
    m.norm_h = up_bf16("mtp_norm_h.weight", 1, H);
    m.norm_out = up_bf16("mtp_norm.weight", 1, H);
    m.linear = up_q("mtp_linear.weight", H, 2 * H);
    Layer& l = m.l;
    const std::string p = "mtp_layers.0.";
    l.mixer = 2;
    l.ffn = 2;
    l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
    Dsa& d = l.dsa;
    d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
    d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
    d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
    d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
    // Indexer-free MTP: skip all 7 attention.indexer.* tensors and full max_ctx BF16 kc/vc/ikc;
    // allocate bounded power-of-2 symmetric-INT8 NoPE KV ring instead (~4 MiB @ 8K, ~8 MiB @ 16K).
    m.kc_i8 = dalloc<int8_t>((size_t)m.W_mtp * ATT_HD, &bytes_state);
    m.vc_i8 = dalloc<int8_t>((size_t)m.W_mtp * ATT_HD, &bytes_state);
    m.ks_f32 = dalloc<float>((size_t)m.W_mtp, &bytes_state);
    m.vs_f32 = dalloc<float>((size_t)m.W_mtp, &bytes_state);
    m.d_ring_meta = dalloc<ncx::MtpRingMeta>(1, &bytes_state);
    CK(cudaMallocHost(&m.h_ring_meta, sizeof(ncx::MtpRingMeta)));
    l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
    l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
    l.gate = up_bf16(p + "gate.weight", NEXP, H);
    l.router_bias = up_f32(p + "router_biases", NEXP);
    l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
    l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
    l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
    l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
    // adapter
    m.slot_pos = up_bf16("dmtp5.slot_pos_emb", 4, H);
    m.lora_A = up_bf16("dmtp5.lora_A", 4 * 64, 2 * H);
    m.lora_B = up_bf16("dmtp5.lora_B", 4 * H, 64);
    m.w_tree = up_bf16("dmtp5.W_tree", 4 * 64, H);
    {
        const ncx::Tensor* cw = need("dmtp5.conf_head.weight");
        const ncx::Tensor* cb2 = need("dmtp5.conf_head.bias");
        m.conf_w.assign((const float*)P->ptr(*cw), (const float*)P->ptr(*cw) + H);
        m.conf_b = *(const float*)P->ptr(*cb2);
    }
    // Hot-64 MXFP4-only MTP experts (~204 MiB instead of 939 MiB, zero S2_E8P / FWHT in MTP)
    int n_loaded_exp = 0;
    size_t mtp_exp_bytes = 0;
    {
        if (m.pack.experts.size() != (size_t)NEXP) {
            std::fprintf(stderr, "dmtp5: expected %d experts, found %zu\n", NEXP, m.pack.experts.size());
            return false;
        }
        std::vector<ncx::ExpDesc> tab((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        std::vector<uint8_t> h_mask((size_t)NEXP, 0);
        if (m.hot_experts < NEXP) {
            std::vector<int> keep;
            keep.reserve((size_t)m.hot_experts);
            for (int i = 0; i < NEXP && (int)keep.size() < m.hot_experts; ++i) {
                const ncx::Expert& x = m.pack.experts[(size_t)i];
                if (x.c1 == ncx::C_MXFP4 && x.c2 == ncx::C_MXFP4) keep.push_back(i);
            }
            if (keep.empty()) {
                for (int i = 0; i < NEXP && (int)keep.size() < m.hot_experts; ++i) keep.push_back(i);
            }
            size_t tot = 0;
            std::vector<size_t> offs(keep.size());
            for (size_t k = 0; k < keep.size(); ++k) {
                offs[k] = tot;
                tot += ((size_t)m.pack.experts[(size_t)keep[k]].bytes + 255u) & ~(size_t)255u;
            }
            m.d_sec4 = dalloc<uint8_t>(tot, &bytes_experts);
            mtp_exp_bytes = tot;
            std::vector<uint8_t> hb;
            for (size_t k = 0; k < keep.size(); ++k) {
                const int e = keep[k];
                const ncx::Expert& x = m.pack.experts[(size_t)e];
                hb.resize(x.bytes);
                if (!m.pack.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "dmtp5 hot expert read failed\n"); return false; }
                CK(cudaMemcpy(m.d_sec4 + offs[k], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                uint16_t fl = x.flags;
                if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
                tab[(size_t)e].base = m.d_sec4 + offs[k];
                tab[(size_t)e].w2off = x.w2off;
                tab[(size_t)e].c1 = x.c1;
                tab[(size_t)e].c2 = x.c2;
                tab[(size_t)e].flags = fl;
                h_mask[(size_t)e] = 1;
            }
            n_loaded_exp = (int)keep.size();
            m.d_res_mask = dalloc<uint8_t>((size_t)NEXP, &bytes_experts);
            CK(cudaMemcpy(m.d_res_mask, h_mask.data(), (size_t)NEXP, cudaMemcpyHostToDevice));
        } else {
            const uint64_t n4 = m.pack.sec_len[4];
            m.d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
            mtp_exp_bytes = (size_t)n4;
            const size_t CH = 128ull << 20;
            std::vector<uint8_t> hb;
            for (uint64_t o = 0; o < n4; o += CH) {
                const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                hb.resize(n);
                if (!m.pack.pread_all(hb.data(), m.pack.sec_off[4] + o, n)) { std::fprintf(stderr, "dmtp5 expert read failed\n"); return false; }
                CK(cudaMemcpy(m.d_sec4 + o, hb.data(), n, cudaMemcpyHostToDevice));
            }
            for (size_t i = 0; i < tab.size(); ++i) {
                const ncx::Expert& x = m.pack.experts[i];
                uint16_t fl = x.flags;
                if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
                tab[i].base = m.d_sec4 + (x.off - m.pack.sec_off[4]);
                tab[i].w2off = x.w2off;
                tab[i].c1 = x.c1;
                tab[i].c2 = x.c2;
                tab[i].flags = fl;
            }
            n_loaded_exp = NEXP;
            m.d_res_mask = nullptr;
        }
        m.d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(m.d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    P = &pack;
    // the 32K draft head lives in Section 2 of the TRUNK pack (draft32k_ids_i32 + draft32k_mxfp4_slab)
    {
        const ncx::Json* lay = pack.manifest.get("section2_layout");
        const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
        const ncx::Json* js = lay ? lay->get("draft32k_mxfp4_slab") : nullptr;
        if (!ji || !js) { std::fprintf(stderr, "trunk pack has no draft32k head\n"); return false; }
        const uint64_t oi = pack.sec_off[2] + (uint64_t)ji->get("offset")->i64();
        const uint64_t os = pack.sec_off[2] + (uint64_t)js->get("offset")->i64();
        const uint64_t bs = (uint64_t)js->get("bytes")->i64();
        m.ids32k.resize(32768);
        if (!pack.pread_all(m.ids32k.data(), oi, 32768 * 4)) return false;
        std::vector<uint8_t> hb((size_t)bs);
        if (!pack.pread_all(hb.data(), os, bs)) return false;
        ensure_stage((size_t)bs);
        CK(cudaMemcpy(d_stage, hb.data(), (size_t)bs, cudaMemcpyHostToDevice));
        m.head = dalloc<bf16>((size_t)32768 * H, &bytes_trunk);
        ncx::launch_decode_bf16(ncx::C_MXFP4, d_stage, 32768, H, false, d_e8p, m.head, st);
        CK(cudaStreamSynchronize(st));
        if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }
    }
    m.pack.release_sec1();
    m.scratch_rows = std::max(8, std::min(Tmax, 256));
    const size_t T = (size_t)m.scratch_rows;
    m.pe = dalloc<bf16>(T * H);
    m.ph = dalloc<bf16>(T * H);
    m.pair = dalloc<bf16>(T * 2 * H);
    m.u0 = dalloc<bf16>(T * H);
    m.u1 = dalloc<bf16>(T * H);
    m.out = dalloc<bf16>(T * H);
    m.h_prev = dalloc<bf16>(H);
    m.hid4 = dalloc<bf16>(4 * H);
    m.slot_off = dalloc<bf16>(4 * H);
    m.pair1 = dalloc<bf16>(2 * H);
    m.hlow = dalloc<bf16>(4 * 64);
    m.delta = dalloc<bf16>(4 * H);
    m.qbuf = dalloc<bf16>(4 * 64 + 64);
    m.cproj = dalloc<bf16>(64 * 64);
    m.pall = dalloc<bf16>(4 * 64 * 64);
    m.d_lg = dalloc<float>((size_t)4 * 32768);
    m.d_tp = dalloc<int>(32);
    m.d_tv = dalloc<float>(32);
    m.d_pm = dalloc<float>(4);
    // GDP state history + rollback descriptors
    std::vector<NcRollbackDesc> desc;
    for (auto& L2 : L) {
        if (L2.mixer != 1) continue;
        Gdp& g = L2.gdp;
        g.q_hist = dalloc<bf16>((size_t)HIST_SLOTS * DQ * 3, &bytes_state);
        g.k_hist = dalloc<bf16>((size_t)HIST_SLOTS * DK * 3, &bytes_state);
        g.v_hist = dalloc<bf16>((size_t)HIST_SLOTS * DV * 3, &bytes_state);
        g.ssm_hist = dalloc<float>((size_t)HIST_SLOTS * GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
        desc.push_back({g.q_conv, g.q_hist, (unsigned long long)DQ * 3 * 2});
        desc.push_back({g.k_conv, g.k_hist, (unsigned long long)DK * 3 * 2});
        desc.push_back({g.v_conv, g.v_hist, (unsigned long long)DV * 3 * 2});
        desc.push_back({g.ssm, g.ssm_hist, (unsigned long long)GDP_HEADS * GDP_V * GDP_QK * 4});
    }
    m.n_rb = (int)desc.size();
    m.rb_max = (size_t)GDP_HEADS * GDP_V * GDP_QK * 4;
    m.d_rb = dalloc<NcRollbackDesc>(desc.size());
    CK(cudaMemcpy(m.d_rb, desc.data(), desc.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
    if (!d_amax_id) { d_amax_id = dalloc<int32_t>(8); d_amax_val = dalloc<float>(8); }
    m.dcut = acfg.dcut;
    m.loaded = true;
    size_t fb_after = 0, tb_after = 0;
    ncx_mem_info(&fb_after, &tb_after);
    const double mtp_delta_mib = ((double)(tb_after - fb_after) - (double)used_before) / 1048576.0;
    std::fprintf(stderr, "[ncx] DMTP-5 loaded: %d/%d experts (%.1f MiB, top_k=%d), INT8 KV ring W=%d (%.1f MiB, no indexer), total delta %.1f MiB (%.3f GiB) in %.1fs\n",
                 n_loaded_exp, NEXP, mtp_exp_bytes / 1048576.0, m.topk, m.W_mtp,
                 ((size_t)m.W_mtp * (ATT_HD * 2 + 8)) / 1048576.0, mtp_delta_mib, mtp_delta_mib / 1024.0, now_s() - t0);
    return true;
}

// MTP block on N (token, trunk-hidden) pairs: out = m.out [N, 3072]
void Engine::mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit) {
    Mtp& m = mtp;
    Layer& l = m.l;
    Dsa& d = l.dsa;
    const int64_t NH = (int64_t)N * H;
    embed_rows(tok, N);  // d_emb [N, H]
    nc_rmsnorm_bf16(d_emb, m.norm_e, m.pe, N, H, EPS, st);
    nc_rmsnorm_bf16(hidden, m.norm_h, m.ph, N, H, EPS, st);
    nc_concat_bf16(m.pe, m.ph, m.pair, N, H, st);
    qlin(m.linear, m.pair, N, m.u0);
    if (slot_off) nc_add_bf16(m.u0, slot_off, m.u0, NH, st);
    nc_rmsnorm_bf16(m.u0, l.attn_norm, d_normed, N, H, EPS, st);
    // Indexer-free bounded INT8 NoPE dense 16:1 MQA ring
    qlin(d.wq, d_normed, N, d_dsa_q);
    nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, N, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, N, ATT_HD, H, st);
    ncx::launch_mtp_kv_ring_append(d_dsa_k, d_dsa_v, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, nullptr, m.mpos, N, m.W_mtp, st);
    const int kv_len = std::max(1, std::min(m.W_mtp, (m.mpos + N) - m.mpos_lo));
    const int n_splits = (kv_len <= 128) ? 1 : std::min(32, (kv_len + 63) / 64);
    ncx::launch_mtp_mqa_ring(d_dsa_q, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, nullptr, m.mpos, m.mpos_lo, N, m.W_mtp,
                             n_splits, d_split_o, d_split_ml, d_dsa_o, st);
    qlin(d.wo, d_dsa_o, N, d_mixer);
    m.ring_max_written = std::max(m.ring_max_written, m.mpos + N);

    nc_rmsnorm_bf16(m.u0, l.sc_norm, d_shortcut, N, H, EPS, st);
    nc_add_bf16(m.u0, d_mixer, m.u1, NH, st);
    nc_rmsnorm_bf16(m.u1, l.ffn_norm, d_ffn_in, N, H, EPS, st);
    // shortcut MoE: routed experts read x_sc (resident-masked top-k), shared expert reads x_ffn
    nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, N, NEXP, H, st);
    ncx::launch_mtp_router_topk(d_router, l.router_bias, m.d_res_mask, d_topk_ids, d_topk_wts, N, NEXP, m.topk, ROUTED_SCALE, st);
    nc_bf16_linear(cb, d_shortcut, l.down, d_latent, N, LAT, H, st);
    ncx::launch_routed_experts(m.d_exp, d_topk_ids, d_topk_wts, d_latent, N, m.topk, CLAMP, d_e8p, xs, d_zroute, st);
    nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, N, LAT, EPS, st);
    nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, N, H, LAT, st);
    qlin(l.sh_w1, d_ffn_in, N, d_shared_inter);
    qlin_act(l.sh_w2, d_shared_inter, N, d_shared_out);
    ncx::launch_mtp_res3_rmsnorm(m.u1, d_shared_out, d_routed_out, m.norm_out, m.out, N, H, EPS, st);
    if (commit) m.mpos += N;
}

void Engine::argmax_rows(int n, int* out) {
    for (int i = 0; i < n; ++i) nc_argmax_f32(d_logits + (size_t)i * VOCAB, VOCAB, d_amax_id + i, d_amax_val + i, st);
    int32_t r[8] = {};
    CK(cudaMemcpyAsync(r, d_amax_id, (size_t)n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < n; ++i) out[i] = (int)r[i];
}

// greedy generation; use_spec=false is the plain T=1 path (same entry point so the two can be compared)
int Engine::spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec) {
    Mtp& m = mtp;
    const int EOS = 2;
    reset();
    m.reset_ring(0);
    out.clear();
    const int Pn = (int)prompt.size();
    bool have_prev = false;
    for (int o = 0; o < Pn; o += Tmax) {
        const int T = std::min(Tmax, Pn - o);
        forward(prompt.data() + o, T);
        if (use_spec) {
            const int first_cell = std::max(0, (Pn - 1) - m.W_mtp);
            const int c_beg = have_prev ? (o - 1) : o;
            const int c_end = o + T - 1;
            const int run_beg = std::max(c_beg, first_cell);
            const int run_end = std::min(c_end, Pn - 1);
            if (run_beg < run_end) {
                if (m.mpos < run_beg) { m.mpos = run_beg; m.mpos_lo = std::max(m.mpos_lo, run_beg); }
                if (have_prev && run_beg == o - 1) {
                    int t0 = prompt[(size_t)o];
                    mtp_forward(&t0, m.h_prev, 1, nullptr, true);
                    if (run_end > o) {
                        for (int off = 0; off < run_end - o; off += m.scratch_rows) {
                            const int n = std::min(m.scratch_rows, (run_end - o) - off);
                            mtp_forward(prompt.data() + o + 1 + off, d_final_h + (size_t)off * H, n, nullptr, true);
                        }
                    }
                } else {
                    for (int off = 0; off < run_end - run_beg; off += m.scratch_rows) {
                        const int n = std::min(m.scratch_rows, (run_end - run_beg) - off);
                        mtp_forward(prompt.data() + run_beg + 1 + off, d_final_h + (size_t)(run_beg - o + off) * H, n, nullptr, true);
                    }
                }
            } else if (c_end > m.mpos) {
                m.mpos = c_end;
                m.mpos_lo = std::max(m.mpos_lo, c_end);
            }
            if (o + T - 1 >= first_cell - 1 || o + T == Pn) {
                CK(cudaMemcpyAsync(m.h_prev, d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, st));
                have_prev = true;
            }
        }
        if (o + T == Pn) logits(T - 1, 1);
    }
    int y_cur = argmax_row0();
    out.push_back(y_cur);
    if (!use_spec) {
        while ((int)out.size() < max_new && y_cur != EOS) {
            forward(&y_cur, 1);
            logits(0, 1);
            y_cur = argmax_row0();
            out.push_back(y_cur);
        }
        return (int)out.size();
    }
    // h_cur = hidden of the last prompt token = m.h_prev
    std::vector<uint16_t> hs_host(4 * H), emb_host_rows((size_t)40 * H), tmp;
    std::vector<float> lg((size_t)4 * 32768);
    while ((int)out.size() < max_new && y_cur != EOS) {
        ++m.cycles;
        const double tc0 = now_s();
        // ---- Pass 1 ----
        mtp_forward(&y_cur, m.h_prev, 1, nullptr, true);
        nc_bf16_linear_f32(cb, m.out, m.head, m.d_lg, 1, 32768, H, st);
        ncx::launch_top8_softmax(m.d_lg, 1, 32768, m.d_tp, m.d_tv, m.d_pm, st);
        CK(cudaMemcpyAsync(m.h_tp, m.d_tp, 8 * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(m.h_pm, m.d_pm, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const int a1 = m.h_tp[0];
        const float p1_max = m.h_pm[0];
        const int d0 = m.ids32k[(size_t)a1];
        std::vector<int> chain{d0};
        const int rem = max_new - (int)out.size();
        if (p1_max >= m.dcut && d0 != EOS && rem > 1) {
            // ---- Pass 2: 4 parallel slots on (d0, h_cur) ----
            int d0x4[4] = {d0, d0, d0, d0};
            // pair_1 = [norm_e(embed(d0)), norm_h(h_cur)]
            embed_rows(&d0, 1);
            nc_rmsnorm_bf16(d_emb, m.norm_e, m.pe, 1, H, EPS, st);
            nc_rmsnorm_bf16(m.h_prev, m.norm_h, m.ph, 1, H, EPS, st);
            nc_concat_bf16(m.pe, m.ph, m.pair1, 1, H, st);
            nc_bf16_linear(cb, m.pair1, m.lora_A, m.hlow, 1, 4 * 64, 2 * H, st);  // [1, 256]
            for (int s = 0; s < 4; ++s) nc_bf16_linear(cb, m.hlow + s * 64, m.lora_B + (size_t)s * H * 64, m.delta + (size_t)s * H, 1, H, 64, st);
            nc_add_bf16(m.delta, m.slot_pos, m.slot_off, 4 * H, st);
            for (int s = 0; s < 4; ++s) CK(cudaMemcpyAsync(m.hid4 + (size_t)s * H, m.h_prev, (size_t)H * 2, cudaMemcpyDeviceToDevice, st));
            mtp_forward(d0x4, m.hid4, 4, m.slot_off, false);
            nc_bf16_linear_f32(cb, m.out, m.head, m.d_lg, 4, 32768, H, st);
            ncx::launch_top8_softmax(m.d_lg, 4, 32768, m.d_tp, m.d_tv, m.d_pm, st);
            CK(cudaMemcpyAsync(m.h_tp, m.d_tp, 32 * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(m.h_tv, m.d_tv, 32 * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(m.h_pm, m.d_pm, 4 * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(hs_host.data(), m.out, (size_t)4 * H * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const int max_extra = std::min(4, rem - 1);
            // top-8 candidates per slot (computed on the GPU)
            int cand[4][8];
            float cval[4][8];
            float p_top[4];
            for (int s = 0; s < 4; ++s) {
                p_top[s] = m.h_pm[s];
                for (int k = 0; k < 8; ++k) { cval[s][k] = m.h_tv[s * 8 + k]; cand[s][k] = m.ids32k[(size_t)m.h_tp[s * 8 + k]]; }
            }
            // embeddings: row 0 = d0, rows 1 + 8 s + k = candidate k of slot s; and LiteTree projections on the GPU
            int ids33[33];
            ids33[0] = d0;
            for (int s = 0; s < 4; ++s) for (int k = 0; k < 8; ++k) ids33[1 + 8 * s + k] = (s < max_extra) ? cand[s][k] : d0;
            embed_rows(ids33, 33);
            nc_bf16_linear(cb, d_emb, m.w_tree, m.cproj, 33, 64, H, st);  // W_tree[0]: [33, 64]
            for (int s = 0; s < 4; ++s) {
                nc_bf16_linear(cb, m.out + (size_t)s * H, m.w_tree + (size_t)s * 64 * H, m.qbuf + s * 64, 1, 64, H, st);                   // q = W_tree[s] h_slot
                nc_bf16_linear(cb, d_emb, m.w_tree + (size_t)((s + 1) % 4) * 64 * H, m.pall + (size_t)s * 33 * 64, 33, 64, H, st);       // p rows
            }
            std::vector<uint16_t> cp(33 * 64), qb(4 * 64), pa((size_t)4 * 33 * 64);
            CK(cudaMemcpyAsync(cp.data(), m.cproj, cp.size() * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(qb.data(), m.qbuf, qb.size() * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(pa.data(), m.pall, pa.size() * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const float rs = 1.0f / std::sqrt(64.0f);
            float cum_conf = std::max(p1_max, 0.5f);
            int prev_row = 0;  // row of the previously chosen token in ids33
            for (int s = 0; s < max_extra; ++s) {
                float cl = m.conf_b;
                for (int i = 0; i < H; ++i) cl += m.conf_w[(size_t)i] * bf2f(hs_host[(size_t)s * H + i]);
                const float conf_s = h_sigmoid(cl);
                int best_k = 0;
                float best_v = -1e30f;
                for (int k = 0; k < 8; ++k) {
                    float sc = 0;
                    for (int r = 0; r < 64; ++r) {
                        const float q = bf2f(qb[(size_t)s * 64 + r]);
                        const float pp = bf2f(pa[((size_t)s * 33 + prev_row) * 64 + r]);
                        sc += h_silu(q) * (pp * rs) * bf2f(cp[(size_t)(1 + 8 * s + k) * 64 + r]);
                    }
                    sc *= rs;
                    const float tot = cval[s][k] + sc;
                    if (tot > best_v) { best_v = tot; best_k = k; }
                }
                const int best_c = cand[s][best_k];
                const float step_conf = 0.5f * conf_s + 0.5f * p_top[s];
                cum_conf *= std::max(step_conf, 0.35f);
                if (cum_conf < m.dcut && s > 0) break;
                chain.push_back(best_c);
                prev_row = 1 + 8 * s + best_k;
                if (best_c == EOS) break;
            }
        }
        const int K = (int)chain.size();
        m.drafted += (uint64_t)K;
        const double tcv = now_s(); m.t_draft += tcv - tc0;
        // ---- batched verification: trunk over [y_cur, chain...] with GDP history ----
        std::vector<int> vt((size_t)K + 1);
        vt[0] = y_cur;
        for (int i = 0; i < K; ++i) vt[(size_t)i + 1] = chain[(size_t)i];
        const int pos0 = pos;
        record_hist = true;
        forward(vt.data(), K + 1);
        record_hist = false;
        logits(0, K + 1);
        int am[8];
        argmax_rows(K + 1, am);
        int n_acc = 0;
        while (n_acc < K && am[n_acc] == chain[(size_t)n_acc]) ++n_acc;
        // emit accepted drafts and the bonus target token
        bool stop = false;
        for (int j = 0; j < n_acc && !stop; ++j) {
            if ((int)out.size() >= max_new) { stop = true; break; }
            out.push_back(chain[(size_t)j]);
            if (chain[(size_t)j] == EOS) stop = true;
        }
        const int bonus = am[n_acc];
        if (!stop && (int)out.size() < max_new) out.push_back(bonus);
        m.accepted += (uint64_t)n_acc;
        m.emitted += (uint64_t)n_acc + 1;
        const double tcp = now_s(); m.t_verify += tcp - tcv;
        // roll the GDP state and the KV position back to "after y_cur + n_acc drafts"
        nc_rollback_copy(m.d_rb, m.n_rb, n_acc, m.rb_max, st);
        pos = pos0 + n_acc + 1;
        // MTP cache sync: pairs (chain[j], h after token j) for the accepted drafts
        if (n_acc > 0 && !stop && (int)out.size() < max_new) mtp_forward(chain.data(), d_final_h, n_acc, nullptr, true);
        CK(cudaMemcpyAsync(m.h_prev, d_final_h + (size_t)n_acc * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, st));
        y_cur = bonus;
        m.t_post += now_s() - tcp;
        if (stop) break;
    }
    return (int)out.size();
}
