// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every 4096 prompt tokens, the end of each prompt, and the end of each generation. A request
// resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1 token to forward, to get
// logits). Every checkpoint is also validated against the tokens that currently occupy the live KV, because a later request that
// diverged overwrote the KV beyond its common prefix.

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

static bool ncx_hash_file(const std::string& path, uint64_t& hash_out, uint64_t& bytes_out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint64_t h = 14695981039346656037ull;
    uint64_t tot = 0;
    uint8_t buf[65536];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        tot += n;
        for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    }
    const bool ok = !std::ferror(fp);
    std::fclose(fp);
    if (!ok) return false;
    hash_out = h;
    bytes_out = tot;
    return true;
}

static bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

static bool ncx_imgs_match_live(const std::vector<NcxImgSig>& c_imgs, const std::vector<NcxImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes || c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    c.blob.resize(ncx_ckpt_layer_bytes() * 32);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + ncx_ckpt_layer_bytes() > c.blob.size()) c.blob.resize(off + ncx_ckpt_layer_bytes());
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    c.blob.resize(off);
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    if (e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
        e.mtp.mpos_lo = std::min(e.mtp.mpos, std::max(e.mtp.mpos_lo, e.mtp.ring_max_written - e.mtp.W_mtp));
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Opt-in host-RAM conversation parking (--conversation-cache-mib): snapshots all live GDP recurrent checkpoints
// (NcxCkpt) and the 8 DSA attention KV layers [0, saved_len) + Fast Partial-MTP INT8 ring so switching chats
// restores any matching checkpoint prefix over PCIe instead of re-prefilling from token 0.
struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int prompt_len = 0;  // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

static size_t ncx_dsa_kv_layer_bytes(const Engine& e, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    return (size_t)len * (2 * kv_rb + (size_t)IDX_HD * 2);
}

static size_t ncx_mtp_ring_bytes(const Engine& e) {
    if (!e.mtp.loaded || !e.mtp.kc_i8 || e.mtp.W_mtp <= 0) return 0;
    return (size_t)e.mtp.W_mtp * ((size_t)ATT_HD * 2 + 8);
}

static size_t ncx_park_need_bytes(const Engine& e, int len, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                                  const std::vector<NcxCkpt>& cks) {
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    size_t bytes = n_dsa * ncx_dsa_kv_layer_bytes(e, len) + (size_t)len * sizeof(int);
    bool has_end = false;
    bool need_mtp = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        if (c.toks.size() == (size_t)len) has_end = true;
        if (c.mtp_ok) need_mtp = true;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        bytes += ncx_ckpt_layer_bytes() * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static void ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          const std::vector<NcxCkpt>& cks) {
    const int len = e.pos;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.imgs = live_imgs;
    p.ckpts.clear();
    bool has_end = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        p.ckpts.push_back(c);
        if (c.toks.size() == (size_t)len) has_end = true;
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c);
        p.ckpts.push_back(std::move(end_c));
    }
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)len * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ikc_b = (size_t)len * IDX_HD * 2;
    const size_t lb = kc_b + vc_b + ikc_b;
    p.dsa_kv.resize(n_dsa * lb);
    size_t off = 0;
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        uint8_t* b = p.dsa_kv.data() + off;
        CK(cudaMemcpyAsync(b, l.dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b, l.dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b + vc_b, l.dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        off += lb;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
    bool any_mtp = false;
    if (mtp_valid) {
        for (const auto& c : p.ckpts) if (c.mtp_ok) { any_mtp = true; break; }
    } else {
        for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
    }
    if (mtp_valid && any_mtp) {
        p.mtp_mpos = e.mtp.mpos;
        p.mtp_mpos_lo = e.mtp.mpos_lo;
        p.mtp_ring_max = e.mtp.ring_max_written;
        p.mtp_w = e.mtp.W_mtp;
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        p.mtp_ring.resize(2 * kb + 2 * sb);
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
}

static bool ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck, size_t& h2d_bytes_out) {
    const int pc = (int)ck.toks.size();
    e.reset();
    e.mtp.reset_ring(0);
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc)) {
            std::fprintf(stderr, "[ncx] elastic KV: out of memory restoring %d tokens\n", pc);
            return false;
        }
    }
    e.kv_ensure(pc);
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = saved_kc_b + saved_vc_b + saved_ikc_b;
    const size_t copy_kc_b = (size_t)pc * kv_rb;
    const size_t copy_vc_b = copy_kc_b;
    const size_t copy_ikc_b = (size_t)pc * IDX_HD * 2;
    size_t h2d_bytes = 0;
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        const uint8_t* b = p.dsa_kv.data() + off;
        CK(cudaMemcpyAsync(l.dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        h2d_bytes += copy_kc_b + copy_vc_b + copy_ikc_b;
        off += saved_lb;
    }
    if (e.mtp.loaded && ck.mtp_ok && p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty()) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos_lo = p.mtp_mpos_lo;
        e.mtp.ring_max_written = p.mtp_ring_max;
        h2d_bytes += p.mtp_ring.size();
    }
    ncx_ckpt_restore(e, ck);
    h2d_bytes += ck.blob.size() + (ck.mtp_ok ? ck.hprev.size() * 2 : 0);
    h2d_bytes_out = h2d_bytes;
    return true;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int id) -> float {
        const float v = lg[(size_t)id];
        return std::isfinite(v) ? v : -1e30f;
    };
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return safe_lg(a) > safe_lg(b); });
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p((size_t)n);
    const double mx = safe_lg(idx[0]);
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((safe_lg(idx[(size_t)i]) - mx) / temp); sum += p[(size_t)i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return idx[(size_t)i]; }
    return idx[0];
}

static int ncx_sample_cands(ncx::LogitCand* cands, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    const int n_sort = std::min(cnt, (top_k > 0 ? std::min(NC, top_k) : NC));
    if (cnt > n_sort) {
        std::partial_sort(cands, cands + n_sort, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
            return a.val > b.val || (a.val == b.val && a.id < b.id);
        });
    } else {
        std::sort(cands, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
            return a.val > b.val || (a.val == b.val && a.id < b.id);
        });
    }
    const int n = n_sort;
    double p[512];
    const double mx = cands[0].val;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { p[i] = std::exp((cands[i].val - mx) / temp); sum += p[i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cands[0].id;
    for (int i = 0; i < n; ++i) p[i] /= sum;
    int keep = n;
    if (min_p > 0.f) { for (int i = 0; i < n; ++i) if (p[i] < (double)min_p * p[0]) { keep = i; break; } }
    if (keep < 1) keep = 1;
    if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += p[i]; if (c >= (double)top_p) { keep = i + 1; break; } } }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return cands[0].id;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0.0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (r <= c) return cands[i].id; }
    return cands[0].id;
}

// GPU-side logit filter (#10659): runs atomics strictly in device VRAM (portable across CUDA & HIP/WDDM) and
// transfers only the surviving candidates instead of 1 MiB + 262k host partial_sort. Falls back losslessly to host on overflow.
static int ncx_sample_gpu_ptr(Engine& e, const float* d_row_logits, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    static const bool gpu_sample_on = !std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0;
    static constexpr int MAX_CAND = 2048;
    static int32_t* h_cnt = nullptr;
    static int32_t* d_cnt = nullptr;
    static ncx::LogitCand* h_cands = nullptr;
    static ncx::LogitCand* d_cands = nullptr;
    static uint32_t* d_hist = nullptr;
    static float* d_cut = nullptr;
    static bool init_ok = false, init_done = false;
    if (gpu_sample_on && !init_done) {
        init_done = true;
        if (cudaMallocHost((void**)&h_cnt, 64) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hist, 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cut, sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (gpu_sample_on && init_ok) {
        nc_argmax_f32(d_row_logits, VOCAB, e.d_amax_id, e.d_amax_val, e.st);
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        CK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), e.st));
        ncx::launch_filter_logits(d_row_logits, VOCAB, e.d_amax_val, offset, d_cnt, d_cands, MAX_CAND, e.st,
                                  top_k, d_hist, d_cut);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        const int cnt = (int)*h_cnt;
        if (cnt > 0 && cnt <= MAX_CAND) {
            CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)cnt * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            return ncx_sample_cands(h_cands, cnt, temp, top_p, min_p, top_k, rng);
        }
    }
    CK(cudaMemcpy(row.data(), d_row_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    return ncx_sample(row, temp, top_p, min_p, top_k, rng);
}

static int ncx_sample_gpu(Engine& e, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return ncx_sample_gpu_ptr(e, e.d_logits, row, temp, top_p, min_p, top_k, rng);
}

// P20: Single-sync multi-row batched GPU logit filter for sampled speculative verify windows (R <= 8).
// Copies cnt[0..R-1] + first FAST_CAND=256 candidates per row (~16 KiB total) before ONE cudaStreamSynchronize.
// Any rare row with >256 surviving candidates falls back cleanly to exact ncx_sample_gpu_ptr (100% lossless bit-exact).
struct NcxBatchSampler {
    static constexpr int MAX_ROWS = 8;
    static constexpr int FAST_CAND = 256;
    float* d_max = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* h_cnt = nullptr;
    ncx::LogitCand* d_cands = nullptr;
    ncx::LogitCand* h_cands = nullptr;
    uint32_t* d_hists = nullptr;
    float* d_cuts = nullptr;
    bool init_done = false, init_ok = false;
    int prepared_rows = 0;

    bool ensure() {
        if (init_done) return init_ok;
        init_done = true;
        if (cudaMalloc((void**)&d_max, MAX_ROWS * sizeof(float)) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_ROWS * FAST_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_ROWS * FAST_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hists, (size_t)MAX_ROWS * 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cuts, MAX_ROWS * sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
        }
        return init_ok;
    }

    void prepare(Engine& e, int n_rows, float temp, float top_p, float min_p, int top_k) {
        static const bool batch_on = (!std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0) &&
                                     (!std::getenv("NCX_BATCH_SAMPLE") || std::atoi(std::getenv("NCX_BATCH_SAMPLE")) != 0);
        prepared_rows = 0;
        if (!batch_on || n_rows <= 1 || n_rows > MAX_ROWS || !ensure()) return;
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        ncx::launch_filter_logits_batch(e.d_logits, n_rows, VOCAB, offset, d_max, d_cnt, d_cands, FAST_CAND, e.st,
                                        top_k, d_hists, d_cuts);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, (size_t)n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)n_rows * FAST_CAND * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        prepared_rows = n_rows;
    }

    int sample_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        if (r >= 0 && r < prepared_rows) {
            const int cnt = (int)h_cnt[r];
            h_cnt[r] = -1;  // consume once; never allow stale reuse across cycles
            if (cnt > 0 && cnt <= FAST_CAND) {
                return ncx_sample_cands(h_cands + (size_t)r * FAST_CAND, cnt, temp, top_p, min_p, top_k, rng);
            }
        }
        return ncx_sample_gpu_ptr(e, e.d_logits + (size_t)r * VOCAB, row, temp, top_p, min_p, top_k, rng);
    }
};

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024) {
    tmax = ncx::clamp_prefill_tmax(tmax, e.Tmax);
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
        // every STOP (also used to cancel every active batch slot, like the other batch engines)
        std::atomic<uint64_t> stop_all{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); q.stop_all.fetch_add(1); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
        if (e.n_slots > 1)
            std::fprintf(stderr, "[ncx] serve: BGEN batch slots use per-slot live prefixes/checkpoints; host-RAM conversation parking/restore is not applied to batch admissions\n");
    }
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0,
                conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0);
    if (e.n_slots > 1) std::printf(" batch_slots=%d", e.n_slots);
    std::printf("\n");
    std::printf("READY %d stop hold%s\n", e.max_ctx, e.n_slots > 1 ? " holdb" : "");
    std::fflush(stdout);

    struct SlotCtx {
        std::vector<NcxCkpt> cks;
        std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
        std::vector<NcxImgSig> live_imgs;  // complete images represented in live KV
        int live_prompt_len = 0;  // prompt length of the live conversation's most recent turn (#10551)
        bool mtp_ok = false;    // slot's MTP ring / h_prev / mpos match the live prefix at rest (batch mode)
    };
    std::vector<SlotCtx> ctx((size_t)std::max(1, e.n_slots));
    SlotCtx& s0 = ctx[0];
    auto& cks = s0.cks;
    auto& live = s0.live;
    auto& live_imgs = s0.live_imgs;
    auto& live_prompt_len = s0.live_prompt_len;
    uint64_t clock = 0;
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    std::vector<std::unique_ptr<NcxParkedConv>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0;
    e.select_slot(0);
    e.reset();
    std::vector<float> row(VOCAB);
    int logits_slot = -1, logits_pos = -1;  // which slot/position the last e.logits(row 0) token-row predicts
    double b_mtp_retry_at = 0.0;  // after the adaptive gate saw batched MTP lose, retry new requests after this time
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (ncx_lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size() || !ncx_imgs_match_live(cks[i].imgs, live_imgs))
                cks.erase(cks.begin() + (long)i);
            else ++i;
        }
    };
    auto imgs_at_pos = [&](size_t pos_lim, std::vector<NcxImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim; ++i) n10 += (live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    };
    auto park_live = [&](const NcxParkedConv* protect = nullptr) {
        if (!conv_on || e.pos < conv_min_tokens || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> cur_imgs;
        if (!imgs_at_pos((size_t)e.pos, cur_imgs)) return;
        const size_t len = (size_t)e.pos;
        for (auto& pp : parked) {
            if (pp->toks.size() == len && ncx_lcp(pp->toks, live, len) == len &&
                pp->imgs.size() == cur_imgs.size() && ncx_imgs_match_live(pp->imgs, cur_imgs)) {
                pp->used = ++park_clock;
                return;
            }
        }
        // Drop any superseded snapshot of the same conversation (strict prefix of full toks OR strict prefix of its prompt_len
        // when the prior turn ended with a thinking block that follow-up turns stripped, #10551; never evict `protect`).
        for (size_t i = 0; i < parked.size();) {
            const bool strict_full = parked[i]->toks.size() < len &&
                                     ncx_lcp(parked[i]->toks, live, parked[i]->toks.size()) == parked[i]->toks.size();
            const size_t plen = (parked[i]->prompt_len > 0) ? (size_t)parked[i]->prompt_len : 0;
            const bool strict_prompt = plen > 0 && plen < len && plen <= parked[i]->toks.size() &&
                                       ncx_lcp(parked[i]->toks, live, plen) == plen;
            if (parked[i].get() != protect && (strict_full || strict_prompt) &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = ncx_park_need_bytes(e, e.pos, live, cur_imgs, cks);
        if (need > conv_cache_bytes) return;
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        const double tp0 = now_s();
        std::unique_ptr<NcxParkedConv> p(new NcxParkedConv());
        ncx_park_save(e, *p, live, cur_imgs, cks);
        p->prompt_len = (live_prompt_len > 0 && (size_t)live_prompt_len <= len) ? live_prompt_len : (int)len;
        p->used = ++park_clock;
        const size_t pb = p->total_bytes();
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        std::fprintf(stderr, "[ncx] conv-cache: parked %d tokens (%zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                     (int)len, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                     parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    auto add_ckpt = [&]() {
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> c_imgs;
        if (!imgs_at_pos((size_t)e.pos, c_imgs)) return;
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        c.imgs = std::move(c_imgs);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    // ---- batch slots (--batch / --parallel N): BGEN / BT / BDONE on the same Engine state. Decode steps of all
    // active slots run together in one batched forward pass (one row per slot, or one MTP verify window per slot);
    // prompts are prefilled per slot. ----
    struct BatchReq {
        int max_new = 128;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        int hold_n = -1, hold_id = -1;
        uint64_t seed = 0;
        bool has_seed = false;
        bool prefill_only = false;
        std::string predcsv;
        std::vector<std::string> image_paths;
        std::vector<int> ids;
    };
    struct BSlot {
        enum St { Idle, Prefill, Decode } st = Idle;
        BatchReq q;
        std::mt19937_64 rng;
        int start = 0, done = 0, total = 0, limit = 0, generated = 0, pending = -1;
        double t_prompt0 = 0, t_dec0 = 0, prompt_ms = 0;
        uint64_t h0 = 0, m0 = 0;
        bool stop_req = false;
        bool mtp_live = false, mtp_have_prev = false;
        uint64_t mtp_drafted = 0, mtp_accepted = 0;
        int mtp_cool = 0;
        strata::core::SlotHold hold;
    };
    std::vector<BSlot> bsl((size_t)std::max(1, e.n_slots));
    std::deque<std::string> held_bgen;
    std::vector<float> brow(VOCAB);
    const int nslots = std::max(1, e.n_slots);

    auto ctx_imgs_at_pos = [](const SlotCtx& sc, size_t pos_lim, std::vector<NcxImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim && i < sc.live.size(); ++i) n10 += (sc.live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : sc.live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    };
    auto save_slot_ckpt = [&](int k) {
        if (e.mtp.loaded && !e.mtp.bslots.empty()) {
            if (e.cur_slot >= 0 && e.cur_slot < nslots) e.pos = e.slot_pos[(size_t)e.cur_slot];
            e.select_slot(k);
            e.pos = e.slot_pos[(size_t)k];
            e.mtp_activate_slot(k);
        }
        SlotCtx& sc = ctx[(size_t)k];
        const bool mvalid = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
        sc.mtp_ok = mvalid && bsl[(size_t)k].mtp_live;
        if (!prefix_cache) return;
        if (e.pos < 16 || sc.live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> c_imgs;
        if (!ctx_imgs_at_pos(sc, (size_t)e.pos, c_imgs)) return;
        for (auto& c : sc.cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, sc.live, c.toks.size()) == c.toks.size() &&
                c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)sc.cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < sc.cks.size(); ++i) if (sc.cks[i].used < sc.cks[v].used) v = i;
            sc.cks.erase(sc.cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(sc.live.begin(), sc.live.begin() + e.pos);
        c.imgs = std::move(c_imgs);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        sc.cks.push_back(std::move(c));
    };
    auto parse_req_tail = [&](std::istringstream& iss, BatchReq& r) -> std::string {
        std::string mn;
        if (!(iss >> mn)) return "invalid_max_new";
        r.max_new = std::max(0, std::atoi(mn.c_str()));
        auto parse_hold_val = [](const std::string& val, int& out_n, int& out_id) -> bool {
            const size_t colon = val.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= val.size()) return false;
            auto parse_nn = [](const std::string& s, int& out) -> bool {
                if (s.empty()) return false;
                long long acc = 0;
                for (char c : s) {
                    if (c < '0' || c > '9') return false;
                    acc = acc * 10 + (c - '0');
                    if (acc > 2147483647LL) return false;
                }
                out = (int)acc;
                return true;
            };
            int hn = -1, hid = -1;
            if (!parse_nn(val.substr(0, colon), hn) || !parse_nn(val.substr(colon + 1), hid)) return false;
            if (hn <= 0 || hid < 0) return false;
            out_n = hn;
            out_id = hid;
            return true;
        };
        std::string tok, csv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") r.temp = (float)std::atof(v.c_str());
            else if (k == "top_p") r.top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") r.min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") r.top_k = std::atoi(v.c_str());
            else if (k == "seed" && !v.empty()) {
                char* endp = nullptr;
                const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                if (endp != v.c_str() && *endp == '\0') { r.seed = (uint64_t)uv; r.has_seed = true; }
            }
            else if (k == "prefill") r.prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") r.image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") r.predcsv = v;
            else if (k == "hold") parse_hold_val(v, r.hold_n, r.hold_id);
        }
        if (r.prefill_only) r.max_new = 0;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { r.ids.clear(); break; }
                r.ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (r.ids.empty()) return "empty_prompt";
        for (int t : r.ids) if (t < 0 || t >= VOCAB) return "bad_token";
        if ((int)r.ids.size() >= e.max_ctx) return "prompt_exceeds_ctx";
        return "";
    };
    auto admit_bgen = [&](const std::string& line) {
        const size_t p1 = line.find(' ');
        const size_t p2 = p1 == std::string::npos ? p1 : line.find(' ', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) {
            std::printf("ERR expected: BGEN <slot> <max_new> [key=value ...] <ids>\n");
            std::fflush(stdout);
            return;
        }
        const int k = std::atoi(line.substr(p1 + 1, p2 - p1 - 1).c_str());
        if (k < 0 || k >= nslots || bsl[(size_t)k].st != BSlot::Idle) {
            std::printf("ERR BGEN: no such free slot\n");
            std::fflush(stdout);
            return;
        }
        BatchReq r;
        std::istringstream iss(line.substr(p2 + 1));
        const std::string perr = parse_req_tail(iss, r);
        if (!perr.empty()) {
            std::printf("ERR %s\n", perr.c_str());
            std::fflush(stdout);
            return;
        }
        e.select_slot(k);
        SlotCtx& sc = ctx[(size_t)k];
        const bool mtp_slot_avail = e.mtp.loaded && !e.mtp.bslots.empty();
        if (mtp_slot_avail) e.mtp_activate_slot(k);
        // prune checkpoints that no longer match this slot's live KV
        for (size_t i = 0; i < sc.cks.size();) {
            if (ncx_lcp(sc.cks[i].toks, sc.live, sc.cks[i].toks.size()) < sc.cks[i].toks.size() ||
                !ncx_imgs_match_live(sc.cks[i].imgs, sc.live_imgs))
                sc.cks.erase(sc.cks.begin() + (long)i);
            else ++i;
        }
        const bool has_img = !r.image_paths.empty();
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); return; }
            req_img_h.resize(r.image_paths.size(), 0);
            req_img_b.resize(r.image_paths.size(), 0);
            for (size_t i = 0; i < r.image_paths.size(); ++i) {
                if (!ncx_hash_file(r.image_paths[i], req_img_h[i], req_img_b[i])) { req_img_h[i] = 0; req_img_b[i] = 0; }
            }
        }
        const NcxCkpt* best = nullptr;
        if (prefix_cache) {
            for (auto& c : sc.cks) {
                const size_t pc = c.toks.size();
                if (pc >= r.ids.size()) continue;
                if (ncx_lcp(c.toks, r.ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
        }
        bool live_ok = false;
        if (prefix_cache && !sc.live.empty() && sc.live.size() <= r.ids.size() && (size_t)e.pos == sc.live.size()) {
            const size_t ll = sc.live.size();
            if (ncx_lcp(sc.live, r.ids, ll) == ll && ncx_imgs_prefix_match(sc.live_imgs, req_img_h, req_img_b)) {
                // A prompt that is already fully in the slot (a STOPped solo request promoted with its reply):
                // reuse it only when the logits row for its next token is the one we still hold.
                if (ll < r.ids.size() || (logits_slot == k && logits_pos == (int)ll)) live_ok = true;
            }
        }
        int reused = 0;
        std::vector<NcxImgSig> base_imgs;
        if (live_ok) {
            reused = (int)sc.live.size();
            base_imgs = sc.live_imgs;
        } else if (best) {
            ncx_ckpt_restore(e, *best);
            logits_slot = -1;
            reused = (int)best->toks.size();
            sc.live.resize((size_t)reused);
            base_imgs = best->imgs;
            sc.live_imgs = base_imgs;
            const_cast<NcxCkpt*>(best)->used = ++clock;
        } else {
            e.reset();
            logits_slot = -1;
            e.mtp.reset_ring(0);
            sc.live.clear();
            sc.live_imgs.clear();
            sc.live_prompt_len = 0;
            sc.cks.clear();
        }
        e.slot_pos[(size_t)k] = e.pos;
        // encode any images not already inside the reused prefix
        std::vector<NcxImgSig> new_live_imgs = base_imgs;
        bool has_new_img = false;
        if (has_img) {
            std::vector<uint16_t> all;
            size_t total_new = 0;
            bool bad = false;
            std::string verr;
            for (size_t i = base_imgs.size(); i < r.image_paths.size(); ++i) {
                std::vector<float> chw;
                int ih = 0, iw = 0, gh = 0, gw = 0;
                std::vector<uint16_t> emb;
                try {
                    if (!ncx_load_image_rgb(r.image_paths[i], 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                        bad = true;
                        break;
                    }
                } catch (const std::bad_alloc&) {
                    verr = "out_of_memory";
                    bad = true;
                    break;
                } catch (const std::exception& ex) {
                    verr = ex.what();
                    bad = true;
                    break;
                }
                const int nt = gh * gw;
                total_new += (size_t)nt;
                all.insert(all.end(), emb.begin(), emb.end());
                new_live_imgs.push_back(NcxImgSig{req_img_h[i], req_img_b[i], nt});
            }
            if (bad) {
                std::printf("ERR image_failed %s\n", verr.c_str());
                std::fflush(stdout);
                return;
            }
            size_t n10_tail = 0;
            for (size_t i = (size_t)reused; i < r.ids.size(); ++i) n10_tail += (r.ids[i] == 10);
            if (n10_tail != total_new) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10_tail, total_new);
                std::fflush(stdout);
                return;
            }
            e.img_emb.swap(all);
            e.img_count = total_new;
            e.img_next = 0;
            e.img_active = total_new > 0;
            has_new_img = total_new > 0;
        } else {
            e.img_active = false;
            e.img_count = 0;
            e.img_next = 0;
            e.img_emb.clear();
        }
        sc.live.insert(sc.live.end(), r.ids.begin() + reused, r.ids.end());
        sc.live_imgs = new_live_imgs;
        sc.live_prompt_len = (int)r.ids.size();
        for (size_t i = 0; i < sc.cks.size();) {
            if (ncx_lcp(sc.cks[i].toks, sc.live, sc.cks[i].toks.size()) < sc.cks[i].toks.size() ||
                !ncx_imgs_match_live(sc.cks[i].imgs, sc.live_imgs))
                sc.cks.erase(sc.cks.begin() + (long)i);
            else ++i;
        }
        // ---- per-slot speculative decoding setup: MTP cells continue from the reused prefix or the prompt ----
        bool mtp_live = mtp_slot_avail && g_serve_spec && e.acfg.spec_mtp && !has_new_img &&
                        (r.temp <= 0.f || e.acfg.spec_sampled) && now_s() >= b_mtp_retry_at;
        bool mtp_have_prev = false;
        if (mtp_slot_avail) {
            e.mtp_activate_slot(k);
            if (mtp_live) {
                if (live_ok) {
                    if (sc.mtp_ok && e.mtp.mpos == e.pos - 1 && e.pos > 0) mtp_have_prev = true;
                    else mtp_live = false;
                } else if (best) {
                    if (best->mtp_ok && best->hprev.size() == (size_t)H && e.mtp.mpos == e.pos - 1) mtp_have_prev = true;
                    else mtp_live = false;
                } else {
                    e.mtp.reset_ring(0);
                    mtp_have_prev = false;
                }
            }
            if (!mtp_live) { e.mtp.mpos = -1; e.mtp.anchor_ready = false; sc.mtp_ok = false; }
        }
        sc.mtp_ok = false;
        BSlot& s = bsl[(size_t)k];
        s = BSlot{};
        s.q = std::move(r);
        s.rng.seed(s.q.has_seed ? s.q.seed : strata::nemochonk::nc_random_seed());
        s.total = (int)s.q.ids.size();
        s.limit = std::min(s.q.max_new, std::max(0, e.max_ctx - s.total - 1));
        s.start = reused;
        s.done = reused;
        s.h0 = e.tier.hits;
        s.m0 = e.tier.misses;
        s.hold = strata::core::slot_hold_from(s.q.hold_n, s.q.hold_id, s.q.hold_n > 0 && s.q.hold_id >= 0);
        s.stop_req = false;
        s.mtp_live = mtp_live;
        s.mtp_have_prev = mtp_have_prev;
        if (e.kv_elastic && !e.ensure_kv_for(s.total)) {
            e.reset();
            logits_slot = -1;
            if (mtp_slot_avail) { e.mtp_activate_slot(k); e.mtp.mpos = -1; e.mtp.anchor_ready = false; }
            sc.mtp_ok = false;
            sc.live.clear();
            sc.live_imgs.clear();
            sc.live_prompt_len = 0;
            sc.cks.clear();
            e.slot_pos[(size_t)k] = e.pos;
            std::printf("ERR context_memory\n");
            std::fflush(stdout);
            return;
        }
        s.t_prompt0 = now_s();
        s.st = BSlot::Prefill;
        if (reused > 0) std::printf("RESUME %d\n", reused);
    };
    auto slot_pick = [&](BSlot& s) -> int {
        if (s.q.temp <= 0.f) return e.argmax_row0();
        return ncx_sample_gpu(e, brow, s.q.temp, s.q.top_p, s.q.min_p, s.q.top_k, s.rng);
    };
    auto finish_slot = [&](int k, const char* reason) {
        BSlot& s = bsl[(size_t)k];
        const double dms = (now_s() - s.t_dec0) * 1000.0;
        const std::string drafts = strata::program::bdone_drafts_text((int64_t)s.mtp_drafted, (int64_t)s.mtp_accepted);
        std::printf("BDONE %d %d %s %.1f%s\n", k, s.generated, reason, dms, drafts.c_str());
        std::fflush(stdout);
        if (std::getenv("NCX_SPEC_DEBUG"))
            std::fprintf(stderr, "[ncx] batch slot %d %s: generated %d, mtp=%d drafted=%llu accepted=%llu live=%zu\n", k, reason, s.generated,
                         s.mtp_live ? 1 : 0, (unsigned long long)s.mtp_drafted, (unsigned long long)s.mtp_accepted, ctx[(size_t)k].live.size());
        e.select_slot(k);
        if (e.mtp.loaded && !e.mtp.bslots.empty()) e.mtp_activate_slot(k);
        if (std::strcmp(reason, "nonfinite") == 0) {
            e.reset();
            logits_slot = -1;
            e.mtp.mpos = -1;
            e.mtp.anchor_ready = false;
            ctx[(size_t)k].mtp_ok = false;
            ctx[(size_t)k].live.clear();
            ctx[(size_t)k].live_imgs.clear();
            ctx[(size_t)k].live_prompt_len = 0;
            ctx[(size_t)k].cks.clear();
        } else {
            save_slot_ckpt(k);
        }
        s.st = BSlot::Idle;
        s.pending = -1;
        s.stop_req = false;
        s.mtp_live = false;
        s.mtp_have_prev = false;
    };
    auto end_admission = [&](int k, bool cancelled) {
        BSlot& s = bsl[(size_t)k];
        const double pp_ms = (now_s() - s.t_prompt0) * 1000.0;
        s.prompt_ms = pp_ms;
        const uint64_t dh = e.tier.hits >= s.h0 ? e.tier.hits - s.h0 : 0;
        const uint64_t dm = e.tier.misses >= s.m0 ? e.tier.misses - s.m0 : 0;
        if (cancelled) {
            if (ctx[(size_t)k].live.size() > (size_t)s.done) ctx[(size_t)k].live.resize((size_t)s.done);
            if (e.mtp.loaded && !e.mtp.bslots.empty()) { e.mtp_activate_slot(k); e.mtp.mpos = -1; e.mtp.anchor_ready = false; }
            ctx[(size_t)k].mtp_ok = false;
            std::printf("DONE 0 %d %.2f 0.00 cancel 0 0 %d %llu %llu 0 0\n", s.total, pp_ms, s.start, (unsigned long long)dh,
                        (unsigned long long)(dh + dm));
            std::printf("BADM %d 0\n", k);
            std::fflush(stdout);
            s.st = BSlot::Idle;
            s.pending = -1;
            s.stop_req = false;
            s.mtp_live = false;
            return;
        }
        int made = 0;
        int next = -1;
        const char* finish = "length";
        bool goes_on = false;
        if (!std::isfinite(s.q.temp) || s.q.temp < 0.f) s.q.temp = 0.f;
        if (s.limit >= 1) {
            next = slot_pick(s);
            made = 1;
            s.generated = 1;
            s.pending = next;
            std::printf("T %d\n", next);
            strata::core::slot_hold_emitted(s.hold, next);
            if (next == 2) finish = "stop";
            else if (s.generated >= s.limit) finish = "length";
            else if (strata::core::slot_hold_reached(s.hold, s.generated, s.q.max_new)) finish = "hold";
            else goes_on = true;
        }
        std::printf("DONE %d %d %.2f 0.00 %s 0 0 %d %llu %llu 0 0\n", made, s.total, pp_ms, finish, s.start,
                    (unsigned long long)dh, (unsigned long long)(dh + dm));
        std::printf("BADM %d %d\n", k, goes_on ? 1 : 0);
        std::fflush(stdout);
        e.select_slot(k);
        save_slot_ckpt(k);
        if (goes_on) {
            s.generated = 1;
            s.pending = next;
            s.t_dec0 = now_s();
            s.st = BSlot::Decode;
        } else {
            s.st = BSlot::Idle;
            s.pending = -1;
        }
    };
    auto run_prefill_chunk = [&](int k) {
        BSlot& s = bsl[(size_t)k];
        if (s.st != BSlot::Prefill) return;
        e.select_slot(k);
        if (s.stop_req) {
            if (ctx[(size_t)k].live.size() > (size_t)s.done) ctx[(size_t)k].live.resize((size_t)s.done);
            end_admission(k, true);
            return;
        }
        const int o = s.done;
        const int T = std::min(tmax, s.total - o);
        if (T <= 0) { end_admission(k, false); return; }
        if (e.kv_elastic && !e.ensure_kv_for(o + T)) {
            if (ctx[(size_t)k].live.size() > (size_t)o) ctx[(size_t)k].live.resize((size_t)o);
            s.done = o;
            end_admission(k, true);
            return;
        }
        e.forward(s.q.ids.data() + o, T);
        e.slot_pos[(size_t)k] = e.pos;
        if (s.mtp_live && e.mtp.loaded && !e.mtp.bslots.empty()) {
            e.mtp_activate_slot(k);
            mtp_prefill_chunk(e, s.q.ids.data(), o, T, s.total, s.mtp_have_prev);
        }
        s.done += T;
        if (s.done == s.total) { e.logits(T - 1, 1); logits_slot = k; logits_pos = s.done; }
        const double ms = (now_s() - s.t_prompt0) * 1000.0;
        s.prompt_ms = ms;
        std::printf("PP %d %d %.2f %.2f\n", s.done, s.total, ms, (s.done - s.start) / std::max(1e-9, ms / 1000.0));
        if (s.done == s.total) { end_admission(k, false); return; }
        if (s.stop_req) {
            if (ctx[(size_t)k].live.size() > (size_t)s.done) ctx[(size_t)k].live.resize((size_t)s.done);
            end_admission(k, true);
            return;
        }
    };
    auto run_decode_step = [&](int k) {
        BSlot& s = bsl[(size_t)k];
        if (s.st != BSlot::Decode) return;
        e.select_slot(k);
        if (s.stop_req) { finish_slot(k, "cancel"); return; }
        if (e.pos + 1 >= e.max_ctx) { finish_slot(k, "length"); return; }
        if (e.kv_elastic && !e.ensure_kv_for(e.pos + 1)) { finish_slot(k, "length"); return; }
        e.forward(&s.pending, 1);
        e.logits(0, 1);
        logits_slot = k;
        logits_pos = e.pos;
        ctx[(size_t)k].live.push_back(s.pending);
        const int next = slot_pick(s);
        ++s.generated;
        std::printf("BT %d %d\n", k, next);
        strata::core::slot_hold_emitted(s.hold, next);
        const char* finish = nullptr;
        if (next == 2) finish = "stop";
        else if (s.generated >= s.limit) finish = "length";
        else if (strata::core::slot_hold_reached(s.hold, s.generated, s.q.max_new)) finish = "hold";
        else if (e.pos + 1 >= e.max_ctx) finish = "length";
        if (finish) finish_slot(k, finish);
        else s.pending = next;
    };
    // true batched decode: one forward pass over the pending token of every Decode slot
    auto activate_slot_pos = [&](int k) {
        if (e.cur_slot >= 0 && e.cur_slot < nslots) e.pos = e.slot_pos[(size_t)e.cur_slot];
        e.select_slot(k);
        e.pos = e.slot_pos[(size_t)k];
    };
    // adaptive gate of batched MTP: verify rows cost more (each extra row reads its own experts); a calibration of
    // plain (K=0) cycles gives the per-slot cycle rate, and drafting pauses for a probe interval while it does not pay
    double b_mtp_r = 0, b_plain_r = 0;
    int b_mtp_cal = 0, b_mtp_pause = 0, b_mtp_cycles = 0;
    NcxBatchSampler b_mtp_sampler;
    auto run_decode_batch_mtp = [&]() -> bool {
        if (e.mtp.loaded == false || e.mtp.bslots.empty()) return false;
        bool any_mtp = false;
        for (int k = 0; k < nslots; ++k)
            if (bsl[(size_t)k].st == BSlot::Decode && bsl[(size_t)k].mtp_live) any_mtp = true;
        if (!any_mtp) return false;
        static const double b_gate = [] {
            const char* v = std::getenv("NCX_BATCH_MTP_GATE");
            return v ? std::atof(v) : 1.0;
        }();
        static const int b_probe = [] {
            const char* v = std::getenv("NCX_BATCH_MTP_PROBE");
            return v ? std::max(1, std::atoi(v)) : 24;
        }();
        const bool b_force = std::getenv("NCX_BATCH_MTP_FORCE") && std::atoi(std::getenv("NCX_BATCH_MTP_FORCE")) != 0;
        bool draft_on = b_force || (b_mtp_cal >= 2 && b_mtp_pause == 0);
        if (!draft_on) {
            if (b_mtp_pause > 0) --b_mtp_pause;
            return false;  // the plain batched path runs this (K=0) cycle and keeps the MTP cells in step
        }
        const double cyc_t0 = now_s();
        struct DInfo { int k = 0, P = 0, K = 0, row0 = 0; bool mtp = false; std::vector<int> chain; };
        // decode-identical math only holds for T <= 8 rows (the decode GEMV/expert kernels): verify windows are
        // partitioned into groups of at most 8 rows, one forward_batch per group (slots are independent).
        const int group_max_rows = std::min(8, e.Tmax);
        std::vector<int> ds;
        for (int k = 0; k < nslots; ++k) if (bsl[(size_t)k].st == BSlot::Decode) ds.push_back(k);
        std::vector<DInfo> infos;
        for (int k : ds) {
            BSlot& s = bsl[(size_t)k];
            SlotCtx& sc = ctx[(size_t)k];
            if (s.stop_req) { activate_slot_pos(k); finish_slot(k, "cancel"); continue; }
            const int P = (int)sc.live.size();
            if (P + 1 >= e.max_ctx) { activate_slot_pos(k); finish_slot(k, "length"); continue; }
            if (e.kv_elastic && !e.ensure_kv_for_slot(k, P + 1)) { activate_slot_pos(k); finish_slot(k, "length"); continue; }
            DInfo di;
            di.k = k; di.P = P; di.mtp = s.mtp_live;
            int K = 0;
            if (di.mtp) {
                e.mtp_activate_slot(k);
                if (e.mtp.mpos != P - 1) {
                    s.mtp_live = false;
                    di.mtp = false;
                    sc.mtp_ok = false;
                    e.mtp.mpos = -1;
                    e.mtp.anchor_ready = false;
                }
            }
            if (di.mtp) {
                const int step_budget = (int)(strata::core::slot_cap(s.q.max_new, s.hold) - s.generated);
                const int rem_emit = std::min(step_budget, s.limit - s.generated);
                const int max_t_win = std::min({group_max_rows, e.acfg.spec_max_t, e.Tmax, e.max_ctx - P - 1});
                if (rem_emit <= 0 || max_t_win < 1) {
                    activate_slot_pos(k);
                    finish_slot(k, strata::core::slot_hold_reached(s.hold, s.generated, s.q.max_new) ? "hold" : "length");
                    continue;
                }
                int max_k = std::min({max_t_win - 1, rem_emit - 1, 7, e.acfg.mtp_max_depth});
                while (max_k > 0 && e.kv_elastic && !e.ensure_kv_for_slot(k, P + max_k + 1)) --max_k;
                if (s.mtp_cool > 0) { --s.mtp_cool; max_k = 0; }
                if (max_k > 0) K = e.mtp_batch_draft(k, s.pending, max_k, di.chain);
                if (K > max_k) K = max_k;
                if ((int)di.chain.size() > K) di.chain.resize((size_t)K);
            }
            di.K = K;
            infos.push_back(std::move(di));
        }
        if (infos.empty()) return true;
        logits_slot = -1;
        logits_pos = -1;
        int emitted_total = 0;
        bool any_k = false;
        for (size_t g0 = 0; g0 < infos.size();) {
            size_t g1 = g0;
            int rows = 0;
            while (g1 < infos.size()) {
                const int r = infos[g1].K + 1;
                if (g1 > g0 && rows + r > group_max_rows) break;
                rows += r;
                ++g1;
            }
            std::vector<int> toks, rslot, rpos;
            toks.reserve((size_t)rows); rslot.reserve((size_t)rows); rpos.reserve((size_t)rows);
            for (size_t gi = g0; gi < g1; ++gi) {
                DInfo& di = infos[gi];
                const int k = di.k;
                di.row0 = (int)toks.size();
                toks.push_back(bsl[(size_t)k].pending); rslot.push_back(k); rpos.push_back(di.P);
                for (int j = 0; j < di.K; ++j) {
                    toks.push_back(di.chain[(size_t)j]);
                    rslot.push_back(k);
                    rpos.push_back(di.P + 1 + j);
                }
            }
            const int Trows = (int)toks.size();
            if (!e.forward_batch(toks.data(), Trows, rslot.data(), rpos.data(), true)) {
                std::printf("ERR batch_forward_failed\n");
                std::fflush(stdout);
                return true;
            }
            for (size_t gi = g0; gi < g1; ++gi) {
                DInfo& di = infos[gi];
                if (di.K > 0) any_k = true;
                const int k = di.k;
                BSlot& s = bsl[(size_t)k];
                SlotCtx& sc = ctx[(size_t)k];
                const int K = di.K;
                e.logits(di.row0, K + 1);
                int am[8] = {};
                int n_acc = 0;
                if (s.q.temp > 0.f) {
                    if (K > 0) {
                        // Target Direct Sample Match (sampled speculative decode): one target sample per row, stop at mismatch
                        b_mtp_sampler.prepare(e, K + 1, s.q.temp, s.q.top_p, s.q.min_p, s.q.top_k);
                        for (int r = 0; r <= K; ++r) {
                            am[r] = b_mtp_sampler.sample_row(e, r, brow, s.q.temp, s.q.top_p, s.q.min_p, s.q.top_k, s.rng);
                            if (r < K && am[r] == di.chain[(size_t)r] && di.chain[(size_t)r] != 2) ++n_acc;
                            else break;
                        }
                    } else {
                        am[0] = ncx_sample_gpu_ptr(e, e.d_logits, brow, s.q.temp, s.q.top_p, s.q.min_p, s.q.top_k, s.rng);
                    }
                } else {
                    e.argmax_rows(K + 1, am);
                    if (K > 0) {
                        while (n_acc < K && am[n_acc] == di.chain[(size_t)n_acc]) ++n_acc;
                        for (int j = 0; j < n_acc; ++j) if (di.chain[(size_t)j] == 2) { n_acc = j; break; }
                    }
                }
                const int bonus = am[n_acc];
                e.batch_gdp_commit(k, di.row0, n_acc + 1);
                if (di.mtp) {
                    s.mtp_drafted += (uint64_t)K;
                    s.mtp_accepted += (uint64_t)n_acc;
                    e.mtp_batch_sync(k, di.row0, n_acc, K, s.pending, di.chain);
                    if (K > 0 && s.mtp_drafted >= 8 && (double)s.mtp_accepted < 0.25 * (double)s.mtp_drafted) s.mtp_cool = 8;
                }
                sc.live.push_back(s.pending);
                for (int j = 0; j < n_acc; ++j) sc.live.push_back(di.chain[(size_t)j]);
                const int newpos = di.P + n_acc + 1;
                e.slot_pos[(size_t)k] = newpos;
                std::vector<int> emitted;
                emitted.reserve((size_t)n_acc + 1);
                for (int j = 0; j < n_acc; ++j) emitted.push_back(di.chain[(size_t)j]);
                emitted.push_back(bonus);
                const char* finish = nullptr;
                for (int tok : emitted) {
                    ++s.generated;
                    ++emitted_total;
                    std::printf("BT %d %d\n", k, tok);
                    strata::core::slot_hold_emitted(s.hold, tok);
                    if (tok == 2) { finish = "stop"; break; }
                    if (s.generated >= s.limit) { finish = "length"; break; }
                    if (strata::core::slot_hold_reached(s.hold, s.generated, s.q.max_new)) { finish = "hold"; break; }
                    if (newpos + 1 >= e.max_ctx) { finish = "length"; break; }
                }
                if (finish) {
                    activate_slot_pos(k);
                    finish_slot(k, finish);
                } else {
                    s.pending = bonus;
                }
            }
            g0 = g1;
        }
        if (e.cur_slot >= 0 && e.cur_slot < nslots) e.pos = e.slot_pos[(size_t)e.cur_slot];
        {
            const double dt = std::max(1e-6, now_s() - cyc_t0);
            const double r = ((double)emitted_total / (double)std::max<size_t>(1, infos.size())) / dt;
            if (any_k) {
                ++b_mtp_cycles;
                if (b_mtp_cycles > 1) b_mtp_r = b_mtp_r > 0 ? 0.7 * b_mtp_r + 0.3 * r : r;
                if (b_mtp_cycles > 1 && !b_force && b_gate > 0 && b_plain_r > 0 && b_mtp_r < b_plain_r * b_gate) {
                    b_mtp_pause = b_probe;
                    b_mtp_retry_at = now_s() + 30.0;
                    for (auto& di : infos) {
                        BSlot& s2 = bsl[(size_t)di.k];
                        if (!s2.mtp_live) continue;
                        s2.mtp_live = false;
                        ctx[(size_t)di.k].mtp_ok = false;
                        if (e.mtp.loaded && !e.mtp.bslots.empty()) {
                            e.mtp_activate_slot(di.k);
                            e.mtp.mpos = -1;
                            e.mtp.anchor_ready = false;
                        }
                    }
                }
            } else if (!draft_on) {
                b_plain_r = b_plain_r > 0 ? 0.7 * b_plain_r + 0.3 * r : r;
                if (b_mtp_cal < 2) ++b_mtp_cal;
            }
        }
        std::fflush(stdout);
        return true;
    };
    auto run_decode_batch = [&]() {
        if (e.peer) {
            for (int k = 0; k < nslots; ++k)
                if (bsl[(size_t)k].st == BSlot::Decode) run_decode_step(k);
            return;
        }
        if (run_decode_batch_mtp()) return;
        std::vector<int> ds;
        for (int k = 0; k < nslots; ++k) if (bsl[(size_t)k].st == BSlot::Decode) ds.push_back(k);
        if (ds.empty()) return;
        const double plain_t0 = now_s();
        std::vector<int> toks, rslot, rpos, live_slots;
        toks.reserve(ds.size()); rslot.reserve(ds.size()); rpos.reserve(ds.size()); live_slots.reserve(ds.size());
        bool any_live_mtp = false;
        for (int k : ds) {
            BSlot& s = bsl[(size_t)k];
            if (s.stop_req) { finish_slot(k, "cancel"); continue; }
            SlotCtx& sc = ctx[(size_t)k];
            const int P = (int)sc.live.size();
            if (P + 1 >= e.max_ctx) { finish_slot(k, "length"); continue; }
            if (e.kv_elastic && !e.ensure_kv_for_slot(k, P + 1)) { finish_slot(k, "length"); continue; }
            toks.push_back(s.pending); rslot.push_back(k); rpos.push_back(P); live_slots.push_back(k);
            if (s.mtp_live) any_live_mtp = true;
        }
        if (toks.empty()) return;
        const int B = (int)toks.size();
        if (B > 8) {  // logits buffer holds 8 rows; never expected with n_slots <= 8
            for (int k : live_slots) run_decode_step(k);
            return;
        }
        if (!e.forward_batch(toks.data(), B, rslot.data(), rpos.data(), false)) {
            std::printf("ERR batch_forward_failed\n");
            std::fflush(stdout);
            return;
        }
        e.logits(0, B);
        logits_slot = -1;
        logits_pos = -1;
        int am[8] = {};
        e.argmax_rows(B, am);
        // the rows of d_final_h are still intact here: update the MTP cells of the live slots (K = 0: y_cur paired with the old h_prev)
        for (int i = 0; i < B; ++i) {
            const int k = live_slots[(size_t)i];
            BSlot& s = bsl[(size_t)k];
            SlotCtx& sc = ctx[(size_t)k];
            const int P = rpos[(size_t)i];
            if (s.mtp_live && e.mtp.loaded && !e.mtp.bslots.empty()) {
                e.mtp_activate_slot(k);
                if (e.mtp.mpos != P - 1) {
                    s.mtp_live = false;
                    sc.mtp_ok = false;
                    e.mtp.mpos = -1;
                    e.mtp.anchor_ready = false;
                } else {
                    static const std::vector<int> empty_chain;
                    e.mtp_batch_sync(k, i, 0, 0, s.pending, empty_chain);
                }
            }
        }
        for (int i = 0; i < B; ++i) {
            const int k = live_slots[(size_t)i];
            BSlot& s = bsl[(size_t)k];
            SlotCtx& sc = ctx[(size_t)k];
            const int P = rpos[(size_t)i];
            int next;
            if (s.q.temp <= 0.f) next = am[i];
            else next = ncx_sample_gpu_ptr(e, e.d_logits + (size_t)i * VOCAB, brow, s.q.temp, s.q.top_p, s.q.min_p, s.q.top_k, s.rng);
            sc.live.push_back(s.pending);
            e.slot_pos[(size_t)k] = P + 1;
            ++s.generated;
            std::printf("BT %d %d\n", k, next);
            strata::core::slot_hold_emitted(s.hold, next);
            const char* finish = nullptr;
            if (next == 2) finish = "stop";
            else if (s.generated >= s.limit) finish = "length";
            else if (strata::core::slot_hold_reached(s.hold, s.generated, s.q.max_new)) finish = "hold";
            else if (P + 2 >= e.max_ctx) finish = "length";
            if (finish) {
                activate_slot_pos(k);
                finish_slot(k, finish);
            } else {
                s.pending = next;
            }
        }
        if (any_live_mtp) {
            const double dt = std::max(1e-6, now_s() - plain_t0);
            const double r = 1.0 / dt;
            b_plain_r = b_plain_r > 0 ? 0.7 * b_plain_r + 0.3 * r : r;
            if (b_mtp_cal < 2) ++b_mtp_cal;
        }
        if (e.cur_slot >= 0 && e.cur_slot < nslots) e.pos = e.slot_pos[(size_t)e.cur_slot];
        std::fflush(stdout);
    };
    auto run_batch = [&](const std::string& first_line) -> bool {
        uint64_t stop_seen = q.stop_all.load();
        bool quit = false, back_to_main = false;
        auto any_active = [&]() {
            for (const auto& s : bsl) if (s.st != BSlot::Idle) return true;
            return false;
        };
        auto any_prefill = [&]() {
            for (const auto& s : bsl) if (s.st == BSlot::Prefill) return true;
            return false;
        };
        auto admit_line = [&](const std::string& l) {
            if (any_prefill()) held_bgen.push_back(l);
            else admit_bgen(l);
        };
        admit_line(first_line);
        for (;;) {
            std::string line;
            for (;;) {
                {
                    std::lock_guard<std::mutex> lk(q.mu);
                    if (q.cmds.empty()) break;
                    line = q.cmds.front();
                    q.cmds.pop_front();
                }
                if (line == "QUIT" || line == "EXIT") {
                    quit = true;
                    for (auto& s : bsl) if (s.st != BSlot::Idle) s.stop_req = true;
                    break;
                }
                if (line.rfind("BGEN ", 0) == 0) admit_line(line);
                else if (line.rfind("BSTOP ", 0) == 0) {
                    const int k = std::atoi(line.c_str() + 6);
                    if (k >= 0 && k < nslots) bsl[(size_t)k].stop_req = true;
                } else if (line.rfind("BYIELD", 0) == 0) {
                    // a prompt read is not interrupted by BYIELD
                } else if (line.rfind("GEN ", 0) == 0) {
                    if (!any_active() && held_bgen.empty()) {
                        // all slots just went idle: let the main loop take the solo request (an idle race after the last BDONE)
                        std::lock_guard<std::mutex> lk(q.mu);
                        q.cmds.push_front(line);
                        back_to_main = true;
                        break;
                    }
                    std::printf("ERR GEN: batch slots busy\n");
                    std::fflush(stdout);
                }
                if (quit) break;
            }
            if (quit || back_to_main) break;
            const uint64_t sa = q.stop_all.load();
            if (sa != stop_seen) {
                stop_seen = sa;
                for (auto& s : bsl) if (s.st != BSlot::Idle) s.stop_req = true;
            }
            if (!any_active()) {
                if (!held_bgen.empty()) {
                    std::string l = std::move(held_bgen.front());
                    held_bgen.pop_front();
                    admit_bgen(l);
                    if (!any_active()) break;
                } else break;
            }
            for (int k = 0; k < nslots; ++k) {
                if (bsl[(size_t)k].st == BSlot::Prefill) { run_prefill_chunk(k); break; }
            }
            run_decode_batch();
            if (!any_prefill() && !held_bgen.empty()) {
                std::string l = std::move(held_bgen.front());
                held_bgen.pop_front();
                admit_bgen(l);
            }
            std::fflush(stdout);
        }
        e.mtp_deactivate_slot();
        e.select_slot(0);
        return quit;
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("BGEN ", 0) == 0) {
            if (nslots <= 1) { std::printf("ERR BGEN: no such free slot\n"); std::fflush(stdout); continue; }
            if (run_batch(line)) break;
            continue;
        }
        if (line.rfind("BSTOP ", 0) == 0 || line.rfind("BYIELD", 0) == 0) continue;
        if (line.rfind("GEN ", 0) != 0) continue;
        e.select_slot(0);
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        int hold_n = -1, hold_id = -1;
        uint64_t seed = 0;
        bool has_seed = false;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        auto parse_hold = [](const std::string& val, int& out_n, int& out_id) -> bool {
            const size_t colon = val.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= val.size()) return false;
            auto parse_nn = [](const std::string& s, int& out) -> bool {
                if (s.empty()) return false;
                long long acc = 0;
                for (char c : s) {
                    if (c < '0' || c > '9') return false;
                    acc = acc * 10 + (c - '0');
                    if (acc > 2147483647LL) return false;
                }
                out = (int)acc;
                return true;
            };
            int hn = -1, hid = -1;
            if (!parse_nn(val.substr(0, colon), hn) || !parse_nn(val.substr(colon + 1), hid)) return false;
            if (hn <= 0 || hid < 0) return false;
            out_n = hn;
            out_id = hid;
            return true;
        };
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed" && !v.empty()) {
                char* endp = nullptr;
                const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                if (endp != v.c_str() && *endp == '\0') { seed = (uint64_t)uv; has_seed = true; }
            }
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
            else if (k == "hold") parse_hold(v, hold_n, hold_id);
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(has_seed ? seed : strata::nemochonk::nc_random_seed());
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;

        // ---- choose the checkpoint to resume from (Issue #10386: supports image prefix reuse + PR #10417 conv-cache) ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        NcxParkedConv* best_parked = nullptr;
        const NcxCkpt* best_parked_ckpt = nullptr;
        const bool has_img = !image_paths.empty();
        e.img_active = false;
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            req_img_h.resize(image_paths.size(), 0);
            req_img_b.resize(image_paths.size(), 0);
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (!ncx_hash_file(image_paths[k], req_img_h[k], req_img_b[k])) {
                    req_img_h[k] = 0;
                    req_img_b[k] = 0;
                }
            }
        }
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    for (auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size()) continue;
                        if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                        if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                        if (!best_parked_ckpt || pc > best_parked_ckpt->toks.size()) {
                            best_parked = pp.get();
                            best_parked_ckpt = &c;
                        }
                    }
                }
            }
        }
        const bool use_parked = best_parked && best_parked_ckpt && (!best || best_parked_ckpt->toks.size() > best->toks.size());
        const NcxCkpt* chosen = use_parked ? best_parked_ckpt : best;
        const size_t chosen_pc = chosen ? chosen->toks.size() : 0;
        std::vector<NcxImgSig> new_live_imgs;
        bool has_new_img_tokens = false;
        if (has_img) {
            // Only encode images that are NOT already inside the matched prefix checkpoint!
            const size_t img_skip = chosen ? chosen->imgs.size() : 0;
            if (chosen) new_live_imgs = chosen->imgs;
            std::vector<uint16_t> all;
            size_t total_new = 0;
            bool bad = false;
            for (size_t k = img_skip; k < image_paths.size(); ++k) {
                std::vector<float> chw;
                int ih = 0, iw = 0, gh = 0, gw = 0;
                std::string verr;
                std::vector<uint16_t> emb;
                try {
                    if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                        std::printf("ERR image_failed %s\n", verr.c_str());
                        bad = true;
                        break;
                    }
                } catch (const std::bad_alloc&) {
                    std::printf("ERR image_failed out_of_memory\n");
                    bad = true;
                    break;
                } catch (const std::exception& ex) {
                    std::printf("ERR image_failed %s\n", ex.what());
                    bad = true;
                    break;
                }
                const int nt = gh * gw;
                total_new += (size_t)nt;
                all.insert(all.end(), emb.begin(), emb.end());
                new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], nt});
            }
            if (bad) { std::fflush(stdout); continue; }
            size_t n10_tail = 0;
            for (size_t i = chosen_pc; i < ids.size(); ++i) n10_tail += (ids[i] == 10);
            if (n10_tail != total_new) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10_tail, total_new);
                std::fflush(stdout);
                continue;
            }
            e.img_emb.swap(all);
            e.img_count = total_new;
            e.img_next = 0;
            has_new_img_tokens = (total_new > 0);
            e.img_active = has_new_img_tokens;
        }
        const double t0 = now_s();
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_new_img_tokens;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (use_parked) {
            best_parked->used = ++park_clock;
            park_live(best_parked);
            if (!best_parked_ckpt->mtp_ok) mtp_live = false;
            have_prev = true;
            const double tr0 = now_s();
            size_t h2d_bytes = 0;
            if (!ncx_park_restore(e, *best_parked, *best_parked_ckpt, h2d_bytes)) {
                e.reset();
                logits_slot = -1;
                e.mtp.reset_ring(0);
                live.clear();
                live_imgs.clear();
                live_prompt_len = 0;
                cks.clear();
                std::printf("ERR context_memory\n");
                std::fflush(stdout);
                continue;
            }
            reused = (int)best_parked_ckpt->toks.size();
            logits_slot = -1;
            live = best_parked_ckpt->toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    ncx_imgs_match_live(c.imgs, live_imgs)) {
                    NcxCkpt copy = c;
                    copy.used = ++clock;
                    cks.push_back(std::move(copy));
                }
            }
            while ((int)cks.size() > max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].toks.size() < cks[v].toks.size()) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            std::fprintf(stderr, "[ncx] conv-cache: restored %d tokens (%.1f MiB H2D) in %.1f ms\n",
                         reused, h2d_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
            std::printf("RESUME %d\n", reused);
        } else if (best) {
            if (conv_on && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live();
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            logits_slot = -1;
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live();
            e.reset();
            logits_slot = -1;
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs = new_live_imgs;
            live_prompt_len = 0;
            cks.clear();
        }
        live.insert(live.end(), ids.begin() + reused, ids.end());
        if (mtp_live) e.mtp_begin_request(ids.data(), (int)ids.size());
        // ---- prefill ----
        const int n = (int)ids.size();
        // P08: check elastic KV capacity upfront and return ERR context_memory instead of exiting the engine process.
        if (e.kv_elastic && !e.ensure_kv_for(n)) {
            e.reset();
            logits_slot = -1;
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs.clear();
            live_prompt_len = 0;
            cks.clear();
            std::printf("ERR context_memory\n");
            std::fflush(stdout);
            continue;
        }
        live_prompt_len = n;
        int o = reused;
        bool stopped = false;
        double last_pp = t0;
        // If the prompt ends with trailing [THINK] (34) / [/THINK] (35) tokens (e.g. reasoning_effort=none),
        // split right before them so we save a checkpoint at [/INST]: multi-turn follow-ups omit the empty
        // thinking block on historical turns and would otherwise miss the end-of-prompt checkpoint by 1-2 tokens.
        int pre_tail = -1;
        if (prefix_cache && !has_new_img_tokens && n >= 18) {
            int pt = n;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 35) --pt;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 34) --pt;
            if (pt < n && pt > reused && pt >= 16) pre_tail = pt;
        }
        const int pp_main_end = (pre_tail > 0 ? pre_tail : n);
#if defined(STRATA_USE_HIP)
        static const bool serve_super_env = std::getenv("NCX_SERVE_SUPER") && std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#else
        static const bool serve_super_env = !std::getenv("NCX_SERVE_SUPER") || std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#endif
        const bool allow_super_serve = serve_super_env && !has_new_img_tokens && (pp_main_end - o) > tmax;
        // P07/P15: pass allow_super=true ONLY when server super-batching can actually run (never waste ~1.96 GiB of hot experts on unused buffers).
        const int ppc = has_new_img_tokens ? tmax : e.pp_begin(pp_main_end - o, tmax, allow_super_serve);
        auto publish_super_ckpt = [&](int pos_len, std::vector<uint8_t>&& blob, bool ck_mtp_ok, std::vector<uint16_t>&& ck_hprev) {
            if (!prefix_cache || pos_len < 16 || live.size() < (size_t)pos_len) return;
            std::vector<NcxImgSig> c_imgs;
            if (!imgs_at_pos((size_t)pos_len, c_imgs)) return;
            for (auto& c : cks) {
                if (c.toks.size() == (size_t)pos_len && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                    c.used = ++clock;
                    return;
                }
            }
            if ((int)cks.size() >= max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            NcxCkpt c;
            c.toks.assign(live.begin(), live.begin() + pos_len);
            c.imgs = std::move(c_imgs);
            c.blob = std::move(blob);
            c.mtp_ok = ck_mtp_ok;
            c.hprev = std::move(ck_hprev);
            c.used = ++clock;
            cks.push_back(std::move(c));
        };
        while (o < n) {
            // P15: Redesigned server super-batches (>= 2 chunks in a round): exact same cuts (4096 borders + pre_tail),
            // per-border GDP checkpoint capture inside layer loop, drafter catch-up from d_lm_streams, and mid-round STOP rollback!
            if (allow_super_serve && e.pp_on && e.pp_lm_on && o < pp_main_end && e.pp_super_T > e.pp_T) {
                std::vector<Engine::SuperChunk> rchunks;
                int cur = o;
                int round_tot = 0;
                while (cur < pp_main_end) {
                    const int Tc = ncx::next_serve_prefill_chunk(cur, n, pre_tail, ppc, tmax, e.pp_on, e.Tcap, e.Tmax);
                    if (Tc <= 0 || round_tot + Tc > e.pp_super_T || cur + Tc > pp_main_end) break;
                    const int end_pos = cur + Tc;
                    const bool want_ck = prefix_cache && (end_pos < n) && (end_pos % 4096 == 0 || end_pos == pre_tail);
                    rchunks.push_back(Engine::SuperChunk{round_tot, Tc, want_ck});
                    round_tot += Tc;
                    cur += Tc;
                }
                if (rchunks.size() >= 2) {
                    // Cap saved checkpoints in one round to max_ckpts newest borders (saves host RAM & D2H copies)
                    int n_ck_tot = 0;
                    for (const auto& ch : rchunks) if (ch.save_ckpt) ++n_ck_tot;
                    if (n_ck_tot > max_ckpts) {
                        int drop = n_ck_tot - max_ckpts;
                        for (auto& ch : rchunks) {
                            if (ch.save_ckpt && drop > 0) { ch.save_ckpt = false; --drop; }
                        }
                    }
                    // Ensure a rollback snapshot exists at round start `o` in case STOP arrives mid-round!
                    const NcxCkpt* existing_start = nullptr;
                    NcxCkpt round_start_snap;
                    if (o > 0) {
                        for (const auto& c : cks) {
                            if (c.toks.size() == (size_t)o && ncx_lcp(c.toks, live, (size_t)o) == (size_t)o) {
                                existing_start = &c;
                                break;
                            }
                        }
                        if (!existing_start) {
                            round_start_snap.toks.assign(live.begin(), live.begin() + o);
                            ncx_ckpt_save(e, round_start_snap);
                        }
                    }
                    std::vector<std::vector<uint8_t>> ckpt_blobs;
                    auto layer_cb = [&](int done_ly, int tot_ly) -> bool {
                        if (stop_req()) return false;
                        const double nw = now_s();
                        if (nw - last_pp > 0.25) {
                            const int est_o = o + (int)((int64_t)round_tot * done_ly / std::max(1, tot_ly));
                            std::printf("PP %d %d %.2f %.2f\n", est_o, n, (nw - t0) * 1000.0, (est_o - reused) / std::max(1e-9, nw - t0));
                            std::fflush(stdout);
                            last_pp = nw;
                        }
                        return true;
                    };
                    const bool ok = e.prefill_super_chunks(ids.data() + o, rchunks, /*want_last_logits=*/false, &ckpt_blobs, layer_cb);
                    if (!ok) {
                        // Mid-round STOP: drop unpublished checkpoints and restore clean recurrent state at round start `o`.
                        if (o > 0) {
                            ncx_ckpt_restore(e, existing_start ? *existing_start : round_start_snap);
                        } else {
                            e.reset();
                            e.mtp.reset_ring(0);
                        }
                        logits_slot = -1;
                        stopped = true;
                        break;
                    }
                    // Round succeeded: feed drafter from d_lm_streams, capture hprev for saved borders, and compute final logits if at end.
                    struct PendCk { int pos_len; size_t blob_idx; bool mtp_ok; std::vector<uint16_t> hprev; };
                    std::vector<PendCk> pend_cks;
                    size_t bi = 0;
                    const int first_cell = mtp_live ? std::max(0, (n - 1) - e.mtp.W_mtp) : n;
                    for (size_t ci = 0; ci < rchunks.size(); ++ci) {
                        const auto& ch = rchunks[ci];
                        const int co = o + ch.off;
                        const int Tc = ch.len;
                        const int end_pos = co + Tc;
                        bool computed_final_h = false;
                        if (mtp_live) {
                            if (end_pos - 1 >= first_cell - 1 || end_pos == n) {
                                nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)ch.off * R * H, e.readout, e.final_norm, e.d_final_h,
                                                     Tc, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                                computed_final_h = true;
                                mtp_prefill_chunk(e, ids.data(), co, Tc, n, have_prev);
                            } else {
                                const int c_end = end_pos - 1;
                                if (c_end > e.mtp.mpos) {
                                    e.mtp.mpos = c_end;
                                    e.mtp.mpos_lo = std::max(e.mtp.mpos_lo, c_end);
                                }
                                if (ch.save_ckpt) {
                                    nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)(ch.off + Tc - 1) * R * H, e.readout, e.final_norm, e.d_final_h,
                                                         1, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                                    CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                                    have_prev = true;
                                }
                            }
                        }
                        if (ch.save_ckpt) {
                            PendCk pc;
                            pc.pos_len = end_pos;
                            pc.blob_idx = bi++;
                            pc.mtp_ok = mtp_live && e.mtp.loaded && e.mtp.mpos == end_pos - 1 && e.mtp.mpos >= 0 && have_prev;
                            if (pc.mtp_ok) {
                                pc.hprev.resize((size_t)H);
                                CK(cudaMemcpyAsync(pc.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
                            }
                            pend_cks.push_back(std::move(pc));
                        }
                        if (end_pos == n) {
                            if (!computed_final_h) {
                                nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)ch.off * R * H, e.readout, e.final_norm, e.d_final_h,
                                                     Tc, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                            }
                            e.logits(Tc - 1, 1);
                            logits_slot = 0;
                            logits_pos = end_pos;
                        }
                    }
                    if (!pend_cks.empty()) {
                        CK(cudaStreamSynchronize(e.st));
                        for (auto& pc : pend_cks) {
                            publish_super_ckpt(pc.pos_len, std::move(ckpt_blobs[pc.blob_idx]), pc.mtp_ok, std::move(pc.hprev));
                        }
                    }
                    o += round_tot;
                    const double nw = now_s();
                    if (nw - last_pp > 0.25 || o == n) {
                        std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                        std::fflush(stdout);
                        last_pp = nw;
                    }
                    if (stop_req()) { stopped = true; break; }
                    continue;
                }
            }
            const int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, ppc, tmax, e.pp_on, e.Tcap, e.Tmax);
            e.forward(ids.data() + o, T);
            if (mtp_live) mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev);
            o += T;
            if (o == n) { e.logits(T - 1, 1); logits_slot = 0; logits_pos = o; }
            if (o < n && (o % 4096 == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            if (e.pp_on) e.pp_end();
            live.resize((size_t)o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        add_ckpt();  // end of prompt
        if (max_new == 0) {
            if (e.pp_on) e.pp_end();
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        if (!std::isfinite(temp) || temp < 0.f) temp = 0.f;
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            return ncx_sample_gpu(e, row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        // Speculative decode: lossless Target Direct Sample Match for sampled requests when enabled by arch default or NCX_SPEC_SAMPLED=1.
        // Lossless: each verified row calls the exact same target sampler/RNG as plain decode and stops at the first mismatch.
        if (g_serve_spec && (temp <= 0.f || e.acfg.spec_sampled)) {
            logits_slot = -1;
            static Spec2* sp_greedy = nullptr;   // keep greedy and sampled cost/acceptance calibration separate
            static Spec2* sp_sampled = nullptr;
            static float last_sampled_temp = -1.f;
            Spec2*& sp_slot = (temp <= 0.f) ? sp_greedy : sp_sampled;
            if (!sp_slot) sp_slot = new Spec2(e);
            Spec2& S = *sp_slot;
            S.cfg.mtp_gate = temp > 0.f ? e.acfg.spec_gate_sampled : e.acfg.spec_gate;
            if (temp > 0.f) {
                if (last_sampled_temp > 0.f && std::fabs(temp - last_sampled_temp) > 0.15f) {
                    S.mtp_rate_ratio = 1.0;
                    S.since_mtp = 0;
                }
                last_sampled_temp = temp;
            }
            const size_t local_exp = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
            const bool peer_shrunk = e.peer_pool && (size_t)e.tier.nhot_active * 4 < local_exp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp && !peer_shrunk;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }  // a draft outside the vocabulary is dropped (drafts are only guesses)
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            if (mtp_live) e.mtp_note_tokens(&next, 1);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = e.spec_allow_cpu_experts();
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            strata::core::slot_hold_emitted(hold, y);
            if (y == 2) finish = "stop";
            else if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) finish = "hold";
            std::function<int(int)> row_sampler;
            std::function<void(int)> prepare_sampler;
            static NcxBatchSampler batch_sampler;
            batch_sampler.prepared_rows = 0;
            if (temp > 0.f) {
                prepare_sampler = [&](int n_rows) {
                    batch_sampler.prepare(e, n_rows, temp, top_p, min_p, top_k);
                };
                row_sampler = [&](int r) -> int {
                    return batch_sampler.sample_row(e, r, row, temp, top_p, min_p, top_k, rng);
                };
            }
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 1 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                const int step_budget = (int)(strata::core::slot_cap(max_new, hold) - gen_cnt);
                if (step_budget <= 0) {
                    if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) finish = "hold";
                    break;
                }
                S.cfg.max_t = std::max(1, std::min(std::min(e.acfg.spec_max_t, e.Tmax), e.max_ctx - e.pos - 1));
                // P08: gracefully end with finish="length" if elastic KV cannot grow further during decode.
                if (e.kv_elastic && !e.ensure_kv_for(e.pos + S.cfg.max_t)) {
                    if (!e.ensure_kv_for(e.pos + 1)) { finish = "length"; break; }
                    S.cfg.max_t = 1;
                }
                bool stop = false;
                const int n = spec2_cycle(S, y, step_budget, emitted, stop, row_sampler, prepare_sampler);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) {
                    std::printf("T %d\n", emitted[(size_t)i]);
                    ++gen_cnt;
                    strata::core::slot_hold_emitted(hold, emitted[(size_t)i]);
                }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) { finish = "hold"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0 && std::strcmp(finish, "hold") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            strata::core::slot_hold_emitted(hold, next);
            if (next == 2) { finish = "stop"; break; }
            if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) { finish = "hold"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            if (e.kv_elastic && !e.ensure_kv_for(e.pos + 1)) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            logits_slot = 0;
            logits_pos = e.pos;
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();  // end of generation (covers the prompt and every token fed back)
        // DONE ... <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>  (the two last fields: tokens proposed from the request's
        // `predict=` ids and how many of them the target accepted; history-lookup drafts are counted on stderr)
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, mtp_accepted, mtp_drafted, reused,
                    (unsigned long long)(e.tier.hits - h0), (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
        if (mtp_drafted || mtp_used)
            std::fprintf(stderr, "[ncx] MTP_STATS used=%llu accepted=%llu drafted=%llu cycles=%llu emitted=%llu\n",
                         mtp_used, mtp_accepted, mtp_drafted, mtp_cycles, mtp_emitted);
        if (look_drafted || pred_drafted)
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
