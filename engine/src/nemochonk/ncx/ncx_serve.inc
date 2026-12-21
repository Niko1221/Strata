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

static size_t ncx_ckpt_stage_bytes(const Engine& e) {
    return ncx_ckpt_layer_bytes() * (size_t)std::count_if(e.L.begin(), e.L.end(), [](const Layer& l) { return l.mixer == 1; });
}

static void ncx_ckpt_save_stage(Engine& e, uint8_t* b) {
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        b += ncx_ckpt_layer_bytes();
    }
    CK(cudaStreamSynchronize(e.st));
}

// the drafter's part of a checkpoint, if the drafter is at the checkpoint's position
static void ncx_ckpt_save_mtp(Engine& e, NcxCkpt& c) {
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == (int)c.toks.size() - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    const size_t front = ncx_ckpt_stage_bytes(e);
    c.blob.resize(front + (e.nxt ? ncx_ckpt_stage_bytes(*e.nxt) : 0));
    ncx_ckpt_save_stage(e, c.blob.data());
    if (e.nxt) {  // runs after the chunk the next stage is reading, so both halves are the state after the same token
        Engine* n = e.nxt;
        uint8_t* b = c.blob.data() + front;  // stays valid when c moves
        e.nxt_job = e.nxt_w->submit([n, b] { ncx_ckpt_save_stage(*n, b); });
        if (!e.pipe_next) e.split_drain();  // in a pipelined prefill the next hand-off waits for it, long before this checkpoint can be read or dropped
    }
    ncx_ckpt_save_mtp(e, c);
}

static void ncx_ckpt_restore_stage(Engine& e, const NcxCkpt& c, size_t& off) {
    const size_t lb = ncx_ckpt_layer_bytes();
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + lb > c.blob.size()) {
            std::fprintf(stderr, "[ncx] conv cache checkpoint size mismatch; skipping layer restore\n");
            break;
        }
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += lb;
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c, bool allow_mtp = true) {
    size_t off = 0;
    ncx_ckpt_restore_stage(e, c, off);
    if (e.nxt) e.nxt_w->run([&] { ncx_ckpt_restore_stage(*e.nxt, c, off); });
    if (allow_mtp && e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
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

static size_t ncx_expected_ckpt_bytes(const Engine& e) {
    size_t n_gdp = 0;
    for (const auto& l : e.L) if (l.mixer == 1) ++n_gdp;
    if (e.nxt) for (const auto& l : e.nxt->L) if (l.mixer == 1) ++n_gdp;
    return n_gdp * ncx_ckpt_layer_bytes();
}

static bool ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck, size_t& h2d_out, bool& mtp_restored) {
    h2d_out = 0;
    mtp_restored = false;
    const int pc = (int)ck.toks.size();
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    if (pc < 0 || p.saved_len < pc) {
        std::fprintf(stderr, "[ncx] conv cache size mismatch; skipping restore\n");
        e.reset();
        e.mtp.reset_ring(0);
        return false;
    }
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = saved_kc_b + saved_vc_b + saved_ikc_b;
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    if (p.dsa_kv.size() != n_dsa * saved_lb || ck.blob.size() != ncx_expected_ckpt_bytes(e)) {
        std::fprintf(stderr, "[ncx] conv cache size mismatch; skipping restore\n");
        e.reset();
        e.mtp.reset_ring(0);
        return false;
    }
    e.reset();
    e.mtp.reset_ring(0);
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc)) { std::fprintf(stderr, "elastic KV: out of memory restoring %d tokens\n", pc); std::exit(5); }
    }
    e.kv_ensure(pc);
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
    bool mtp_ok_use = ck.mtp_ok;
    if (e.mtp.loaded && ck.mtp_ok) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        if (p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty() && p.mtp_ring.size() == 2 * kb + 2 * sb) {
            CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
            e.mtp.mpos_lo = p.mtp_mpos_lo;
            e.mtp.ring_max_written = p.mtp_ring_max;
            h2d_bytes += p.mtp_ring.size();
        } else {
            if (!p.mtp_ring.empty()) {
                std::fprintf(stderr, "[ncx] conv cache MTP ring size mismatch; skipping MTP restore\n");
            }
            mtp_ok_use = false;
        }
    } else if (e.mtp.loaded) {
        mtp_ok_use = false;
    }
    if (mtp_ok_use && ck.hprev.size() != (size_t)H) mtp_ok_use = false;
    ncx_ckpt_restore(e, ck, mtp_ok_use);
    h2d_bytes += ck.blob.size() + (mtp_ok_use ? ck.hprev.size() * 2 : 0);
    h2d_out = h2d_bytes;
    mtp_restored = mtp_ok_use;
    return true;
}

#include "ncx_conv_disk.inc"

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int id) -> float {
        const float v = lg[(size_t)id];
        return std::isfinite(v) ? v : -1e30f;
    };
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) {
        const float va = safe_lg(a), vb = safe_lg(b);
        return va > vb || (va == vb && a < b);
    });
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

// NCX_SAMPLE_GPU=1: ncx_sample over the candidates the GPU kept (every logit within the cut of the row's best).
// An entry left out is below exp(-20) of the best token; the default min_p (0.005) drops those anyway, so the draw is the same.
static int ncx_sample_cands(const int32_t* ids, const float* vals, int n, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    static thread_local std::vector<int> ord;
    ord.resize((size_t)n);
    for (int i = 0; i < n; ++i) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return vals[a] > vals[b] || (vals[a] == vals[b] && ids[a] < ids[b]); });
    if (top_k > 0) n = std::min(n, top_k);
    static thread_local std::vector<double> p;
    p.resize((size_t)n);
    const double mx = vals[ord[0]];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((vals[ord[(size_t)i]] - mx) / temp); sum += p[(size_t)i]; }
    for (int i = 0; i < n; ++i) p[(size_t)i] /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return ids[ord[(size_t)i]]; }
    return ids[ord[0]];
}

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024,
                         const std::string& conv_dir = std::string(), double conv_gb = 0.0, const std::string& conv_identity = std::string()) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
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
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
#if defined(STRATA_USE_HIP)
    const char* ncx_backend = "hip";
#else
    const char* ncx_backend = "cuda";
#endif
    const int ncx_gpus = 1 + ((e.peer_dev >= 0 && e.peer) ? 1 : 0);
    uint64_t ncx_cache_bytes = 0;
    for (uint32_t c : e.tier.slot_cap) ncx_cache_bytes += c;
    if (ncx_cache_bytes == 0 && e.tier.nslots > 0) ncx_cache_bytes = (uint64_t)e.tier.nslots * e.tier.slot_bytes;
    const int ncx_cache_mib = (int)(ncx_cache_bytes >> 20);
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=%s gpus=%d blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d\n",
                ncx_backend, ncx_gpus, VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), ncx_cache_mib, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    std::vector<NcxImgSig> live_imgs;  // complete images represented in live KV
    uint64_t clock = 0;
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
    }
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    std::vector<std::unique_ptr<NcxParkedConv>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0;
    // disk tier (ncx_conv_disk.inc): what the RAM cache would drop goes to files instead
    NcxConvDisk disk;
    bool disk_on = false;
    if (conv_on && !conv_dir.empty() && conv_gb > 0.0) {
        char idx[256];
        std::snprintf(idx, sizeof idx, " kv=%d att_hd=%d idx_hd=%d mtp=%d w_mtp=%d", (int)e.kv_type, (int)ATT_HD, (int)IDX_HD, e.mtp.loaded ? 1 : 0, e.mtp.W_mtp);
        std::string derr;
        disk_on = disk.open(conv_dir, (uint64_t)(conv_gb * 1073741824.0), conv_identity + idx, derr);
        if (disk_on) std::fprintf(stderr, "[ncx] conv-cache: disk tier ON (%s, %zu file(s), %.1f of %.1f GiB, %zu stale/damaged removed)\n",
                                  conv_dir.c_str(), disk.count(), disk.total_bytes() / 1073741824.0, disk.cap() / 1073741824.0, disk.dropped());
        else std::fprintf(stderr, "[ncx] conv-cache: disk tier not used: %s\n", derr.c_str());
    } else if (!conv_on && !conv_dir.empty() && conv_gb > 0.0) {
        std::fprintf(stderr, "[ncx] conv-cache: disk tier requested (%s) but --conversation-cache-mib <= 0; disk tier disabled\n", conv_dir.c_str());
    }
    auto disk_write = [&](const NcxParkedConv& p, const char* why) {
        if (!disk_on || p.toks.empty() || disk.has(p.toks)) return;
        const double tw0 = now_s();
        std::string derr;
        const size_t pb = p.total_bytes();
        if (disk.save(p, derr))
            std::fprintf(stderr, "[ncx] conv-cache: wrote %zu tokens to disk (%s; %.1f MiB in %.2f s; %zu file(s), %.1f of %.1f GiB)\n", p.toks.size(), why,
                         pb / 1048576.0, now_s() - tw0, disk.count(), disk.total_bytes() / 1073741824.0, disk.cap() / 1073741824.0);
        else std::fprintf(stderr, "[ncx] conv-cache: %zu tokens not written to disk (%s): %s\n", p.toks.size(), why, derr.c_str());
    };
    e.reset();
    std::vector<float> row(VOCAB);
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
        // Drop any superseded strict-prefix snapshot of the same conversation (never evict `protect`).
        for (size_t i = 0; i < parked.size();) {
            if (parked[i].get() != protect && parked[i]->toks.size() < len &&
                ncx_lcp(parked[i]->toks, live, parked[i]->toks.size()) == parked[i]->toks.size() &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = ncx_park_need_bytes(e, e.pos, live, cur_imgs, cks);
        if (need > conv_cache_bytes) {
            if (disk_on) {  // larger than the whole RAM cache: straight to disk
                NcxParkedConv big;
                ncx_park_save(e, big, live, cur_imgs, cks);
                disk_write(big, "larger than the RAM cache");
            }
            return;
        }
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) {
                if (disk_on) {  // remaining RAM slots are pinned by `protect`: spill live straight to disk instead of dropping it
                    NcxParkedConv spill;
                    ncx_park_save(e, spill, live, cur_imgs, cks);
                    disk_write(spill, "RAM cache pinned by restore");
                }
                return;
            }
            disk_write(*parked[victim], "evicted from the RAM cache");
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        const double tp0 = now_s();
        std::unique_ptr<NcxParkedConv> p(new NcxParkedConv());
        ncx_park_save(e, *p, live, cur_imgs, cks);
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
        if (line == "QUIT" || line == "EXIT") {
            if (disk_on) {  // keep the parked conversations for the next start
                park_live();
                for (const auto& pp : parked) disk_write(*pp, "engine stopping");
            }
            break;
        }
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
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
        std::mt19937_64 rng(seed);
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
        // disk tier: a longer prefix that is only on disk is read back into host memory (worth it from conv_min_tokens more than RAM has)
        std::unique_ptr<NcxParkedConv> disk_conv;
        if (prefix_cache && disk_on) {
            const int have = (int)std::max(best ? best->toks.size() : 0, best_parked_ckpt ? best_parked_ckpt->toks.size() : 0);
            size_t di = 0;
            int dpc = 0;
            if (disk.find_best(ids, have + conv_min_tokens, di, dpc)) {
                const double td0 = now_s();
                disk_conv.reset(new NcxParkedConv());
                std::string derr;
                if (disk.load(di, *disk_conv, derr)) {
                    for (auto& c : disk_conv->ckpts)
                        if ((int)c.toks.size() == dpc && ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) { best_parked = disk_conv.get(); best_parked_ckpt = &c; break; }
                    std::fprintf(stderr, "[ncx] conv-cache: read %zu tokens from disk (%.1f MiB in %.2f s), resuming at %d\n",
                                 disk_conv->toks.size(), disk_conv->total_bytes() / 1048576.0, now_s() - td0, dpc);
                } else {
                    std::fprintf(stderr, "[ncx] conv-cache: disk read failed: %s\n", derr.c_str());
                    disk_conv.reset();
                }
            }
            if (disk_conv && best_parked != disk_conv.get()) disk_conv.reset();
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
                if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw) || !e.encode_image_elastic(*vis, chw.data(), ih, iw, emb, gh, gw, verr)) {
                    std::printf("ERR image_failed %s\n", verr.c_str());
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
            bool mtp_restored = false;
            if (ncx_park_restore(e, *best_parked, *best_parked_ckpt, h2d_bytes, mtp_restored)) {
                if (!mtp_restored) mtp_live = false;
                reused = (int)best_parked_ckpt->toks.size();
                live = best_parked_ckpt->toks;
                live_imgs = new_live_imgs;
                cks.clear();
                const size_t exp_ckpt_b = ncx_expected_ckpt_bytes(e);
                for (const auto& c : best_parked->ckpts) {
                    if (c.toks.size() <= (size_t)reused && c.blob.size() == exp_ckpt_b &&
                        ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                        ncx_imgs_match_live(c.imgs, live_imgs)) {
                        NcxCkpt copy = c;
                        if (!mtp_restored || copy.hprev.size() != (size_t)H) copy.mtp_ok = false;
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
                disk_conv.reset();  // the file stays on disk; free the host copy now
                std::printf("RESUME %d\n", reused);
            } else {
                have_prev = false;
                mtp_live = e.mtp.loaded && g_serve_spec && !has_new_img_tokens;
                reused = 0;
                live.clear();
                live_imgs = new_live_imgs;
                cks.clear();
                disk_conv.reset();
            }
        } else if (best) {
            if (conv_on && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live();
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live();
            e.reset();
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs = new_live_imgs;
            cks.clear();
        }
        live.insert(live.end(), ids.begin() + reused, ids.end());
        if (mtp_live) e.mtp_begin_request(ids.data(), (int)ids.size());
        // ---- prefill ----
        const int n = (int)ids.size();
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
        const bool serve_super_ok = !has_new_img_tokens && !mtp_live && !e.prof;
        const int serve_super_cap = (serve_super_ok && e.peer && e.peer_pool && prefix_cache) ? 4096 : 0;
        const int ppc = has_new_img_tokens ? tmax : e.pp_begin(n - o, tmax, serve_super_ok, serve_super_cap);  // sp-pp-pool: big prefill chunk on the row scratch borrowed from the cold hot slots (restored by the first decode step)
        // Use prefill_super() (#10480) for leading large spans so each off-card MoE expert crosses PCIe once per super-chunk
        // instead of once per 4K e.forward() call. Keep the final mtp_tail tokens on e.forward() so mtp_prefill_chunk() has exact d_final_h.
        const bool super_allowed = !has_new_img_tokens && !e.prof && (!e.peer || serve_super_ok);
        const int mtp_tail = (mtp_live && e.mtp.loaded) ? (e.mtp.W_mtp + 2) : 0;
        bool used_super = false;
        while (o < n) {
            const int to4k = 4096 - (o % 4096);
            const int super_lim = (pre_tail > o) ? pre_tail : n;
            if (super_allowed && e.pp_on && e.pp_lm_on && (super_lim - o) > mtp_tail && (super_lim - o) > e.pp_T) {
                const int cur_super_cap = std::max(e.pp_T, e.pp_super_T);
                int step = std::min(cur_super_cap, (super_lim - o) - mtp_tail);
                if (serve_super_cap > 0 && to4k < step && step > e.pp_T) step = to4k;
                const int rem = (o + step) % 4096;
                if (rem != 0 && (o + step) < super_lim && step > e.pp_T + rem) step -= rem;
                const int tail = step % e.pp_T;
                if (step > e.pp_T && tail > 0 && tail <= 8) step -= tail;
                if (step > e.pp_T) {
                    const bool is_last = (o + step == n);
                    e.prefill_super(ids.data() + o, step, /*want_last_logits=*/is_last);
                    used_super = true;
                    o += step;
                    if (o < n && (o % 4096 == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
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
            if (used_super) {
                CK(cudaStreamSynchronize(e.st));
                CK(cudaStreamSynchronize(e.stc));
                used_super = false;
            }
            int T = std::min(ppc, n - o);
            if (pre_tail > o && o + T > pre_tail) T = pre_tail - o;
            if (to4k < T) T = to4k;
            if (e.pp_on && T <= 8 && o + T < n && o + T != pre_tail) T = std::min(n - o, 9);  // never a decode-sized chunk in the middle of a borrowed prefill (it would end the borrow)
            e.pipe_next = e.nxt && o + T < n;
            e.forward(ids.data() + o, T);
            if (mtp_live && e.fin_rows) {  // pipelined layer split: the drafter reads the previous chunk now, its final rows came back with this hand-off
                mtp_prefill_chunk(e, ids.data(), o - e.fin_rows, e.fin_rows, n, have_prev, e.d_fin);
                CK(cudaStreamSynchronize(e.st));  // the next embed_rows refills the pinned rows this one uploads
                if (!cks.empty() && cks.back().toks.size() == (size_t)o && !cks.back().mtp_ok) ncx_ckpt_save_mtp(e, cks.back());
            }
            if (mtp_live && !e.pipe_next) mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev, e.d_final_h);
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && (o % 4096 == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        if (used_super) { CK(cudaStreamSynchronize(e.st)); CK(cudaStreamSynchronize(e.stc)); used_super = false; }
        e.pipe_next = false;
        e.split_drain();  // stopped: the next stage finishes its chunk first
        e.fin_under_way = 0;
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
        static const bool gpu_cands = std::getenv("NCX_SAMPLE_GPU") && std::atoi(std::getenv("NCX_SAMPLE_GPU")) != 0;
        const float cand_cut = 20.f * std::max(temp, 0.05f);
        auto sample_row = [&](int r) -> int {  // row r of the logits, its candidates fetched by row_cands; a flatter row takes the full copy
            const int cnt = e.h_cand_cnt[r];
            if (cnt >= 1 && cnt <= Engine::CAND_CAP)
                return ncx_sample_cands(e.h_cand_ids.data() + (size_t)r * Engine::CAND_CAP, e.h_cand_val.data() + (size_t)r * Engine::CAND_CAP, cnt, temp, top_p, min_p, top_k, rng);
            CK(cudaMemcpy(row.data(), e.d_logits + (size_t)r * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            return ncx_sample(row, temp, top_p, min_p, top_k, rng);
        };
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            if (gpu_cands && min_p > 0.f) {  // the GPU keeps the entries within 20 x temperature of the best (min_p == 0 keeps full logits)
                e.row_cands(1, cand_cut, false);
                return sample_row(0);
            }
            CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            return ncx_sample(row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        // Speculative decode: drafts from the client's predicted output and from the history, verified in one window.
        // Lossless: the output is what plain decoding gives (row-invariant kernels; CPU experts are off while this runs).
        // Greedy only, unless NCX_SPEC_SAMPLED=1 (with NCX_SAMPLE_GPU=1): then each window row is sampled in order and a draft is kept when the draw is that token.
        static const bool spec_sampled = std::getenv("NCX_SPEC_SAMPLED") && std::atoi(std::getenv("NCX_SPEC_SAMPLED")) != 0;
        if (g_serve_spec && (temp <= 0.f || (spec_sampled && gpu_cands && min_p > 0.f))) {
            static Spec2* sp_mode[2] = {nullptr, nullptr};  // costs and acceptance estimates carry over from request to request, kept apart for greedy and sampled requests
            Spec2*& sp = sp_mode[temp > 0.f ? 1 : 0];
            if (!sp) sp = new Spec2(e);
            Spec2& S = *sp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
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
            if (temp > 0.f) { S.sample = sample_row; S.sample_cut = cand_cut; } else S.sample = nullptr;
            S.begin(ids, next);
            if (mtp_live) e.mtp_note_tokens(&next, 1);
            const bool cpu_prev = e.cpu_experts_on;
            const bool nxt_cpu_prev = e.nxt ? e.nxt->cpu_experts_on : false;
            e.cpu_experts_on = e.spec_allow_cpu_experts();
            if (e.nxt) e.nxt->cpu_experts_on = e.nxt->spec_allow_cpu_experts();  // the next stage is idle here
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            if (y == 2) finish = "stop";
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 1 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                S.cfg.max_t = std::max(1, std::min(std::min(e.acfg.spec_max_t, e.Tmax), e.max_ctx - e.pos - 1));
                bool stop = false;
                const int n = spec2_cycle(S, y, max_new - gen_cnt, emitted, stop);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) { std::printf("T %d\n", emitted[(size_t)i]); ++gen_cnt; }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            e.split_drain();
            if (e.nxt) e.nxt->cpu_experts_on = nxt_cpu_prev;
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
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
