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

static size_t ncx_ckpt_layer_bytes(const Engine& e) {
    return (size_t)(e.gdp_dq() + e.gdp_dk() + e.gdp_dv()) * 3 * 2 + (size_t)e.gdp_heads() * GDP_V * GDP_QK * 4;
}

static size_t ncx_ckpt_stage_bytes(const Engine& e) {
    return ncx_ckpt_layer_bytes(e) * (size_t)std::count_if(e.L.begin(), e.L.end(), [](const Layer& l) { return l.mixer == 1; });
}

static size_t ncx_expected_ckpt_bytes(const Engine& e) {
    return ncx_ckpt_stage_bytes(e) + (e.nxt ? ncx_ckpt_stage_bytes(*e.nxt) : (e.tp_peer ? ncx_ckpt_stage_bytes(*e.tp_peer) : 0));
}

static void ncx_ckpt_save_stage(Engine& e, uint8_t* b, int slot = 0) {
    const size_t dq6 = (size_t)e.gdp_dq() * 6;
    const size_t dk6 = (size_t)e.gdp_dk() * 6;
    const size_t dv6 = (size_t)e.gdp_dv() * 6;
    const size_t ssm_b = (size_t)e.gdp_heads() * GDP_V * GDP_QK * 4;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const auto state = l.gdp.state(slot);
        CK(cudaMemcpyAsync(b, state.q_conv, dq6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + dq6, state.k_conv, dk6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + dq6 + dk6, state.v_conv, dv6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + dq6 + dk6 + dv6, state.ssm, ssm_b, cudaMemcpyDeviceToHost, e.st));
        b += dq6 + dk6 + dv6 + ssm_b;
    }
    CK(cudaStreamSynchronize(e.st));
}

// the drafter's part of a checkpoint, if the drafter is at the checkpoint's position
static void ncx_ckpt_save_mtp(Engine& e, NcxCkpt& c, bool mtp_has_prev = true) {
    c.mtp_ok = e.batch_slots <= 1 && mtp_has_prev && e.mtp.loaded && e.mtp.mpos == (int)c.toks.size() - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_save(Engine& e, NcxCkpt& c, int slot = 0, bool mtp_has_prev = true) {
    const size_t front = ncx_ckpt_stage_bytes(e);
    const size_t extra = e.nxt ? ncx_ckpt_stage_bytes(*e.nxt) : (e.tp_peer ? ncx_ckpt_stage_bytes(*e.tp_peer) : 0);
    c.blob.resize(front + extra);
    ncx_ckpt_save_stage(e, c.blob.data(), slot);
    if (e.nxt) {  // runs after the chunk the next stage is reading, so both halves are the state after the same token
        Engine* n = e.nxt;
        uint8_t* b = c.blob.data() + front;  // stays valid when c moves
        e.nxt_job = e.nxt_w->submit([n, b, slot] { ncx_ckpt_save_stage(*n, b, slot); });
        if (!e.pipe_next) e.split_drain();  // in a pipelined prefill the next hand-off waits for it, long before this checkpoint can be read or dropped
    } else if (e.tp_peer) {
        e.tp_drain();
        Engine* p = e.tp_peer;
        uint8_t* b = c.blob.data() + front;
        e.tp_w->run([p, b, slot] { ncx_ckpt_save_stage(*p, b, slot); });
    }
    ncx_ckpt_save_mtp(e, c, mtp_has_prev);
}

static void ncx_ckpt_restore_stage(Engine& e, const NcxCkpt& c, size_t& off, int slot = 0) {
    const size_t dq6 = (size_t)e.gdp_dq() * 6;
    const size_t dk6 = (size_t)e.gdp_dk() * 6;
    const size_t dv6 = (size_t)e.gdp_dv() * 6;
    const size_t ssm_b = (size_t)e.gdp_heads() * GDP_V * GDP_QK * 4;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const auto state = l.gdp.state(slot);
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(state.q_conv, b, dq6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(state.k_conv, b + dq6, dk6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(state.v_conv, b + dq6 + dk6, dv6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(state.ssm, b + dq6 + dk6 + dv6, ssm_b, cudaMemcpyHostToDevice, e.st));
        off += dq6 + dk6 + dv6 + ssm_b;
    }
    if (e.kv_stream_on) {
        // Rewinding pos to an earlier checkpoint invalidates any hot-cached KV entries from positions >= new pos.
        for (auto& l : e.L) {
            if (l.mixer == 2 && l.dsa.kv_stream.hot_cache_engaged) {
                l.dsa.kv_stream.reset_hot_cache(e.st);
                l.dsa.kv_stream.hot_cache_engaged = true;
            }
        }
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c, bool allow_mtp = true, int slot = 0, int keep_tokens = -1) {
    size_t off = 0;
    ncx_ckpt_restore_stage(e, c, off, slot);
    if (e.nxt) e.nxt_w->run([&] { ncx_ckpt_restore_stage(*e.nxt, c, off, slot); });
    if (e.tp_peer) {
        e.tp_drain();
        e.tp_w->run([&] { ncx_ckpt_restore_stage(*e.tp_peer, c, off, slot); });
    }
    if (allow_mtp && e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
        e.mtp.mpos_lo = std::min(e.mtp.mpos, std::max(e.mtp.mpos_lo, e.mtp.ring_max_written - e.mtp.W_mtp));
        CK(cudaStreamSynchronize(e.st));
    }
    // Preserve KV needed by the incoming prompt when requested; otherwise release
    // physical pages left mapped beyond the restored checkpoint position (#12650).
    if (e.batch_slots <= 1 && slot == 0 && e.kv_elastic && !e.pp_on) e.trim_kv_for(std::max(e.pos, keep_tokens));
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static NcxParkArena g_park_arena;  // reserved by run_serve_ncx with --conversation-cache-reserve

// Uninitialized host buffer for parked DSA KV snapshots (#12645): a block of the arena above when it is on, else plain
// malloc. Not madvise(MADV_HUGEPAGE)d (#12805): with Linux's default defrag=madvise every fault then compacts memory first,
// and parking 60K-170K tokens stalled up to 83 s once the page cache had filled RAM.
struct NcxRawBuf {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    bool in_arena = false;
    NcxRawBuf() = default;
    ~NcxRawBuf() { clear(); }
    NcxRawBuf(const NcxRawBuf&) = delete;
    NcxRawBuf& operator=(const NcxRawBuf&) = delete;
    NcxRawBuf(NcxRawBuf&& o) noexcept : ptr(o.ptr), len(o.len), in_arena(o.in_arena) {
        o.ptr = nullptr; o.len = 0; o.in_arena = false;
    }
    NcxRawBuf& operator=(NcxRawBuf&& o) noexcept {
        if (this != &o) {
            clear();
            ptr = o.ptr; len = o.len; in_arena = o.in_arena;
            o.ptr = nullptr; o.len = 0; o.in_arena = false;
        }
        return *this;
    }
    void clear() noexcept {
        if (ptr && in_arena) g_park_arena.give(ptr);
        else if (ptr) std::free(ptr);
        ptr = nullptr;
        len = 0;
        in_arena = false;
    }
    void resize(size_t n) {
        if (n == len) return;
        clear();
        if (n == 0) return;
        in_arena = g_park_arena.on();
        ptr = in_arena ? g_park_arena.take(n) : static_cast<uint8_t*>(std::malloc(n));
        if (!ptr) { in_arena = false; throw std::bad_alloc(); }
        len = n;
    }
    uint8_t* data() noexcept { return ptr; }
    const uint8_t* data() const noexcept { return ptr; }
    size_t size() const noexcept { return len; }
    bool empty() const noexcept { return len == 0; }
};

// Double-buffered pinned host staging buffer for fast PCIe D2H/H2D conversation parking & restore.
struct NcxStagingBuf {
    static constexpr size_t CHUNK = 16ull << 20;
    static constexpr size_t THRESHOLD = 1ull << 20;
#if !defined(STRATA_USE_HIP)
    uint8_t* buf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool ready = false;
    bool tried = false;
    ~NcxStagingBuf() {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) { (void)cudaEventDestroy(ev[i]); ev[i] = nullptr; }
            if (buf[i]) { (void)cudaFreeHost(buf[i]); buf[i] = nullptr; }
        }
    }
    bool ensure() {
        if (tried) return ready;
        tried = true;
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc(&buf[i], CHUNK, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                for (int j = 0; j < 2; ++j) {
                    if (ev[j]) { (void)cudaEventDestroy(ev[j]); ev[j] = nullptr; }
                    if (buf[j]) { (void)cudaFreeHost(buf[j]); buf[j] = nullptr; }
                }
                ready = false;
                return false;
            }
        }
        ready = true;
        return true;
    }
    void copy_d2h(void* dst, const void* src_dev, size_t n, cudaStream_t st) {
        if (n == 0) return;
        if (n <= THRESHOLD || !ensure()) {
            CK(cudaMemcpyAsync(dst, src_dev, n, cudaMemcpyDeviceToHost, st));
            return;
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        const uint8_t* src = static_cast<const uint8_t*>(src_dev);
        size_t pend_off[2] = {0, 0}, pend_len[2] = {0, 0};
        bool in_flight[2] = {false, false};
        int cur = 0;
        for (size_t off = 0; off < n;) {
            if (in_flight[cur]) {
                CK(cudaEventSynchronize(ev[cur]));
                std::memcpy(out + pend_off[cur], buf[cur], pend_len[cur]);
                in_flight[cur] = false;
            }
            const size_t len = std::min(CHUNK, n - off);
            CK(cudaMemcpyAsync(buf[cur], src + off, len, cudaMemcpyDeviceToHost, st));
            CK(cudaEventRecord(ev[cur], st));
            pend_off[cur] = off;
            pend_len[cur] = len;
            in_flight[cur] = true;
            off += len;
            cur ^= 1;
        }
        for (int s = 0; s < 2; ++s) {
            const int idx = (cur + s) & 1;
            if (in_flight[idx]) {
                CK(cudaEventSynchronize(ev[idx]));
                std::memcpy(out + pend_off[idx], buf[idx], pend_len[idx]);
                in_flight[idx] = false;
            }
        }
    }
    void copy_h2d(void* dst_dev, const void* src, size_t n, cudaStream_t st) {
        if (n == 0) return;
        if (n <= THRESHOLD || !ensure()) {
            CK(cudaMemcpyAsync(dst_dev, src, n, cudaMemcpyHostToDevice, st));
            return;
        }
        uint8_t* dst = static_cast<uint8_t*>(dst_dev);
        const uint8_t* in = static_cast<const uint8_t*>(src);
        bool in_flight[2] = {false, false};
        int cur = 0;
        for (size_t off = 0; off < n;) {
            if (in_flight[cur]) {
                CK(cudaEventSynchronize(ev[cur]));
                in_flight[cur] = false;
            }
            const size_t len = std::min(CHUNK, n - off);
            std::memcpy(buf[cur], in + off, len);
            CK(cudaMemcpyAsync(dst + off, buf[cur], len, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(ev[cur], st));
            in_flight[cur] = true;
            off += len;
            cur ^= 1;
        }
        for (int s = 0; s < 2; ++s) {
            const int idx = (cur + s) & 1;
            if (in_flight[idx]) {
                CK(cudaEventSynchronize(ev[idx]));
                in_flight[idx] = false;
            }
        }
    }
#else
    void copy_d2h(void* dst, const void* src_dev, size_t n, cudaStream_t st) {
        if (n) CK(cudaMemcpyAsync(dst, src_dev, n, cudaMemcpyDeviceToHost, st));
    }
    void copy_h2d(void* dst_dev, const void* src, size_t n, cudaStream_t st) {
        if (n) CK(cudaMemcpyAsync(dst_dev, src, n, cudaMemcpyHostToDevice, st));
    }
#endif
};
// Opt-in host-RAM conversation parking (--conversation-cache-mib): snapshots all live GDP recurrent checkpoints
// (NcxCkpt) and the 8 DSA attention KV layers [0, saved_len) + Fast Partial-MTP INT8 ring so switching chats
// restores any matching checkpoint prefix over PCIe instead of re-prefilling from token 0.
struct NcxParkedConv {
    uint64_t id = 0;
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    NcxRawBuf dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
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
    const size_t kv_rb = e.sm120_kv_planar ? (size_t)ATT_HD : nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t sc_rb = e.sm120_kv_planar ? ((e.kv_type == NcKvType::FP8) ? sizeof(float) : (size_t)(ATT_HD / 32) * 2u) : 0u;
    const size_t index_rb = (size_t)IDX_HD * 2 * (e.sm120_idx_on ? 2 : 1);
    return (size_t)len * (2 * (kv_rb + sc_rb) + index_rb);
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
    const bool mtp_valid = e.batch_slots <= 1 && e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        bytes += (e.tp_peer ? ncx_ckpt_layer_bytes(e) * 2u : ncx_ckpt_layer_bytes(e)) * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static bool ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          std::vector<NcxCkpt>& cks, bool consume_cks = false, int len_override = -1, int slot = 0,
                          NcxStagingBuf* stg = nullptr) {
    const int len = (len_override >= 0) ? len_override : e.pos;
    if (len <= 0 || live.size() < (size_t)len) return false;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.imgs = live_imgs;
    p.ckpts.clear();
    bool has_end = false;
    for (auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        if (c.toks.size() == (size_t)len) has_end = true;
        if (consume_cks) p.ckpts.push_back(std::move(c));
        else p.ckpts.push_back(c);
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c, slot);
        p.ckpts.push_back(std::move(end_c));
    }
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    const bool use_planar = e.sm120_kv_planar;
    const size_t kv_rb = use_planar ? (size_t)ATT_HD : nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t sc_rb = use_planar ? ((e.kv_type == NcKvType::FP8) ? sizeof(float) : (size_t)(ATT_HD / 32) * 2u) : 0u;
    const size_t kc_b = (size_t)len * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ks_b = (size_t)len * sc_rb;
    const size_t vs_b = ks_b;
    const size_t ikc_b = (size_t)len * IDX_HD * 2;
    const size_t ikc16_b = e.sm120_idx_on ? ikc_b : 0u;
    const size_t lb = ncx_dsa_kv_layer_bytes(e, len);
    try {
        p.dsa_kv.resize(n_dsa * lb);
    } catch (const std::bad_alloc&) {
        p.dsa_kv.clear();
        p.ckpts.clear();
        p.toks.clear();
        p.saved_len = 0;
        return false;
    }
    if (e.kv_stream_on) CK(cudaStreamSynchronize(e.st));
    struct ParkHostCopy {
        uint8_t* dst;
        const uint8_t* kc;
        const uint8_t* vc;
        const uint8_t* ikc;
    };
    std::vector<ParkHostCopy> host_copies;
    if (e.kv_stream_on) host_copies.reserve(n_dsa);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        const auto& dsa = l.dsa.cache(slot);
        uint8_t* b = p.dsa_kv.data() + off;
        if (e.kv_stream_on && l.dsa.kv_stream.h_kc) {
            // Authoritative streamed KV already lives in contiguous host VA [0, len) across lazy chunks;
            // plain std::memcpy avoids cudaMemcpyDeviceToHost invalid-argument across separate cudaHostRegister regions.
            host_copies.push_back(ParkHostCopy{b, static_cast<const uint8_t*>(l.dsa.kv_stream.h_kc),
                                               static_cast<const uint8_t*>(l.dsa.kv_stream.h_vc),
                                               static_cast<const uint8_t*>(l.dsa.kv_stream.h_ikc)});
        } else if (stg) {
            stg->copy_d2h(b, dsa.kc, kc_b, e.st);
            stg->copy_d2h(b + kc_b, dsa.vc, vc_b, e.st);
            stg->copy_d2h(b + kc_b + vc_b, dsa.ikc, ikc_b, e.st);
        } else {
            CK(cudaMemcpyAsync(b, dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(b + kc_b, dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(b + kc_b + vc_b, dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        }
        size_t xoff = kc_b + vc_b + ikc_b;
        if (use_planar && dsa.ks && dsa.vs) {
            CK(cudaMemcpyAsync(b + xoff, dsa.ks, ks_b, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(b + xoff + ks_b, dsa.vs, vs_b, cudaMemcpyDeviceToHost, e.st));
            xoff += ks_b + vs_b;
        }
        if (ikc16_b > 0 && dsa.ikc_f16) {
            CK(cudaMemcpyAsync(b + xoff, dsa.ikc_f16, ikc16_b, cudaMemcpyDeviceToHost, e.st));
        }
        off += lb;
    }
    if (!host_copies.empty()) {
        const size_t total_hc = host_copies.size() * (kc_b + vc_b + ikc_b);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const size_t nth = (total_hc >= (8u << 20)) ? std::min<size_t>(host_copies.size(), (size_t)std::min<unsigned>(8u, hw)) : 1u;
        auto do_copy = [&](size_t i) {
            const ParkHostCopy& c = host_copies[i];
            std::memcpy(c.dst, c.kc, kc_b);
            std::memcpy(c.dst + kc_b, c.vc, vc_b);
            std::memcpy(c.dst + kc_b + vc_b, c.ikc, ikc_b);
        };
        if (nth <= 1) {
            for (size_t i = 0; i < host_copies.size(); ++i) do_copy(i);
        } else {
            std::atomic<size_t> next_i{0};
            std::vector<std::thread> th;
            th.reserve(nth);
            for (size_t t = 0; t < nth; ++t) {
                th.emplace_back([&]() {
                    for (;;) {
                        const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (i >= host_copies.size()) break;
                        do_copy(i);
                    }
                });
            }
            for (auto& t : th) t.join();
        }
    }
    const bool mtp_valid = e.batch_slots <= 1 && e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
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
        try {
            p.mtp_ring.resize(2 * kb + 2 * sb);
        } catch (const std::bad_alloc&) {
            p.mtp_ring.clear();
            p.mtp_w = 0;
            for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
            CK(cudaStreamSynchronize(e.st));
            return true;
        }
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
    return true;
}

static bool ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck, size_t& h2d_bytes_out,
                             bool& mtp_restored, int slot = 0, bool reset_engine = true,
                             NcxStagingBuf* stg = nullptr) {
    mtp_restored = false;
    if (p.saved_len <= 0 || p.saved_len > e.max_ctx || p.toks.size() != (size_t)p.saved_len ||
        ck.toks.empty() || ck.toks.size() > p.toks.size() || ck.blob.size() != ncx_expected_ckpt_bytes(e)) return false;
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    if (p.dsa_kv.size() != n_dsa * ncx_dsa_kv_layer_bytes(e, p.saved_len)) return false;
    const int pc = (int)ck.toks.size();
    const int saved_pos = e.pos;
    if (reset_engine) {
        e.reset();
        e.mtp.reset_ring(0);
    }
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc, slot)) {
            std::fprintf(stderr, "[ncx] elastic KV: out of memory restoring %d tokens (slot %d)\n", pc, slot);
            return false;
        }
    }
    if (e.kv_stream_on && !e.ensure_kv_host_for(pc, /*fatal=*/false)) {
        std::fprintf(stderr, "[ncx] streamed KV: host pin failed restoring %d tokens\n", pc);
        return false;
    }
    e.kv_ensure(pc);
    const bool use_planar = e.sm120_kv_planar;
    const size_t kv_rb = use_planar ? (size_t)ATT_HD : nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t sc_rb = use_planar ? ((e.kv_type == NcKvType::FP8) ? sizeof(float) : (size_t)(ATT_HD / 32) * 2u) : 0u;
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ks_b = (size_t)p.saved_len * sc_rb;
    const size_t saved_vs_b = saved_ks_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = ncx_dsa_kv_layer_bytes(e, p.saved_len);
    const size_t copy_kc_b = (size_t)pc * kv_rb;
    const size_t copy_vc_b = copy_kc_b;
    const size_t copy_ks_b = (size_t)pc * sc_rb;
    const size_t copy_vs_b = copy_ks_b;
    const size_t copy_ikc_b = (size_t)pc * IDX_HD * 2;
    const size_t copy_ikc16_b = e.sm120_idx_on ? copy_ikc_b : 0u;
    struct RestoreHostCopy {
        const uint8_t* src;
        uint8_t* kc;
        uint8_t* vc;
        uint8_t* ikc;
    };
    std::vector<RestoreHostCopy> rhost_copies;
    size_t h2d_bytes = 0;
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        auto& dsa = l.dsa.cache(slot);
        const uint8_t* b = p.dsa_kv.data() + off;
        if (e.kv_stream_on && l.dsa.kv_stream.h_kc) {
            rhost_copies.push_back(RestoreHostCopy{b, static_cast<uint8_t*>(l.dsa.kv_stream.h_kc),
                                                   static_cast<uint8_t*>(l.dsa.kv_stream.h_vc),
                                                   static_cast<uint8_t*>(l.dsa.kv_stream.h_ikc)});
        } else if (stg) {
            stg->copy_h2d(dsa.kc, b, copy_kc_b, e.st);
            stg->copy_h2d(dsa.vc, b + saved_kc_b, copy_vc_b, e.st);
            stg->copy_h2d(dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, e.st);
        } else {
            CK(cudaMemcpyAsync(dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        }
        size_t xoff = saved_kc_b + saved_vc_b + saved_ikc_b;
        if (use_planar && dsa.ks && dsa.vs) {
            CK(cudaMemcpyAsync(dsa.ks, b + xoff, copy_ks_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(dsa.vs, b + xoff + saved_ks_b, copy_vs_b, cudaMemcpyHostToDevice, e.st));
            h2d_bytes += copy_ks_b + copy_vs_b;
            xoff += saved_ks_b + saved_vs_b;
        }
        if (copy_ikc16_b > 0 && dsa.ikc_f16) {
            CK(cudaMemcpyAsync(dsa.ikc_f16, b + xoff, copy_ikc16_b, cudaMemcpyHostToDevice, e.st));
            h2d_bytes += copy_ikc16_b;
        }
        if (e.kv_stream_on && l.dsa.kv_stream.d_res_kc) {
            const int rpc = std::min(pc, l.dsa.kv_stream.res_cells);
            const size_t rkc_b = (size_t)rpc * kv_rb;
            const size_t rikc_b = (size_t)std::min(pc, l.dsa.kv_stream.idx_cells) * IDX_HD * 2;
            CK(cudaMemcpyAsync(l.dsa.kv_stream.d_res_kc, b, rkc_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(l.dsa.kv_stream.d_res_vc, b + saved_kc_b, rkc_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(l.dsa.kv_stream.d_res_ikc, b + saved_kc_b + saved_vc_b, rikc_b, cudaMemcpyHostToDevice, e.st));
            l.dsa.kv_stream.prefix_written = rpc;
            h2d_bytes += 2 * rkc_b + rikc_b;
        }
        h2d_bytes += copy_kc_b + copy_vc_b + copy_ikc_b;
        off += saved_lb;
    }
    if (!rhost_copies.empty()) {
        const size_t total_rc = rhost_copies.size() * (copy_kc_b + copy_vc_b + copy_ikc_b);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const size_t nth = (total_rc >= (8u << 20)) ? std::min<size_t>(rhost_copies.size(), (size_t)std::min<unsigned>(8u, hw)) : 1u;
        auto do_rcopy = [&](size_t i) {
            const RestoreHostCopy& c = rhost_copies[i];
            std::memcpy(c.kc, c.src, copy_kc_b);
            std::memcpy(c.vc, c.src + saved_kc_b, copy_vc_b);
            std::memcpy(c.ikc, c.src + saved_kc_b + saved_vc_b, copy_ikc_b);
        };
        if (nth <= 1) {
            for (size_t i = 0; i < rhost_copies.size(); ++i) do_rcopy(i);
        } else {
            std::atomic<size_t> next_i{0};
            std::vector<std::thread> th;
            th.reserve(nth);
            for (size_t t = 0; t < nth; ++t) {
                th.emplace_back([&]() {
                    for (;;) {
                        const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (i >= rhost_copies.size()) break;
                        do_rcopy(i);
                    }
                });
            }
            for (auto& t : th) t.join();
        }
    }
    if (reset_engine && e.mtp.loaded && ck.mtp_ok && ck.hprev.size() == (size_t)H && p.mtp_w == e.mtp.W_mtp &&
        !p.mtp_ring.empty() && p.mtp_ring.size() == ncx_mtp_ring_bytes(e)) {
        mtp_restored = true;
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
    ncx_ckpt_restore(e, ck, mtp_restored, slot);
    if (!reset_engine) e.pos = saved_pos;
    h2d_bytes += ck.blob.size() + (mtp_restored ? ck.hprev.size() * 2 : 0);
    h2d_bytes_out = h2d_bytes;
    return true;
}

// Tekken reserves ids < 1000 for control tokens, but only the named ones in
// tokenizer-serve/vocab.json are ever legitimate output. The rest are unnamed
// <SPECIAL_n> placeholders: sampling them self-reinforces into garbage, so they
// are never samplable (sampled or greedy). Allowlist = named ids from vocab.json.
static bool ncx_forbidden_special(int id) {
    if (id < 0 || id >= 1000) return false;
    switch (id) {
        case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8:
        case 9: case 10: case 11: case 12: case 13: case 14: case 15: case 16:
        case 17: case 18: case 19: case 24: case 25: case 32: case 33: case 34:
        case 35: case 36: case 37:
            return false;
        default:
            return true;
    }
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int id) -> float {
        if (ncx_forbidden_special(id)) return -1e30f;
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
    {  // Drop unnamed <SPECIAL_n> placeholders before any sampling math.
        int w = 0;
        for (int r = 0; r < cnt; ++r) if (!ncx_forbidden_special(cands[r].id)) cands[w++] = cands[r];
        cnt = w;
        if (cnt == 0) return -1;  // every surviving candidate was a placeholder: caller must fall back to the full row
    }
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
            int picked = ncx_sample_cands(h_cands, cnt, temp, top_p, min_p, top_k, rng);
            if (picked >= 0) return picked;
            // All surviving candidates were placeholders: fall through to the
            // full-row host sampler below (it masks forbidden ids itself).
        }
    }
    CK(cudaMemcpy(row.data(), d_row_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    return ncx_sample(row, temp, top_p, min_p, top_k, rng);
}

static int ncx_sample_gpu(Engine& e, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return ncx_sample_gpu_ptr(e, e.d_logits, row, temp, top_p, min_p, top_k, rng);
}

// P20: Single-sync multi-row batched GPU logit filter for sampled speculative verify windows (R <= 8).
// Copies cnt[0..R-1] + first FAST_CAND=256 candidates per row (~16 KiB total; WIDE_CAND with top_p) before ONE cudaStreamSynchronize.
// Any rare row with more surviving candidates falls back cleanly to exact ncx_sample_gpu_ptr (100% lossless bit-exact).
struct NcxBatchSampler {
    static constexpr int MAX_ROWS = 8;
    static constexpr int FAST_CAND = 256;
    static constexpr int WIDE_CAND = 2048;  // with top_p
    float* d_max = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* h_cnt = nullptr;
    ncx::LogitCand* d_cands = nullptr;
    ncx::LogitCand* h_cands = nullptr;
    uint32_t* d_hists = nullptr;
    float* d_cuts = nullptr;
    bool init_done = false, init_ok = false;
    int prepared_rows = 0;
    int cap = FAST_CAND;  // candidates per prepared row

    bool ensure() {
        if (init_done) return init_ok;
        init_done = true;
        if (cudaMalloc((void**)&d_max, MAX_ROWS * sizeof(float)) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_ROWS * WIDE_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_ROWS * WIDE_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hists, (size_t)MAX_ROWS * 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cuts, MAX_ROWS * sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
            if (d_max) { (void)cudaFree(d_max); d_max = nullptr; }
            if (d_cnt) { (void)cudaFree(d_cnt); d_cnt = nullptr; }
            if (h_cnt) { (void)cudaFreeHost(h_cnt); h_cnt = nullptr; }
            if (d_cands) { (void)cudaFree(d_cands); d_cands = nullptr; }
            if (h_cands) { (void)cudaFreeHost(h_cands); h_cands = nullptr; }
            if (d_hists) { (void)cudaFree(d_hists); d_hists = nullptr; }
            if (d_cuts) { (void)cudaFree(d_cuts); d_cuts = nullptr; }
        }
        return init_ok;
    }

    void prepare(Engine& e, int n_rows, float temp, float top_p, float min_p, int top_k) {
        static const bool batch_on = (!std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0) &&
                                     (!std::getenv("NCX_BATCH_SAMPLE") || std::atoi(std::getenv("NCX_BATCH_SAMPLE")) != 0);
        prepared_rows = 0;
        // top_p keeps 16 nats of candidates, often tens of thousands, and ncx_sample_cands reads the best 512: cut near the best 1024 (some may be placeholders)
        const bool wide = top_k <= 0 && !(top_p >= 1.0f && min_p > 0.f);
        if (!batch_on || n_rows < (wide ? 1 : 2) || n_rows > MAX_ROWS || !ensure()) return;
        cap = wide ? WIDE_CAND : FAST_CAND;
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        ncx::launch_filter_logits_batch(e.d_logits, n_rows, VOCAB, offset, d_max, d_cnt, d_cands, cap, e.st,
                                        wide ? 1024 : top_k, d_hists, d_cuts);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, (size_t)n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)n_rows * cap * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        prepared_rows = n_rows;
    }

    int sample_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        if (r >= 0 && r < prepared_rows) {
            const int cnt = (int)h_cnt[r];
            h_cnt[r] = -1;  // consume once; never allow stale reuse across cycles
            if (cnt > 0 && cnt <= cap) {
                int picked = ncx_sample_cands(h_cands + (size_t)r * cap, cnt, temp, top_p, min_p, top_k, rng);
                if (picked >= 0) return picked;
                // All surviving candidates were placeholders: fall back to the
                // single-row path, which re-filters the full row.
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

#include "ncx_batch.inc"

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024,
                         bool conv_reserve = false) {
    tmax = ncx::clamp_prefill_tmax(tmax, e.Tmax);
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
        std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{};
        std::atomic<uint64_t> yield_for[NCX_MAX_SLOTS]{};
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
            const bool yield = ln.rfind("BYIELD ", 0) == 0;
            if (yield || ln.rfind("BSTOP ", 0) == 0) {
                int i = -1;
                if (!(std::istringstream(ln.substr(yield ? 7 : 6)) >> i) || i < 0 || i >= NCX_MAX_SLOTS) continue;
                if (yield) { q.yield_for[i].store(nq); continue; }
                q.cancel[i].store(nq);
                // Also wake the owner for a parked read, which has no decode step to observe cancellation.
            }
            if (ln.rfind("GEN ", 0) == 0 || ln.rfind("BGEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        q.stop_for.store(UINT64_MAX);  // stdin closed during an active read or decode
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    const bool batching = e.batch_slots > 1;
    const bool slot_cache = prefix_cache;
    if (batching) prefix_cache = false;  // per-slot prefixes replace the single-stream checkpoints
    const bool conv_on = slot_cache && conv_cache_mib > 0;
    struct ParkArenaGuard {
        ~ParkArenaGuard() {
            if (g_park_arena.base) {
                (void)cudaFreeHost(g_park_arena.base);
                g_park_arena.base = nullptr;
                g_park_arena.size = 0;
                g_park_arena.used.clear();
            }
        }
    } park_arena_guard;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
        if (conv_reserve) {
            // 3/4 of the cache is reserved for the K/V, the rest is left to the checkpoints (~28 MiB each, still on the
            // heap): that is their share at 16K-60K tokens.
            const size_t want = (size_t)conv_cache_mib * 1048576ull / 4 * 3;
            const double ta = now_s();
            void* mem = nullptr;
            if (cudaHostAlloc(&mem, want, cudaHostAllocDefault) == cudaSuccess && mem) {
                g_park_arena.base = static_cast<uint8_t*>(mem);
                g_park_arena.size = want;
                std::fprintf(stderr, "[ncx] conv-cache: %zu MiB of pinned RAM reserved in %.1f s\n", want >> 20, now_s() - ta);
            } else {
                (void)cudaGetLastError();
                std::fprintf(stderr, "[ncx] conv-cache: could not reserve %zu MiB of pinned RAM, allocating on demand\n", want >> 20);
            }
        }
    }
#if defined(STRATA_USE_HIP)
    const char* backend = "hip";
#else
    const char* backend = "cuda";
#endif
    const int expert_cache_mib = (int)((e.bytes_experts + (e.peer ? e.peer->shard_bytes(1) : 0ull) + 524288ull) / 1048576ull);
    const std::string batch_info = batching ? " byield=1 batch_slots=" + std::to_string(e.batch_slots) : "";
    const int total_experts_info = (int)e.pack.experts.size();
    // Without --vram-elastic the INFO fields keep their pre-#533 values; with it, report the live hot slots and mapped pool.
    const int vram_experts_info = e.vram_elastic ? (e.tier.full ? total_experts_info : std::min(total_experts_info, e.tier.nhot_active))
                                                 : (e.tier.full ? total_experts_info : e.tier.nslots);
    const int cache_mib_info = e.vram_elastic ? (int)(e.pool_arena.mapped_bytes() >> 20) : expert_cache_mib;
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=%s gpus=%d blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d vram_elastic=%d%s\n",
                backend, e.peer ? 2 : 1, VOCAB, tmax, vram_experts_info, total_experts_info, e.vram_elastic ? vram_experts_info : (e.tier.full ? total_experts_info : e.tier.nslots),
                total_experts_info, cache_mib_info, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, slot_cache ? 1 : 0,
                conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0, e.vram_elastic ? 1 : 0, batch_info.c_str());
    std::printf("READY %d stop hold%s", e.max_ctx, batching ? " holdb" : "");
#if !defined(STRATA_USE_HIP)
    std::printf(" head_loras=%zu", e.head_loras.size());
#endif
    std::printf("\n");
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    std::vector<NcxImgSig> live_imgs;  // complete images represented in live KV
    int live_prompt_len = 0;  // prompt length of the live conversation's most recent turn (#10551)
    uint64_t clock = 0;
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    const size_t batch_ckpt_bytes = conv_on ? ncx_expected_ckpt_bytes(e) : 0ull;
    std::vector<std::shared_ptr<NcxParkedConv>> parked;
    NcxStagingBuf park_staging;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0, next_park_id = 0, active_restore_id = 0;
    // Bounded host-RAM LRU cache of encoded image embeddings keyed by (file_hash, file_bytes) so retries / multi-turn
    // re-sends after a client timeout or context compaction do not re-encode on CPU from scratch (#11394).
    struct NcxImgEmbEntry {
        uint64_t hash = 0, bytes = 0, used = 0;
        int n_tokens = 0;
        std::vector<uint16_t> emb;
    };
    std::vector<NcxImgEmbEntry> img_emb_cache;
    size_t img_emb_cache_bytes = 0;
    uint64_t img_emb_clock = 0;
    constexpr size_t IMG_EMB_CACHE_MAX_BYTES = 128ull << 20;
    constexpr size_t IMG_EMB_CACHE_MAX_ITEMS = 16;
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
    auto park_conv = [&](int slot, const std::vector<int>& toks, int len_i, const std::vector<NcxImgSig>& cur_imgs,
                         std::vector<NcxCkpt>& slot_cks, int prompt_len_hint, uint64_t protect_id, bool consume_cks = false) {
        if (!conv_on || len_i < conv_min_tokens || toks.size() < (size_t)len_i) return;
        const size_t len = (size_t)len_i;
        for (auto& pp : parked) {
            if (pp->toks.size() == len && ncx_lcp(pp->toks, toks, len) == len &&
                pp->imgs.size() == cur_imgs.size() && ncx_imgs_match_live(pp->imgs, cur_imgs)) {
                pp->used = ++park_clock;
                return;
            }
        }
        // Drop any superseded snapshot of the same conversation (strict prefix of full toks OR strict prefix of its prompt_len
        // when the prior turn ended with a thinking block that follow-up turns stripped, #10551; never evict pinned entries).
        for (size_t i = 0; i < parked.size();) {
            const uint64_t pid = parked[i]->id;
            const bool strict_full = parked[i]->toks.size() < len &&
                                     ncx_lcp(parked[i]->toks, toks, parked[i]->toks.size()) == parked[i]->toks.size();
            const size_t plen = (parked[i]->prompt_len > 0) ? (size_t)parked[i]->prompt_len : 0;
            const bool strict_prompt = plen > 0 && plen < len && plen <= parked[i]->toks.size() &&
                                       ncx_lcp(parked[i]->toks, toks, plen) == plen;
            if (pid != protect_id && pid != active_restore_id && (strict_full || strict_prompt) &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs) && parked[i]->imgs.size() == cur_imgs.size()) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = ncx_park_need_bytes(e, len_i, toks, cur_imgs, slot_cks);
        size_t n_dsa = 0;
        for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
        const size_t kv_need = n_dsa * ncx_dsa_kv_layer_bytes(e, len_i);
        if (need > conv_cache_bytes || (g_park_arena.on() && kv_need > g_park_arena.size)) return;
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes || !g_park_arena.fits(kv_need)) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                const uint64_t pid = parked[i]->id;
                if (pid == protect_id || pid == active_restore_id) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        if (!g_park_arena.fits(kv_need)) return;
        const double tp0 = now_s();
        std::shared_ptr<NcxParkedConv> p = std::make_shared<NcxParkedConv>();
        if (!ncx_park_save(e, *p, toks, cur_imgs, slot_cks, consume_cks, len_i, slot, g_park_arena.on() ? nullptr : &park_staging)) return;
        p->id = ++next_park_id;
        p->prompt_len = (prompt_len_hint > 0 && (size_t)prompt_len_hint <= len) ? prompt_len_hint : len_i;
        p->used = ++park_clock;
        const size_t pb = p->total_bytes();
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        std::fprintf(stderr, "[ncx] conv-cache: parked %d tokens (slot %d, %zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                     len_i, slot, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                     parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    auto park_live = [&](const NcxParkedConv* protect = nullptr, bool consume_cks = false) {
        if (!prefix_cache || !conv_on || e.pos < conv_min_tokens || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> cur_imgs;
        if (!imgs_at_pos((size_t)e.pos, cur_imgs)) return;
        park_conv(0, live, e.pos, cur_imgs, cks, live_prompt_len, protect ? protect->id : 0, consume_cks);
    };
    auto add_ckpt = [&](bool mtp_has_prev = true) {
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
        ncx_ckpt_save(e, c, 0, mtp_has_prev);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    NcxBatch batch(e, row, q.cancel, q.yield_for);
    if (batching && conv_on) {
        batch.conv_find = [&](const std::vector<int>& ids) -> NcxBatch::ConvMatch {
            NcxBatch::ConvMatch best_m;
            for (const auto& pp : parked) {
                if (!pp->imgs.empty()) continue;
                for (const auto& c : pp->ckpts) {
                    const size_t pc = c.toks.size();
                    if (pc >= ids.size() || c.blob.size() != batch_ckpt_bytes) continue;
                    if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                    if ((int)pc > best_m.reused) best_m = {pp->id, (int)pc};
                }
            }
            return best_m;
        };
        batch.conv_park = [&](int slot, const std::vector<int>& prefix, const NcxCkpt& turn, int prompt_len_hint, uint64_t protect_id) {
            std::vector<NcxCkpt> slot_cks;
            if (!turn.toks.empty() && turn.toks.size() >= 16 && turn.toks.size() <= prefix.size() &&
                turn.blob.size() == batch_ckpt_bytes && ncx_lcp(turn.toks, prefix, turn.toks.size()) == turn.toks.size()) {
                slot_cks.push_back(turn);
            }
            park_conv(slot, prefix, (int)prefix.size(), {}, slot_cks, prompt_len_hint, protect_id);
        };
        batch.conv_restore = [&](int slot, uint64_t match_id, int reused) -> int {
            std::shared_ptr<NcxParkedConv> target;
            const NcxCkpt* ck = nullptr;
            for (const auto& pp : parked) {
                if (pp->id != match_id || !pp->imgs.empty()) continue;
                for (const auto& c : pp->ckpts) {
                    if (c.toks.size() == (size_t)reused && c.blob.size() == batch_ckpt_bytes) {
                        target = pp;
                        ck = &c;
                        break;
                    }
                }
                if (target) break;
            }
            if (!target || !ck) return 0;
            target->used = ++park_clock;
            struct PinGuard {
                uint64_t& slot_id;
                uint64_t prev;
                ~PinGuard() { slot_id = prev; }
            } pin{active_restore_id, active_restore_id};
            active_restore_id = match_id;
            const double tr0 = now_s();
            size_t h2d_bytes = 0;
            bool mtp_restored = false;
            if (!ncx_park_restore(e, *target, *ck, h2d_bytes, mtp_restored, slot, false, g_park_arena.on() ? nullptr : &park_staging))
                return -1;
            std::fprintf(stderr, "[ncx] conv-cache: restored %d tokens (slot %d, %.1f MiB H2D) in %.1f ms\n",
                         reused, slot, h2d_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
            return 1;
        };
    }
    if (std::getenv("NCX_PP_CHUNK")) batch.borrow_limit = std::max(0, e.pp_max);
    if (const char* steps = std::getenv("NCX_BATCH_BURST")) {
        if (!std::strcmp(steps, "2") || !std::strcmp(steps, "4")) batch.decode_steps = steps[0] - '0';
    }
    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            if (q.cmds.empty() && !q.eof && batch.running) {
                lk.unlock();
                batch.step();
                continue;
            }
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            // #533: VRAM [reserve_mib [device]] - keep reserve_mib MiB free on the card (no number: grow the full pool back).
            long long reserve = -1;
            int dev = -1;
            bool bad = false;
            std::istringstream viss(line.substr(4));
            std::string tok_s;
            int ntok = 0;
            while (viss >> tok_s) {
                ++ntok;
                if (tok_s.empty() || tok_s[0] == '-') { bad = true; break; }
                if (ntok == 1) {
                    char* endp = nullptr;
                    reserve = std::strtoll(tok_s.c_str(), &endp, 10);
                    if (!endp || *endp != '\0') { bad = true; break; }
                } else if (ntok == 2) {
                    char* endp = nullptr;
                    dev = (int)std::strtol(tok_s.c_str(), &endp, 10);
                    if (!endp || *endp != '\0') { bad = true; break; }
                } else { bad = true; break; }
            }
            if (bad) { std::printf("ERR invalid VRAM command\n"); std::fflush(stdout); continue; }
            if (ntok == 0) { reserve = -1; dev = 0; }
            if (ntok == 1) dev = 0;
            long long out_r = 0, out_free = 0, out_mapped = 0;
            std::string verr;
            if (!e.vram_resize(reserve, dev, &out_r, &out_free, &out_mapped, verr)) {
                std::printf("ERR %s\n", verr.c_str());
                std::fflush(stdout);
                continue;
            }
            std::printf("VRAM reserve_mib=%lld expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld expert_cache_full_mib=%lld "
                        "vram_free_mib=%lld prompt_chunk=%d cards=0:%lld:%lld device=0 vram_free_on_device_mib=%lld\n",
                        out_r, (int)e.tier.nhot_active, (int)e.tier.nhot, out_mapped,
                        (long long)(e.pool_arena.reserved_bytes() >> 20), out_free, (int)e.Tmax, out_mapped, out_free, out_free);
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            int i = -1;
            if (std::istringstream(line.substr(6)) >> i && i >= 0 && i < e.batch_slots && batch.slots[i].parked)
                batch.discard(i);
            continue;
        }
        const bool bgen = line.rfind("BGEN ", 0) == 0;
        if (!bgen && line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(bgen ? 5 : 4));
        int slot = -1;
        if (bgen && (!batching || !(iss >> slot) || slot < 0 || slot >= e.batch_slots || batch.slots[slot].active)) {
            std::printf("ERR BGEN: invalid or busy slot\n"); std::fflush(stdout); continue;
        }
        if (!bgen && batch.running) {
            std::printf("ERR batch slots are active\n"); std::fflush(stdout); continue;
        }
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        long long req_pin = 0;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        int hold_n = -1, hold_id = -1;
        uint64_t seed = 0;
        bool has_seed = false;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        bool bad_lora = false;
#if !defined(STRATA_USE_HIP)
        e.head_choice = {};
        bool seen_lora = false;
#endif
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
            else if (k == "head_lora") {
#if defined(STRATA_USE_HIP)
                bad_lora = true;
#else
                if (seen_lora || !e.head_loras.select(v, e.head_choice)) bad_lora = true;
                seen_lora = true;
#endif
            }
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
            else if (k == "hold") parse_hold(v, hold_n, hold_id);
            else if (k == "pin") req_pin = std::atoll(v.c_str());  // strata_prefix: a checkpoint after the first N prompt tokens
        }
        if (bad_lora) { std::printf("ERR invalid_lora\n"); std::fflush(stdout); continue; }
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
        if (bgen) {
            if (!image_paths.empty()) { std::printf("ERR images require exclusive GEN\n"); std::fflush(stdout); continue; }
            e.img_active = false;
            batch.admit(slot, gen_no, q.stop_for, ids, max_new, temp, top_p, min_p, top_k, rng,
                        strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0), slot_cache);
            continue;
        }
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        const uint64_t cs_l0 = e.tier.cpu_short_layers, cs_e0 = e.tier.cpu_short_experts, cs_p0 = e.tier.cpu_short_pairs;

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
        const size_t ckpt_bytes = prefix_cache ? ncx_expected_ckpt_bytes(e) : 0;
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size() || c.blob.size() != ckpt_bytes) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    for (auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size() || c.blob.size() != ckpt_bytes) continue;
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
            bool cancelled_img = false;
            {
                Engine::VisionElasticScope vscope(e, *vis);
                for (size_t k = img_skip; k < image_paths.size(); ++k) {
                    if (stop_req()) { cancelled_img = true; break; }
                    // Check in-engine encoded embedding cache first (#11394)
                    bool cache_hit = false;
                    if (req_img_h[k] != 0 && req_img_b[k] != 0) {
                        for (auto& ce : img_emb_cache) {
                            if (ce.hash == req_img_h[k] && ce.bytes == req_img_b[k]) {
                                ce.used = ++img_emb_clock;
                                total_new += (size_t)ce.n_tokens;
                                all.insert(all.end(), ce.emb.begin(), ce.emb.end());
                                new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], ce.n_tokens});
                                cache_hit = true;
                                break;
                            }
                        }
                    }
                    if (cache_hit) continue;
                    std::vector<float> chw;
                    int ih = 0, iw = 0, gh = 0, gw = 0;
                    std::string verr;
                    std::vector<uint16_t> emb;
                    try {
                        if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw)) {
                            std::printf("ERR image_failed cannot_load_image\n");
                            bad = true;
                            break;
                        }
                        if (!e.encode_image_elastic(*vis, chw.data(), ih, iw, emb, gh, gw, verr, stop_req, &vscope)) {
                            (void)cudaGetLastError();  // Issue #11586: clear sticky CUDA/HIP error
                            if (verr == "cancelled" || stop_req()) {
                                cancelled_img = true;
                                break;
                            }
                            std::printf("ERR image_failed %s\n", verr.c_str());
                            bad = true;
                            break;
                        }
                    } catch (const std::bad_alloc&) {
                        (void)cudaGetLastError();
                        std::printf("ERR image_failed out_of_memory\n");
                        bad = true;
                        break;
                    } catch (const std::exception& ex) {
                        (void)cudaGetLastError();
                        std::printf("ERR image_failed %s\n", ex.what());
                        bad = true;
                        break;
                    }
                    const int nt = gh * gw;
                    total_new += (size_t)nt;
                    all.insert(all.end(), emb.begin(), emb.end());
                    new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], nt});
                    // Insert into LRU image embedding cache if valid file signature and within budget
                    const size_t eb = emb.size() * sizeof(uint16_t);
                    if (req_img_h[k] != 0 && req_img_b[k] != 0 && eb <= IMG_EMB_CACHE_MAX_BYTES) {
                        while (img_emb_cache.size() >= IMG_EMB_CACHE_MAX_ITEMS || img_emb_cache_bytes + eb > IMG_EMB_CACHE_MAX_BYTES) {
                            size_t vic = 0;
                            for (size_t ci = 1; ci < img_emb_cache.size(); ++ci)
                                if (img_emb_cache[ci].used < img_emb_cache[vic].used) vic = ci;
                            img_emb_cache_bytes -= img_emb_cache[vic].emb.size() * sizeof(uint16_t);
                            img_emb_cache.erase(img_emb_cache.begin() + (long)vic);
                        }
                        img_emb_cache.push_back(NcxImgEmbEntry{req_img_h[k], req_img_b[k], ++img_emb_clock, nt, std::move(emb)});
                        img_emb_cache_bytes += eb;
                    }
                }
                vscope.release();
            }
            if (cancelled_img) {
                (void)cudaGetLastError();
                std::printf("DONE 0 0 0 0 0 0 stopped\n");
                std::fflush(stdout);
                continue;
            }
            if (bad) { (void)cudaGetLastError(); std::fflush(stdout); continue; }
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
        // Exclusive GEN owns slot zero only after all image checks succeed.
        if (batching) {
            batch.park_slot(0);
            batch.discard(0);
        }
        const double t0 = now_s();
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_new_img_tokens;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (use_parked) {
            best_parked->used = ++park_clock;
            park_live(best_parked, /*consume_cks=*/true);
            bool mtp_restored = false;
            const double tr0 = now_s();
            size_t h2d_bytes = 0;
            if (!ncx_park_restore(e, *best_parked, *best_parked_ckpt, h2d_bytes, mtp_restored, 0, true, g_park_arena.on() ? nullptr : &park_staging)) {
                e.reset();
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
            if (mtp_restored) {
                have_prev = true;
            } else if (mtp_live) {
                // Re-seed the rolling MTP ring at `reused` so text turns resuming from a post-photo checkpoint recover DMTP-5 (#12045).
                e.mtp.reset_ring(reused);
                have_prev = false;
            }
            live = best_parked_ckpt->toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.blob.size() == ckpt_bytes && c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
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
            std::printf("RESUME %d\n", reused);
        } else if (best) {
            if (conv_on && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live();
            ncx_ckpt_restore(e, *best, mtp_live, 0, (int)ids.size());
            reused = (int)best->toks.size();
            if (best->mtp_ok && best->hprev.size() == (size_t)H) {
                have_prev = true;
            } else if (mtp_live) {
                // Re-seed the rolling MTP ring at `reused` so text turns resuming from a post-photo checkpoint recover DMTP-5 (#12045).
                e.mtp.reset_ring(reused);
                have_prev = false;
            }
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live(nullptr, /*consume_cks=*/true);
            e.reset();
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
        // P08: check elastic/streamed KV capacity upfront and return ERR context_memory instead of exiting the engine process.
        if ((e.kv_elastic && !e.ensure_kv_for(n)) || (e.kv_stream_on && !e.ensure_kv_host_for(n, /*fatal=*/false))) {
            e.reset();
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
        int pre_tail = prefix_cache && !has_new_img_tokens
            ? ncx::prefill_thinking_boundary(ids.data(), n, reused) : -1;
        if (prefix_cache && !has_new_img_tokens && req_pin >= 16 && req_pin > reused && req_pin < n)
            pre_tail = (int)req_pin;  // #12268: one extra cut per prompt: the client's comes first
        const int pp_main_end = (pre_tail > 0 ? pre_tail : n);
#if defined(STRATA_USE_HIP)
        static const bool serve_super_env = std::getenv("NCX_SERVE_SUPER") && std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#else
        static const bool serve_super_env = !std::getenv("NCX_SERVE_SUPER") || std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#endif
        const bool allow_super_serve = serve_super_env && (pp_main_end - o) > tmax;
        // P07/P15: pass allow_super=true ONLY when server super-batching can actually run (never waste ~1.96 GiB of hot experts on unused buffers).
        const int ppc = e.pp_begin(pp_main_end - o, tmax, allow_super_serve);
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
                    const bool want_ck = prefix_cache && (end_pos < n) && (end_pos % ncx::SERVE_CHECKPOINT_ROWS == 0 || end_pos == pre_tail);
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
                    const size_t saved_img_next = e.img_next;
                    const bool ok = e.prefill_super_chunks(ids.data() + o, rchunks, /*want_last_logits=*/false, &ckpt_blobs, layer_cb);
                    if (!ok) {
                        // Mid-round STOP: drop unpublished checkpoints and restore clean recurrent state at round start `o`.
                        e.img_next = saved_img_next;
                        if (o > 0) {
                            ncx_ckpt_restore(e, existing_start ? *existing_start : round_start_snap, mtp_live);
                        } else {
                            e.reset();
                            e.mtp.reset_ring(0);
                        }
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
                                mtp_prefill_chunk(e, ids.data(), co, Tc, n, have_prev, e.d_final_h);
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
            e.pipe_next = e.nxt && o + T < n;
            e.forward(ids.data() + o, T);
            if (mtp_live && e.fin_rows) {  // pipelined layer split: the drafter reads the previous chunk now, its final rows came back with this hand-off
                mtp_prefill_chunk(e, ids.data(), o - e.fin_rows, e.fin_rows, n, have_prev, e.d_fin);
                CK(cudaStreamSynchronize(e.st));  // the next embed_rows refills the pinned rows this one uploads
                if (!cks.empty() && cks.back().toks.size() == (size_t)o && !cks.back().mtp_ok) ncx_ckpt_save_mtp(e, cks.back(), have_prev);
            }
            if (mtp_live && !e.pipe_next) mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev, e.d_final_h);
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && (o % ncx::SERVE_CHECKPOINT_ROWS == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(mtp_live && have_prev); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        e.img_active = false;
        e.img_next = 0;
        e.pipe_next = false;
        e.split_drain();  // stopped: the next stage finishes its chunk first
        e.fin_under_way = 0;
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            if (e.pp_on) e.pp_end();
            live.resize((size_t)o);
            prune();
            if (batching) e.trim_slot(0);
            else if (e.kv_elastic) e.trim_kv_for(std::max(e.pos, (int)live.size()));
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        add_ckpt(mtp_live && have_prev);  // end of prompt
        if (max_new == 0) {
            if (e.pp_on) e.pp_end();
            if (batching) e.trim_slot(0);
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        if (!std::isfinite(temp) || temp < 0.f) temp = 0.f;
        auto pick = [&]() -> int {
            if (temp <= 0.f) {
                int r = e.argmax_row0();
                if (!ncx_forbidden_special(r)) return r;
                // Rare: argmax is an unnamed placeholder. Rescan the host row
                // and take the best allowed token instead of the GPU argmax.
                CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
                int best = r; float bv = -1e30f;
                for (int i = 0; i < VOCAB; ++i) if (!ncx_forbidden_special(i) && row[(size_t)i] > bv) { bv = row[(size_t)i]; best = i; }
                return best;
            }
            return ncx_sample_gpu(e, row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
        const double tg0 = now_s();
        if (e.prof) {
            e.pflush();
            const int pfn = std::max(1, (int)(o - reused));
            std::fprintf(stderr, "[prof] serve prefill %d tokens (per token):\n", (int)(o - reused));
            e.pprint(pfn);
            e.pacc.clear();
        }
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        unsigned long long wide_cycles = 0;
        int wide_max_t_used = 0;
        // Speculative decode: lossless Target Direct Sample Match for sampled requests when enabled by arch default or NCX_SPEC_SAMPLED=1.
        // Lossless: each verified row calls the exact same target sampler/RNG as plain decode and stops at the first mismatch.
        if (g_serve_spec && (temp <= 0.f || e.acfg.spec_sampled)) {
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
            if (e.nxt) e.nxt->cpu_experts_on = e.nxt->spec_allow_cpu_experts();  // the next stage is idle here
            if (e.tp_peer) e.tp_peer->cpu_experts_on = e.tp_peer->spec_allow_cpu_experts();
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
                const char* wide_env = std::getenv("NCX_SPEC_WIDE_T");
                const int default_wide_t = wide_env
                    ? std::max(S.cfg.max_t, std::min(Spec2::MAX_T, std::atoi(wide_env)))
                    : (e.arch.cls == ncx::ArchClass::GB10 ? S.cfg.max_t : std::min(Spec2::MAX_T, HIST_SLOTS));
                S.cfg.wide_max_t = std::max(S.cfg.max_t, std::min({default_wide_t, e.Tmax, e.max_ctx - e.pos - 1}));
                // P08: gracefully end with finish="length" if elastic KV cannot grow further during decode.
                if (e.kv_elastic) {
                    const int eff_w = S.effective_wide_t();
                    if (eff_w > S.cfg.max_t && !e.ensure_kv_for(e.pos + eff_w)) {
                        S.cfg.wide_max_t = S.cfg.max_t;
                    }
                    if (!e.ensure_kv_for(e.pos + S.cfg.max_t)) {
                        if (!e.ensure_kv_for(e.pos + 1)) { finish = "length"; break; }
                        S.cfg.max_t = 1;
                        S.cfg.wide_max_t = 1;
                    }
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
            e.split_drain();
            if (e.nxt) e.nxt->cpu_experts_on = cpu_prev;
            if (e.tp_peer) { e.tp_drain(); e.tp_peer->cpu_experts_on = cpu_prev; }
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            wide_cycles = S.st.wide_cycles;
            wide_max_t_used = S.st.wide_max_t_used;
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
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        if (e.pp_on) e.pp_end();
        if (batching) e.trim_slot(0);
        add_ckpt(mtp_live && have_prev);  // end of generation (covers the prompt and every token fed back)
        if (e.pp_on) e.pp_end();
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
        if (wide_cycles)
            std::fprintf(stderr, "[ncx] E9_WIDE_VERIFY wide_cycles=%llu max_t=%d\n", wide_cycles, wide_max_t_used);
        if (e.tier.cpu_short_layers > cs_l0)
            std::fprintf(stderr, "[ncx] SHORT_PREFILL_HYBRID layers=%llu cpu_experts=%llu cpu_pairs=%llu\n",
                         (unsigned long long)(e.tier.cpu_short_layers - cs_l0),
                         (unsigned long long)(e.tier.cpu_short_experts - cs_e0),
                         (unsigned long long)(e.tier.cpu_short_pairs - cs_p0));
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
