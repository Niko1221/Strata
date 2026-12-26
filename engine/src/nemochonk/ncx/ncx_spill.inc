// CPU-only snapshot types and disk codec, included by ncx_serve and ncx_spill_test.
struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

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

// SSD spill persistence: serialize a parked conversation to disk so it survives
// RAM budget overflow / eviction and process restarts. Keyed by FNV hash of
// toks+imgs. Format: magic, scalars, then vectors in fixed order.

struct NcxSpillLayout {
    int max_ctx, max_ckpts, mtp_width;
    size_t hidden, blob, kv_per_token, ring;
    uint64_t config;
};

static uint64_t ncx_spill_size(const NcxParkedConv& p) {
    uint64_t bytes = 104 + p.toks.size() * 4 + p.imgs.size() * 24 + p.dsa_kv.size() + p.mtp_ring.size();
    for (const auto& c : p.ckpts)
        bytes += 40 + c.toks.size() * 4 + c.blob.size() + c.imgs.size() * 24 + c.hprev.size() * 2;
    return bytes;
}

static uint64_t ncx_spill_key(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    uint64_t h = 14695981039346656037ull;
    for (int t : toks) { h ^= (uint64_t)(uint32_t)t; h *= 1099511628211ull; }
    for (const auto& im : imgs) { h ^= im.hash + im.bytes * 31ull + (uint64_t)im.n_tokens; h *= 1099511628211ull; }
    return h;
}
static bool ncx_write_vec(FILE* fp, const void* data, size_t n) {
    if (n && std::fwrite(data, 1, n, fp) != n) return false;
    return true;
}
static bool ncx_write_u64(FILE* fp, uint64_t v) { return ncx_write_vec(fp, &v, 8); }
static bool ncx_write_i64(FILE* fp, int64_t v) { return ncx_write_vec(fp, &v, 8); }
static bool ncx_write_bytes(FILE* fp, const std::vector<uint8_t>& v) {
    if (!ncx_write_u64(fp, v.size())) return false;
    return ncx_write_vec(fp, v.data(), v.size());
}
static bool ncx_spill_write(const std::string& dir, const NcxParkedConv& p, uint64_t config) {
    const std::string path = dir + "/conv-" + std::to_string(ncx_spill_key(p.toks, p.imgs)) + ".bin";
    const std::string tmp = path + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    bool ok = ncx_write_u64(fp, 0x4e43505350494c4cull); // NCSPILL magic
    ok = ok && ncx_write_u64(fp, config);
    ok = ok && ncx_write_i64(fp, p.saved_len) && ncx_write_i64(fp, p.prompt_len)
         && ncx_write_i64(fp, p.mtp_mpos) && ncx_write_i64(fp, p.mtp_mpos_lo)
         && ncx_write_i64(fp, p.mtp_ring_max) && ncx_write_i64(fp, p.mtp_w);
    ok = ok && ncx_write_u64(fp, p.toks.size()) && ncx_write_vec(fp, p.toks.data(), p.toks.size() * 4);
    ok = ok && ncx_write_u64(fp, p.imgs.size());
    for (const auto& im : p.imgs) ok = ok && ncx_write_u64(fp, im.hash) && ncx_write_u64(fp, im.bytes) && ncx_write_i64(fp, im.n_tokens);
    ok = ok && ncx_write_u64(fp, p.ckpts.size());
    for (const auto& c : p.ckpts) {
        ok = ok && ncx_write_u64(fp, c.toks.size()) && ncx_write_vec(fp, c.toks.data(), c.toks.size() * 4)
             && ncx_write_bytes(fp, c.blob) && ncx_write_u64(fp, c.imgs.size());
        for (const auto& im : c.imgs) ok = ok && ncx_write_u64(fp, im.hash) && ncx_write_u64(fp, im.bytes) && ncx_write_i64(fp, im.n_tokens);
        ok = ok && ncx_write_u64(fp, c.mtp_ok ? 1 : 0) && ncx_write_u64(fp, c.hprev.size())
             && ncx_write_vec(fp, c.hprev.data(), c.hprev.size() * 2);
    }
    ok = ok && ncx_write_bytes(fp, p.dsa_kv) && ncx_write_bytes(fp, p.mtp_ring);
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::error_code ec; std::filesystem::rename(tmp, path, ec);
    if (ec) { std::remove(tmp.c_str()); return false; }
    return true;
}
// Both files use counted arrays. Check lengths before allocation and reject short reads.
struct NcxSpillReader {
    std::ifstream in;
    uint64_t left = 0;
    explicit NcxSpillReader(const std::string& path) : in(path, std::ios::binary | std::ios::ate) {
        const auto size = in.tellg();
        if (size > 0) { left = (uint64_t)size; in.seekg(0); }
    }
    bool bytes(void* out, uint64_t n) {
        if (n > left) return false;
        left -= n;
        return !n || bool(in.read((char*)out, n));
    }
    bool word(uint64_t& n) { return bytes(&n, 8); }
    bool integer(int& n) {
        int64_t v;
        if (!bytes(&v, 8) || v < -2147483648LL || v > 2147483647) return false;
        n = (int)v;
        return true;
    }
    template<class T> bool array(std::vector<T>& v, size_t limit) {
        uint64_t n;
        if (!word(n) || n > limit || n > left / sizeof(T)) return false;
        v.resize(n);
        return bytes(v.data(), n * sizeof(T));
    }
    bool images(std::vector<NcxImgSig>& v, size_t limit) {
        uint64_t n;
        if (!word(n) || n > limit || n > left / 24) return false;
        v.resize(n);
        for (auto& im : v)
            if (!word(im.hash) || !word(im.bytes) || !integer(im.n_tokens) || im.n_tokens <= 0) return false;
        return true;
    }
};
static bool ncx_spill_load(const std::string& path, NcxParkedConv& p, const NcxSpillLayout& layout,
                           uint64_t fingerprint, uint64_t& file_bytes, bool meta) {
    NcxSpillReader r(path);
    uint64_t v;
    if (meta) {
        char magic[4];
        if (!r.bytes(magic, 4) || std::memcmp(magic, "SPM1", 4) || !r.word(v) || v != fingerprint) return false;
    } else if (r.left != file_bytes || !r.word(v) || v != 0x4e43505350494c4cull) return false;
    if (!r.word(v) || v != layout.config || !r.integer(p.saved_len) || p.saved_len <= 0 ||
        p.saved_len > layout.max_ctx || !r.integer(p.prompt_len) || p.prompt_len < 0 || p.prompt_len > p.saved_len) return false;
    if (meta) {
        if (!r.word(file_bytes)) return false;
    } else if (!r.integer(p.mtp_mpos) || !r.integer(p.mtp_mpos_lo) ||
               !r.integer(p.mtp_ring_max) || !r.integer(p.mtp_w)) return false;
    if (!r.array(p.toks, p.saved_len) || p.toks.size() != (size_t)p.saved_len ||
        !r.images(p.imgs, p.toks.size()) || !r.word(v) || !v || v > (size_t)layout.max_ckpts + 1 || v > r.left / 16) return false;
    const size_t blob = layout.blob, kv = layout.kv_per_token * p.saved_len;
    bool mtp = false;
    p.ckpts.resize(v);
    for (auto& c : p.ckpts) {
        if (!r.array(c.toks, p.saved_len) || c.toks.empty() ||
            !std::equal(c.toks.begin(), c.toks.end(), p.toks.begin())) return false;
        if (!meta && (!r.array(c.blob, blob) || c.blob.size() != blob)) return false;
        if (!r.images(c.imgs, p.imgs.size()) || !ncx_imgs_match_live(c.imgs, p.imgs)) return false;
        if (meta) continue;
        if (!r.word(v) || v > 1 || !r.array(c.hprev, layout.hidden)) return false;
        c.mtp_ok = v != 0;
        if (c.mtp_ok && c.hprev.size() != layout.hidden) return false;
        mtp |= c.mtp_ok;
    }
    if (!meta) {
        const size_t ring = mtp ? layout.ring : 0;
        if (mtp && (!ring || p.mtp_w != layout.mtp_width || p.mtp_mpos != p.saved_len - 1)) return false;
        if (!r.array(p.dsa_kv, kv) || p.dsa_kv.size() != kv ||
            !r.array(p.mtp_ring, ring) || p.mtp_ring.size() != ring) return false;
    }
    return r.left == 0;
}

// Qwen-style index: .meta holds only matching stubs (toks+imgs per ckpt) so a
// restart adopts entries without reading session files. Written after the .bin
// completes, by a temporary name and a rename.
static bool ncx_spill_meta_write(const std::string& bin_path, const NcxParkedConv& pp, uint64_t fp, uint64_t file_bytes, uint64_t cfg_fp) {
    std::string m = bin_path;
    m.replace(m.size() - 4, 4, ".meta");
    std::string t = m + ".tmp";
    FILE* fp2 = std::fopen(t.c_str(), "wb");
    if (!fp2) return false;
    bool ok = std::fwrite("SPM1", 1, 4, fp2) == 4;
    ok = ok && ncx_write_u64(fp2, fp) && ncx_write_u64(fp2, cfg_fp) && ncx_write_i64(fp2, pp.saved_len) && ncx_write_i64(fp2, pp.prompt_len)
         && ncx_write_u64(fp2, file_bytes);
    ok = ok && ncx_write_u64(fp2, pp.toks.size()) && ncx_write_vec(fp2, pp.toks.data(), pp.toks.size() * 4);
    ok = ok && ncx_write_u64(fp2, pp.imgs.size());
    for (const auto& im : pp.imgs) ok = ok && ncx_write_u64(fp2, im.hash) && ncx_write_u64(fp2, im.bytes) && ncx_write_i64(fp2, im.n_tokens);
    ok = ok && ncx_write_u64(fp2, pp.ckpts.size());
    for (const auto& c : pp.ckpts) {
        ok = ok && ncx_write_u64(fp2, c.toks.size()) && ncx_write_vec(fp2, c.toks.data(), c.toks.size() * 4);
        ok = ok && ncx_write_u64(fp2, c.imgs.size());
        for (const auto& im : c.imgs) ok = ok && ncx_write_u64(fp2, im.hash) && ncx_write_u64(fp2, im.bytes) && ncx_write_i64(fp2, im.n_tokens);
    }
    if (std::fclose(fp2) != 0 || !ok) { std::remove(t.c_str()); return false; }
    std::error_code ec; std::filesystem::rename(t, m, ec);
    if (ec) { std::remove(t.c_str()); return false; }
    return true;
}
