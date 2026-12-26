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
    uint64_t bytes = 112 + p.toks.size() * 4 + p.imgs.size() * 24 + p.dsa_kv.size() + p.mtp_ring.size();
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
// Stream a checksum over every serialized byte except the final digest.
// This detects accidental damage, including same-length changes to KV data.
struct NcxSpillWriter {
    FILE* file;
    XXH64_state_t hash{};
    explicit NcxSpillWriter(FILE* f) : file(f) { XXH64_reset(&hash, 0); }
    bool bytes(const void* data, size_t n) {
        if (!n) return true;
        XXH64_update(&hash, data, n);
        return std::fwrite(data, 1, n, file) == n;
    }
    bool word(uint64_t v) { return bytes(&v, 8); }
    bool integer(int64_t v) { return bytes(&v, 8); }
    bool vector(const std::vector<uint8_t>& v) { return word(v.size()) && bytes(v.data(), v.size()); }
    bool finish() {
        const uint64_t digest = XXH64_digest(&hash);
        return std::fwrite(&digest, 8, 1, file) == 1;
    }
};
static bool ncx_spill_write(const std::string& dir, const NcxParkedConv& p, uint64_t config) {
    const std::string path = dir + "/conv-" + std::to_string(ncx_spill_key(p.toks, p.imgs)) + ".bin";
    const std::string tmp = path + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    NcxSpillWriter w(fp);
    bool ok = w.word(0x4e435350494c4c32ull); // NCSPILL2
    ok = ok && w.word(config);
    ok = ok && w.integer(p.saved_len) && w.integer(p.prompt_len)
         && w.integer(p.mtp_mpos) && w.integer(p.mtp_mpos_lo)
         && w.integer(p.mtp_ring_max) && w.integer(p.mtp_w);
    ok = ok && w.word(p.toks.size()) && w.bytes(p.toks.data(), p.toks.size() * 4);
    ok = ok && w.word(p.imgs.size());
    for (const auto& im : p.imgs) ok = ok && w.word(im.hash) && w.word(im.bytes) && w.integer(im.n_tokens);
    ok = ok && w.word(p.ckpts.size());
    for (const auto& c : p.ckpts) {
        ok = ok && w.word(c.toks.size()) && w.bytes(c.toks.data(), c.toks.size() * 4)
             && w.vector(c.blob) && w.word(c.imgs.size());
        for (const auto& im : c.imgs) ok = ok && w.word(im.hash) && w.word(im.bytes) && w.integer(im.n_tokens);
        ok = ok && w.word(c.mtp_ok ? 1 : 0) && w.word(c.hprev.size())
             && w.bytes(c.hprev.data(), c.hprev.size() * 2);
    }
    ok = ok && w.vector(p.dsa_kv) && w.vector(p.mtp_ring) && w.finish();
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::error_code ec; std::filesystem::rename(tmp, path, ec);
    if (ec) { std::remove(tmp.c_str()); return false; }
    return true;
}
// Both files use counted arrays. Check lengths before allocation and reject short reads.
struct NcxSpillReader {
    std::ifstream in;
    XXH64_state_t hash{};
    uint64_t left = 0;
    explicit NcxSpillReader(const std::string& path) : in(path, std::ios::binary | std::ios::ate) {
        const auto size = in.tellg();
        XXH64_reset(&hash, 0);
        if (size >= 8) { left = (uint64_t)size - 8; in.seekg(0); }
    }
    bool bytes(void* out, uint64_t n) {
        if (n > left) return false;
        left -= n;
        if (!n) return true;
        if (!in.read((char*)out, n)) return false;
        XXH64_update(&hash, out, n);
        return true;
    }
    bool finish() {
        uint64_t stored;
        return left == 0 && in.read((char*)&stored, 8) && stored == XXH64_digest(&hash);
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
        if (!r.bytes(magic, 4) || std::memcmp(magic, "SPM2", 4) || !r.word(v) || v != fingerprint) return false;
    } else if (r.left + 8 != file_bytes || !r.word(v) || v != 0x4e435350494c4c32ull) return false;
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
    return r.finish();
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
    NcxSpillWriter w(fp2);
    bool ok = w.bytes("SPM2", 4);
    ok = ok && w.word(fp) && w.word(cfg_fp) && w.integer(pp.saved_len) && w.integer(pp.prompt_len)
         && w.word(file_bytes);
    ok = ok && w.word(pp.toks.size()) && w.bytes(pp.toks.data(), pp.toks.size() * 4);
    ok = ok && w.word(pp.imgs.size());
    for (const auto& im : pp.imgs) ok = ok && w.word(im.hash) && w.word(im.bytes) && w.integer(im.n_tokens);
    ok = ok && w.word(pp.ckpts.size());
    for (const auto& c : pp.ckpts) {
        ok = ok && w.word(c.toks.size()) && w.bytes(c.toks.data(), c.toks.size() * 4);
        ok = ok && w.word(c.imgs.size());
        for (const auto& im : c.imgs) ok = ok && w.word(im.hash) && w.word(im.bytes) && w.integer(im.n_tokens);
    }
    ok = ok && w.finish();
    if (std::fclose(fp2) != 0 || !ok) { std::remove(t.c_str()); return false; }
    std::error_code ec; std::filesystem::rename(t, m, ec);
    if (ec) { std::remove(t.c_str()); return false; }
    return true;
}
