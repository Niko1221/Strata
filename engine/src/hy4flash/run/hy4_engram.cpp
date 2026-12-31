// hy4_engram.cpp - see hy4_engram.h
#include "hy4_engram.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

#include "hy4_json.h"
#include "strata/artifact/strata_reader.hpp"
#include "strata/platform/cgroup_mem.hpp"

#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace hy4 {
namespace {

using Clock = std::chrono::steady_clock;
inline uint64_t ns_since(Clock::time_point t) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

constexpr uint64_t EMPTY64 = ~0ULL;
constexpr uint32_t EMPTY32 = 0xFFFFFFFFu;

template <class F>
void parallel_for_chunks(size_t n, int nt, F&& f) {  // f(tid, begin, end)
    if (nt <= 1 || n < 4096) { f(0, (size_t)0, n); return; }
    std::vector<std::thread> th;
    size_t per = (n + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        size_t b = (size_t)t * per, e = std::min(n, b + per);
        if (b >= e) break;
        th.emplace_back([&, t, b, e] { f(t, b, e); });
    }
    for (auto& x : th) x.join();
}

// Persistent helper threads for small page-read batches (a decode step reads ~50 random pages, ~4 times per second per token: spawning threads for them cost more than the reads).
// run(n, fn): fn() runs on n-1 pool threads and on the caller; returns when all are done. Never destroyed (the threads die with the process).
struct HelperPool {
    std::mutex m;
    std::condition_variable cv, done;
    std::vector<std::thread> th;
    std::function<void()> job;
    int claim = 0, remaining = 0;
    void loop() {
        for (;;) {
            std::function<void()> j;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return claim > 0; });
                --claim;
                j = job;
            }
            j();
            std::lock_guard<std::mutex> lk(m);
            if (--remaining == 0) done.notify_all();
        }
    }
    void run(int n, const std::function<void()>& fn) {
        if (n <= 1) { fn(); return; }
        std::lock_guard<std::mutex> serial(run_mu);
        {
            std::lock_guard<std::mutex> lk(m);
            while ((int)th.size() < n - 1) { th.emplace_back([this] { loop(); }); th.back().detach(); }
            job = fn;
            claim = remaining = n - 1;
        }
        cv.notify_all();
        fn();
        std::unique_lock<std::mutex> lk(m);
        done.wait(lk, [&] { return remaining == 0; });
    }
    std::mutex run_mu;
};
HelperPool& helper_pool() {
    static HelperPool* p = new HelperPool();
    return *p;
}

}  // namespace

// ---------------------------------------------------------------- meta
bool load_engram_meta_json(const std::string& manifest_json, EngramMeta& m, std::string& err) {
    try {
        JVal root = json_parse(manifest_json);
        const JVal* e = root.get("engram_meta");
        if (!e) e = &root;
        m = EngramMeta();
        const JVal& lay = e->at("ple_layers");
        m.n_mod = (int)lay.size();
        if (m.n_mod != ENGRAM_MODULES) { err = "engram_meta: expected 4 modules"; return false; }
        for (size_t i = 0; i < lay.size(); ++i) m.layers.push_back((int)lay[i].i());
        m.n_gram = (int)e->at("ple_ngram_size").i();
        m.n_head = (int)e->at("ple_heads_per_ngram").i();
        if (m.n_gram != 3 || m.n_head * 2 != ENGRAM_COLS) { err = "engram_meta: unexpected n-gram geometry"; return false; }
        m.pad_id = e->at("engram_pad_id").i();
        const JVal& tm = e->at("engram_token_map");
        m.token_map.resize(tm.size());
        for (size_t i = 0; i < tm.size(); ++i) m.token_map[i] = (int32_t)tm[i].i();
        if (m.pad_id < 0 || (size_t)m.pad_id >= m.token_map.size()) { err = "engram_meta: pad id out of range"; return false; }
        m.pad_cid = m.token_map[(size_t)m.pad_id];
        const JVal& mu = e->at("ple_layer_multipliers");
        const JVal& pr = e->at("ple_head_vocab_sizes");
        const JVal& of = e->at("ple_head_offsets");
        if (mu.size() != 12 || pr.size() != 64 || of.size() != 64) { err = "engram_meta: bad array sizes"; return false; }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 3; ++b) m.mult[a][b] = (uint64_t)mu[a * 3 + b].i();
            for (int h = 0; h < 16; ++h) {
                m.primes[a][h] = (uint64_t)pr[a * 16 + h].i();
                m.offsets[a][h] = of[a * 16 + h].i();
            }
        }
        m.total_rows = e->at("total_rows").i();
        m.total_pages = e->at("total_pages").i();
        for (size_t i = 0; i < e->at("module_row_counts").size(); ++i) m.module_row_counts.push_back(e->at("module_row_counts")[i].i());
        return true;
    } catch (const std::exception& ex) {
        err = std::string("engram_meta: ") + ex.what();
        return false;
    }
}

bool load_engram_meta_file(const std::string& strata_path, EngramMeta& m, std::string& err) {
    strata::artifact::StrataFileReader r;
    if (!r.open(strata_path, err)) return false;
    return load_engram_meta_json(r.manifest_json(), m, err);
}

// ---------------------------------------------------------------- cleanroom FIPS 180-4 SHA-256
namespace {
struct Sha256Ctx {
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bits = 0;
    uint8_t buf[64]{};
    size_t len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t p[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffaU,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) | ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    }

    void update(const uint8_t* data, size_t n) {
        bits += (uint64_t)n * 8u;
        if (len > 0) {
            const size_t take = std::min(64u - len, n);
            std::memcpy(buf + len, data, take);
            len += take;
            data += take;
            n -= take;
            if (len == 64) { compress(buf); len = 0; }
        }
        while (n >= 64) { compress(data); data += 64; n -= 64; }
        if (n > 0) { std::memcpy(buf, data, n); len = n; }
    }

    std::string final_hex() {
        buf[len++] = 0x80u;
        if (len > 56) {
            std::memset(buf + len, 0, 64 - len);
            compress(buf);
            len = 0;
        }
        std::memset(buf + len, 0, 56 - len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
        compress(buf);
        static constexpr char H[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) out[i * 8 + j] = H[(s[i] >> (28 - 4 * j)) & 0xFu];
        }
        return out;
    }
};

// Parse minimal GGUF Engram header to locate `per_layer_token_embd.weight` [96, total_rows] in
// F8_E4M3(43)=96 B/row, BF16(30)=192 B/row, Q8_0(8)=102 B/row, or IQ4_NL(20)=54 B/row.
bool parse_gguf_shard2_header(const std::string& path, uint64_t& data_start_out, uint64_t& total_rows_out,
                              uint64_t& file_size_out, EngramFmt& fmt_out, size_t& row_bytes_out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open GGUF Engram file: " + path; return false; }
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    file_size_out = (uint64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    file_size_out = (uint64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    auto rd = [&](void* dst, size_t n) -> bool { return std::fread(dst, 1, n, f) == n; };
    auto skip = [&](uint64_t n) -> bool {
#if defined(_WIN32)
        return _fseeki64(f, (__int64)n, SEEK_CUR) == 0;
#else
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
#endif
    };
    auto tell = [&]() -> uint64_t {
#if defined(_WIN32)
        return (uint64_t)_ftelli64(f);
#else
        return (uint64_t)ftello(f);
#endif
    };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (16ull << 20)) return false;
        s.resize((size_t)n);
        return n == 0 || rd(&s[0], (size_t)n);
    };
    auto skip_val = [&](auto& self, uint32_t vt) -> bool {
        switch (vt) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: { uint64_t n = 0; return rd(&n, 8) && skip(n); }
            case 9: {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                if (et == 8) { for (uint64_t i = 0; i < cnt; ++i) { uint64_t n = 0; if (!rd(&n, 8) || !skip(n)) return false; } return true; }
                size_t es = (et <= 1 || et == 7) ? 1 : (et <= 3 ? 2 : (et <= 6 ? 4 : 8));
                return skip(cnt * es);
            }
            default: return false;
        }
    };
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8)) {
        std::fclose(f); err = "invalid GGUF Engram header"; return false;
    }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k; uint32_t vt = 0;
        if (!rd_str(k) || !rd(&vt, 4)) { std::fclose(f); err = "truncated GGUF Engram KV"; return false; }
        if (k == "general.alignment" && vt == 4) { uint32_t a = 32; if (!rd(&a, 4)) { std::fclose(f); return false; } align = a ? a : 32; }
        else if (!skip_val(skip_val, vt)) { std::fclose(f); err = "bad GGUF Engram KV value"; return false; }
    }
    bool found = false;
    uint64_t rel_off = 0, rows = 0;
    EngramFmt ef = ENGRAM_FMT_FP8_E4M3;
    size_t rb = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name; uint32_t ndim = 0, gtype = 0; uint64_t dims[4] = {}, roff = 0;
        if (!rd_str(name) || !rd(&ndim, 4) || ndim == 0 || ndim > 4) { std::fclose(f); err = "bad GGUF Engram tensor"; return false; }
        for (uint32_t d = 0; d < ndim; ++d) if (!rd(&dims[d], 8)) { std::fclose(f); return false; }
        if (!rd(&gtype, 4) || !rd(&roff, 8)) { std::fclose(f); return false; }
        if (name == "per_layer_token_embd.weight") {
            bool shape_ok = (ndim >= 2 && dims[0] == ENGRAM_ROW_DIM);
            for (uint32_t d = 2; d < ndim; ++d) {
                if (dims[d] != 1) shape_ok = false;
            }
            if (!shape_ok) {
                std::fclose(f);
                err = "Engram per_layer_token_embd.weight must have shape [96, rows], got ndim=" + std::to_string(ndim) + " dims[0]=" + std::to_string(dims[0]);
                return false;
            }
            if (gtype == 43)      { ef = ENGRAM_FMT_FP8_E4M3; rb = ENGRAM_ROW_BYTES_FP8; }
            else if (gtype == 30) { ef = ENGRAM_FMT_BF16;     rb = ENGRAM_ROW_BYTES_BF16; }
            else if (gtype == 1)  { ef = ENGRAM_FMT_F16;      rb = ENGRAM_ROW_BYTES_F16; }
            else if (gtype == 8)  { ef = ENGRAM_FMT_Q8_0;     rb = ENGRAM_ROW_BYTES_Q8_0; }
            else if (gtype == 20) { ef = ENGRAM_FMT_IQ4_NL;   rb = ENGRAM_ROW_BYTES_IQ4_NL; }
            else {
                std::fclose(f);
                err = "Engram per_layer_token_embd.weight must be BF16(30), F16(1), F8_E4M3(43), Q8_0(8), or IQ4_NL(20), got type=" + std::to_string(gtype);
                return false;
            }
            found = true;
            rel_off = roff;
            rows = dims[1];
        }
    }
    const uint64_t ds = (tell() + align - 1u) & ~(align - 1u);
    std::fclose(f);
    if (!found) { err = "GGUF Engram file missing per_layer_token_embd.weight"; return false; }
    data_start_out = ds + rel_off;
    total_rows_out = rows;
    fmt_out = ef;
    row_bytes_out = rb;
    if (data_start_out + total_rows_out * (uint64_t)rb > file_size_out) {
        err = "GGUF Engram file truncated (data extends past EOF)";
        return false;
    }
    return true;
}
}  // namespace

size_t engram_probe_row_bytes(const std::string& path) {
    uint64_t ds = 0, nrows = 0, fsz = 0;
    EngramFmt ef = ENGRAM_FMT_STRATA_Q8;
    size_t rb = ENGRAM_ROW_BYTES;
    std::string err;
    if (parse_gguf_shard2_header(path, ds, nrows, fsz, ef, rb, err)) return rb;
    return ENGRAM_ROW_BYTES;
}

bool compute_file_sha256(const std::string& path, std::string& hex_out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open file for SHA-256 verification: " + path; return false; }
    constexpr size_t CH = 8u << 20;
    std::vector<uint8_t> buf(CH);
    Sha256Ctx ctx;
    for (;;) {
        const size_t n = std::fread(buf.data(), 1, CH, f);
        if (n > 0) ctx.update(buf.data(), n);
        if (n < CH) {
            if (std::ferror(f)) { std::fclose(f); err = "read error during SHA-256 verification: " + path; return false; }
            break;
        }
    }
    std::fclose(f);
    hex_out = ctx.final_hex();
    return true;
}

static bool compute_edge_fingerprint(const std::string& path, uint64_t& fsz_out, int64_t& mtime_out, std::string& edge_hex) {
    std::error_code ec;
    const auto fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < (192ull << 10)) return false;
    const auto ft = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    fsz_out = (uint64_t)fsz;
    mtime_out = (int64_t)ft.time_since_epoch().count();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    constexpr size_t S = 64u << 10;
    std::vector<uint8_t> buf(S);
    Sha256Ctx ctx;
    const uint64_t offs[3] = {0u, (fsz_out / 2u) & ~4095ull, fsz_out - S};
    for (int i = 0; i < 3; ++i) {
#if defined(_WIN32)
        if (_fseeki64(f, (__int64)offs[i], SEEK_SET) != 0) { std::fclose(f); return false; }
#else
        if (fseeko(f, (off_t)offs[i], SEEK_SET) != 0) { std::fclose(f); return false; }
#endif
        if (std::fread(buf.data(), 1, S, f) != S) { std::fclose(f); return false; }
        ctx.update(buf.data(), S);
    }
    std::fclose(f);
    edge_hex = ctx.final_hex();
    return true;
}

bool verify_hy41_shard2_sha256(const std::string& path, std::string& err) {
    static std::mutex cache_mu;
    static std::unordered_map<std::string, std::string> verified_cache;
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto it = verified_cache.find(path);
        if (it != verified_cache.end() && it->second == HY41_ENGRAM_SHARD2_SHA256) return true;
    }
    const char* skip_env = std::getenv("HY4_ENGRAM_SKIP_SHA256");
    if (skip_env && skip_env[0] == '1') {
        std::fprintf(stderr, "[engram] WARNING: HY4_ENGRAM_SKIP_SHA256=1 bypassed full Shard-2 SHA-256 check\n");
        return true;
    }
    // Check persistent verified stamp (<shard>.hy41_sha256.ok) bound to exact size + mtime + 192 KiB head/mid/tail SHA-256.
    uint64_t cur_sz = 0;
    int64_t cur_mt = 0;
    std::string cur_edge;
    const std::string stamp_path = path + ".hy41_sha256.ok";
    const bool have_edge = compute_edge_fingerprint(path, cur_sz, cur_mt, cur_edge);
    if (have_edge && cur_sz == HY41_ENGRAM_SHARD2_EXACT_BYTES) {
        if (FILE* sf = std::fopen(stamp_path.c_str(), "rb")) {
            char line[512] = {};
            const bool got = (std::fgets(line, sizeof(line), sf) != nullptr);
            std::fclose(sf);
            if (got) {
                unsigned long long s_sz = 0;
                long long s_mt = 0;
                char s_edge[80] = {}, s_full[80] = {};
                if (std::sscanf(line, "v1 %llu %lld %64s %64s", &s_sz, &s_mt, s_edge, s_full) == 4 &&
                    s_sz == (unsigned long long)cur_sz && s_mt == (long long)cur_mt &&
                    cur_edge == s_edge && std::strcmp(s_full, HY41_ENGRAM_SHARD2_SHA256) == 0) {
                    std::lock_guard<std::mutex> lk(cache_mu);
                    verified_cache[path] = HY41_ENGRAM_SHARD2_SHA256;
                    std::fprintf(stderr, "[engram] Hy4.1 Shard-2 SHA-256 stamp verified OK (cached full hash + 192 KiB edge match)\n");
                    return true;
                }
            }
        }
    }
    std::fprintf(stderr, "[engram] verifying full SHA-256 of Hy4.1 Shard-2 Engram (%s)...\n", path.c_str());
    auto t0 = Clock::now();
    std::string hex;
    if (!compute_file_sha256(path, hex, err)) return false;
    const double dt = (double)ns_since(t0) * 1e-9;
    if (hex == HY40_ENGRAM_SHARD2_SHA256) {
        err = "REJECTED Hy4.0 Engram Shard 2 (SHA-256 " + hex + "): Hy4.0 and Hy4.1 Shard 2 share the exact same byte size (63,360,616,128 B) but have incompatible weights. Expected Hy4.1 SHA-256 " + std::string(HY41_ENGRAM_SHARD2_SHA256);
        return false;
    }
    if (hex != HY41_ENGRAM_SHARD2_SHA256) {
        err = "Shard-2 Engram SHA-256 mismatch: got " + hex + ", expected Hy4.1 " + std::string(HY41_ENGRAM_SHARD2_SHA256);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        verified_cache[path] = hex;
    }
    if (have_edge) {
        if (FILE* sf = std::fopen(stamp_path.c_str(), "wb")) {
            std::fprintf(sf, "v1 %llu %lld %s %s\n", (unsigned long long)cur_sz, (long long)cur_mt, cur_edge.c_str(), hex.c_str());
            std::fclose(sf);
        }
    }
    std::fprintf(stderr, "[engram] Hy4.1 Shard-2 SHA-256 verified OK (%s) in %.1f s\n", hex.c_str(), dt);
    return true;
}

void engram_hash(const EngramMeta& m, int module, const int32_t* tok, int t0, int t1, uint64_t* row_ids, uint8_t* valid) {
    const uint64_t* mu = m.mult[module];
    const size_t V = m.token_map.size();
    const uint64_t pad = (uint64_t)(int64_t)m.pad_cid;
    auto cid = [&](int j) -> int64_t {
        if (j < 0) return -1;
        int32_t t = tok[j];
        return (t >= 0 && (size_t)t < V) ? (int64_t)m.token_map[(size_t)t] : -1;
    };
    for (int i = t0; i < t1; ++i) {
        const int32_t t_cur = tok[i];
        int64_t c0 = cid(i);
        // Official Hy4.1 ple_mask: visual pads (120120 image, 120124 video) and ple_pad (120002) zero engram_output while remaining in n-gram shift history.
        const bool dead = (c0 < 0) || (t_cur == 120120) || (t_cur == 120124) || (t_cur == (int32_t)m.pad_id);
        int64_t c1 = cid(i - 1), c2 = cid(i - 2);
        uint64_t u0 = c0 < 0 ? pad : (uint64_t)c0;
        uint64_t u1 = c1 < 0 ? pad : (uint64_t)c1;
        uint64_t u2 = c2 < 0 ? pad : (uint64_t)c2;
        uint64_t r1 = (u0 * mu[0]) ^ (u1 * mu[1]);
        uint64_t r2 = r1 ^ (u2 * mu[2]);
        uint64_t* o = row_ids + (size_t)(i - t0) * ENGRAM_COLS;
        uint8_t* v = valid + (size_t)(i - t0) * ENGRAM_COLS;
        for (int h = 0; h < m.n_head; ++h) {
            o[h] = (uint64_t)((int64_t)(r1 % m.primes[module][h]) + m.offsets[module][h]);
            o[m.n_head + h] = (uint64_t)((int64_t)(r2 % m.primes[module][m.n_head + h]) + m.offsets[module][m.n_head + h]);
        }
        for (int h = 0; h < ENGRAM_COLS; ++h) v[h] = dead ? 0 : 1;
    }
}

void engram_hash_tree(const EngramMeta& m, int module, const int32_t* tok_prefix, int p0, const int32_t* tree_tok, const int8_t* tree_parent, int T, uint64_t* row_ids, uint8_t* valid) {
    const uint64_t* mu = m.mult[module];
    const size_t V = m.token_map.size();
    const uint64_t pad = (uint64_t)(int64_t)m.pad_cid;
    auto map_tok = [&](int32_t t) -> int64_t {
        return (t >= 0 && (size_t)t < V) ? (int64_t)m.token_map[(size_t)t] : -1;
    };
    auto prefix_cid = [&](int pos) -> int64_t {
        return pos >= 0 ? map_tok(tok_prefix[pos]) : -1;
    };
    for (int i = 0; i < T; ++i) {
        const int32_t t_cur = tree_tok[i];
        const int64_t c0 = map_tok(t_cur);
        const bool dead = (c0 < 0) || (t_cur == 120120) || (t_cur == 120124) || (t_cur == (int32_t)m.pad_id);
        const int p1 = (int)tree_parent[i];
        int64_t c1 = -1, c2 = -1;
        if (p1 >= 0) {
            c1 = map_tok(tree_tok[p1]);
            const int p2 = (int)tree_parent[p1];
            c2 = p2 >= 0 ? map_tok(tree_tok[p2]) : prefix_cid(p0 - 1);
        } else {
            c1 = prefix_cid(p0 - 1);
            c2 = prefix_cid(p0 - 2);
        }
        const uint64_t u0 = c0 < 0 ? pad : (uint64_t)c0;
        const uint64_t u1 = c1 < 0 ? pad : (uint64_t)c1;
        const uint64_t u2 = c2 < 0 ? pad : (uint64_t)c2;
        const uint64_t r1 = (u0 * mu[0]) ^ (u1 * mu[1]);
        const uint64_t r2 = r1 ^ (u2 * mu[2]);
        uint64_t* o = row_ids + (size_t)i * ENGRAM_COLS;
        uint8_t* v = valid + (size_t)i * ENGRAM_COLS;
        for (int h = 0; h < m.n_head; ++h) {
            o[h] = (uint64_t)((int64_t)(r1 % m.primes[module][h]) + m.offsets[module][h]);
            o[m.n_head + h] = (uint64_t)((int64_t)(r2 % m.primes[module][m.n_head + h]) + m.offsets[module][m.n_head + h]);
        }
        for (int h = 0; h < ENGRAM_COLS; ++h) v[h] = dead ? 0 : 1;
    }
}

// ---------------------------------------------------------------- aligned alloc
void* engram_aligned_alloc(size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    return p;
#endif
}
void engram_aligned_free(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

// ---------------------------------------------------------------- PageFile
#if defined(_WIN32)
static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t)std::max(n, 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    w.resize(n > 0 ? (size_t)n - 1 : 0);
    return w;
}
bool PageFile::open_impl(const std::string& path, std::string& err, bool direct) {
    close();
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           (direct ? FILE_FLAG_NO_BUFFERING : 0) | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "CreateFileW failed for " + path + " (error " + std::to_string(GetLastError()) + ")"; return false; }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) { err = "GetFileSizeEx failed"; CloseHandle(h); return false; }
    h_ = h;
    size_ = (uint64_t)sz.QuadPart;
    return true;
}
void PageFile::close() {
    if (h_) { CloseHandle((HANDLE)h_); h_ = nullptr; }
    size_ = 0;
}
bool PageFile::read_pages(const uint64_t* pages, size_t n, uint8_t* dst, int threads, int qd, std::string& err) {
    if (!h_) { err = "PageFile not open"; return false; }
    if (n == 0) return true;
    threads = std::max(1, threads);
    qd = std::max(1, qd);
    const bool few_pages = n <= 512;  // a decode/verify fetch (~50..400 pages): spread over persistent helper threads (no thread creation per call)
    if (few_pages) { qd = std::min(qd, 8); threads = std::min(threads, 8); }
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::mutex emu;
    std::string first_err;
    struct WinEventPool {
        std::vector<HANDLE> ev;
        ~WinEventPool() {
            for (HANDLE h : ev) if (h) CloseHandle(h);
        }
        void ensure(size_t need) {
            while (ev.size() < need) {
                HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                ev.push_back(h);
            }
        }
    };
    auto worker = [&]() {
        thread_local std::vector<OVERLAPPED> ov;
        thread_local WinEventPool ev_pool;
        if (ov.size() < (size_t)qd) ov.resize((size_t)qd);
        ev_pool.ensure((size_t)qd);
        const HANDLE* ev = ev_pool.ev.data();
        for (;;) {
            size_t b = next.fetch_add((size_t)qd);
            if (b >= n || bad.load()) break;
            size_t e = std::min(n, b + (size_t)qd);
            size_t cnt = e - b;
            size_t issued = 0;
            for (size_t j = 0; j < cnt; ++j) {
                uint64_t off = pages[b + j] * ENGRAM_PAGE;
                std::memset(&ov[j], 0, sizeof(OVERLAPPED));
                ov[j].Offset = (DWORD)(off & 0xFFFFFFFFu);
                ov[j].OffsetHigh = (DWORD)(off >> 32);
                ov[j].hEvent = ev[j];
                ResetEvent(ev[j]);
                BOOL ok = ReadFile((HANDLE)h_, dst + (b + j) * ENGRAM_PAGE, (DWORD)ENGRAM_PAGE, nullptr, &ov[j]);
                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (!bad.exchange(true)) first_err = "ReadFile failed at page " + std::to_string(pages[b + j]) + " error " + std::to_string(GetLastError());
                    break;
                }
                ++issued;
            }
            for (size_t j = 0; j < issued; ++j) {
                DWORD got = 0;
                const uint64_t off = pages[b + j] * ENGRAM_PAGE;
                const size_t exp = (off < size_) ? (size_t)std::min<uint64_t>(ENGRAM_PAGE, size_ - off) : 0u;
                if (!GetOverlappedResult((HANDLE)h_, &ov[j], &got, TRUE) || got < exp) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (!bad.exchange(true)) first_err = "short/failed read at page " + std::to_string(pages[b + j]) + " got " + std::to_string(got) + " error " + std::to_string(GetLastError());
                } else if (got < ENGRAM_PAGE) {
                    std::memset(dst + (b + j) * ENGRAM_PAGE + got, 0, ENGRAM_PAGE - got);
                }
            }
        }
    };
    int nt = (int)std::min<size_t>((size_t)threads, (n + (size_t)qd - 1) / (size_t)qd);
    if (few_pages) {
        nt = (int)std::min<size_t>((size_t)threads, (n + 5) / 6);  // ~6 pages per thread
        qd = (int)std::min<size_t>((size_t)qd, (n + (size_t)nt - 1) / (size_t)nt);
        helper_pool().run(nt, std::function<void()>(worker));
    } else {
        std::vector<std::thread> th;
        for (int t = 1; t < nt; ++t) th.emplace_back(worker);
        worker();
        for (auto& t : th) t.join();
    }
    if (bad.load()) { err = first_err; return false; }
    return true;
}
#else
static bool engram_in_cgroup_mem_limit() {
    return strata::platform::cgroup_mem::in_cgroup_memory_limit();
}
// Returns true when host RAM is tight enough that OS page cache bloat from the 67.6 GB Engram shard
// would cause swapping or evict resident experts (< 128 GiB total or < 80 GiB currently available).
static bool engram_ram_tight() {
#if defined(__APPLE__)
    uint64_t mem_bytes = 0;
    size_t sz = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &sz, nullptr, 0) == 0 && mem_bytes > 0) {
        return mem_bytes < (128ull << 30);
    }
    return true;
#else
    unsigned long long total_kb = 0, avail_kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char ln[256];
        unsigned long long v = 0;
        while (std::fgets(ln, sizeof ln, f)) {
            if (std::sscanf(ln, "MemTotal: %llu kB", &v) == 1) total_kb = v;
            else if (std::sscanf(ln, "MemAvailable: %llu kB", &v) == 1) avail_kb = v;
        }
        std::fclose(f);
    }
    if (total_kb > 0 && total_kb < (128ull << 20)) return true;
    if (avail_kb > 0 && avail_kb < (80ull << 20)) return true;
    return false;
#endif
}
bool PageFile::open_impl(const std::string& path, std::string& err, bool direct) {
    close();
    fadv_dontneed_ = false;
    // Bypass OS page cache (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows)
    // when explicitly requested (HY4_ENGRAM_ODIRECT=1), inside a cgroup memory limit, OR whenever host RAM
    // is tight (< 128 GiB total or < 80 GiB available), so 67.6 GB Engram reads never bloat RAM or trigger swap.
    const char* od_env = std::getenv("HY4_ENGRAM_ODIRECT");
    const bool want_direct = direct && !(od_env && od_env[0] == '0') &&
                             ((od_env && od_env[0] == '1') || engram_in_cgroup_mem_limit() || engram_ram_tight());
    int fd = -1;
#ifdef O_DIRECT
    if (want_direct) {
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) fadv_dontneed_ = true;  // filesystem lacks O_DIRECT (e.g. tmpfs/overlayfs): fall back + DONTNEED
    }
#endif
    if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "open failed for " + path; return false; }
#if defined(F_NOCACHE)
    if (want_direct) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
#endif
    off_t sz = lseek(fd, 0, SEEK_END);
    h_ = (void*)(intptr_t)(fd + 1);
    size_ = (uint64_t)sz;
#if defined(POSIX_FADV_RANDOM)
    posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    return true;
}
void PageFile::close() {
    if (h_) { ::close((int)((intptr_t)h_ - 1)); h_ = nullptr; }
    size_ = 0;
    fadv_dontneed_ = false;
}
bool PageFile::read_pages(const uint64_t* pages, size_t n, uint8_t* dst, int threads, int qd, std::string& err) {
    if (!h_) { err = "PageFile not open"; return false; }
    int fd = (int)((intptr_t)h_ - 1);
    const bool dontneed = fadv_dontneed_;
    int nt = (int)std::min<size_t>((size_t)std::max(1, threads) * (size_t)std::max(1, qd), n);
    if (n <= 512) nt = std::min(nt, 16);  // decode/verify-sized fetches: persistent helper threads (avoid spawning 128 pthreads per Tree-8 verify!)
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::mutex emu;
    std::string first_err;
    auto worker = [&]() {
        for (;;) {
            size_t i = next.fetch_add(1);
            if (i >= n || bad.load()) break;
            const off_t off = (off_t)(pages[i] * ENGRAM_PAGE);
            const size_t exp = ((uint64_t)off < size_) ? (size_t)std::min<uint64_t>(ENGRAM_PAGE, size_ - (uint64_t)off) : 0u;
            ssize_t g = pread(fd, dst + i * ENGRAM_PAGE, ENGRAM_PAGE, off);
            if (g < (ssize_t)exp) {
                std::lock_guard<std::mutex> lk(emu);
                if (!bad.exchange(true)) first_err = "short pread at page " + std::to_string(pages[i]);
            } else {
                if ((size_t)g < ENGRAM_PAGE) std::memset(dst + i * ENGRAM_PAGE + g, 0, ENGRAM_PAGE - (size_t)g);
#if defined(POSIX_FADV_DONTNEED)
                if (dontneed) posix_fadvise(fd, off, ENGRAM_PAGE, POSIX_FADV_DONTNEED);
#endif
            }
        }
    };
    if (n <= 512) {
        helper_pool().run(nt, std::function<void()>(worker));
    } else {
        std::vector<std::thread> th;
        for (int t = 1; t < nt; ++t) th.emplace_back(worker);
        worker();
        for (auto& t : th) t.join();
    }
    if (bad.load()) { err = first_err; return false; }
    return true;
}
#endif

// ---------------------------------------------------------------- EngramIO
EngramIO::EngramIO() {}
EngramIO::~EngramIO() { close(); }

void EngramIO::close() {
    pf_.close();
    open_ = false;
    gguf_engram_ = false;
    engram_fmt_ = ENGRAM_FMT_STRATA_Q8;
    row_bytes_ = ENGRAM_ROW_BYTES;
    gguf_data_start_ = 0;
    total_rows_ = 0;
    seed_n_ = 0;
    seed_ids_.clear(); seed_ids_.shrink_to_fit();
    seed_data_.clear(); seed_data_.shrink_to_fit();
    seed_tab_keys_.clear(); seed_tab_keys_.shrink_to_fit();
    seed_tab_val_.clear(); seed_tab_val_.shrink_to_fit();
    lru_keys_.clear(); lru_keys_.shrink_to_fit();
    lru_ref_.clear(); lru_ref_.shrink_to_fit();
    lru_data_.clear(); lru_data_.shrink_to_fit();
    lru_tab_.clear(); lru_tab_.shrink_to_fit();
    lru_cap_ = lru_clock_ = lru_used_ = 0;
}

bool EngramIO::open(const std::string& shard, const uint8_t* sec2, size_t sec2_bytes, size_t lru_rows, int io_threads, int qd, std::string& err) {
    close();
    io_threads_ = std::max(1, io_threads);
    qd_ = std::max(1, qd);

    // Auto-detect GGUF Shard-2 FP8 E4M3 vs legacy .strata Q8 Engram shard
    bool is_gguf = false;
    {
        FILE* mf = std::fopen(shard.c_str(), "rb");
        if (!mf) { err = "cannot open Engram shard: " + shard; return false; }
        char mg[4] = {};
        is_gguf = (std::fread(mg, 1, 4, mf) == 4 && std::memcmp(mg, "GGUF", 4) == 0);
        std::fclose(mf);
    }
    if (is_gguf) {
        uint64_t ds = 0, nrows = 0, fsz = 0;
        EngramFmt ef = ENGRAM_FMT_FP8_E4M3;
        size_t rb = 0;
        if (!parse_gguf_shard2_header(shard, ds, nrows, fsz, ef, rb, err)) return false;
        // Strict full SHA-256 verification for 63,360,616,128 B FP8 E4M3 Shard-2 (rejects same-size Hy4.0 shard).
        if (ef == ENGRAM_FMT_FP8_E4M3 && fsz == HY41_ENGRAM_SHARD2_EXACT_BYTES) {
            if (!verify_hy41_shard2_sha256(shard, err)) return false;
        }
        if (!pf_.open(shard, err)) return false;
        gguf_engram_ = true;
        engram_fmt_ = ef;
        row_bytes_ = rb;
        gguf_data_start_ = ds;
        total_rows_ = nrows;
        sec4_off_ = 0;
        total_pages_ = (fsz + ENGRAM_PAGE - 1u) / ENGRAM_PAGE;
        const char* fnm = (ef == ENGRAM_FMT_BF16) ? "BF16" :
                          (ef == ENGRAM_FMT_F16) ? "F16" :
                          (ef == ENGRAM_FMT_FP8_E4M3) ? "F8_E4M3" :
                          (ef == ENGRAM_FMT_Q8_0) ? "Q8_0" : "IQ4_NL";
        std::fprintf(stderr, "[engram] opened GGUF Engram (%s, %zu B/row, %llu rows, %.2f GB)\n",
                     fnm, rb, (unsigned long long)nrows, (double)fsz / 1e9);
        if (lru_rows > 0) {
            lru_cap_ = lru_rows;
            lru_keys_.assign(lru_cap_, EMPTY64);
            lru_ref_.assign(lru_cap_, 0);
            lru_data_.resize(lru_cap_ * row_bytes_);
            size_t cap = 1;
            while (cap < lru_cap_ + lru_cap_ / 3 + 1) cap <<= 1;
            lru_mask_ = cap - 1;
            lru_tab_.assign(cap, EMPTY32);
        }
        open_ = true;
        return true;
    }

    strata::artifact::StrataFileReader hdr;
    if (!hdr.open(shard, err)) return false;
    if (hdr.header().profile != strata::artifact::StrataProfile::EngramShard) { err = "not an EngramShard profile: " + shard; return false; }
    sec4_off_ = hdr.header().sections[4].file_offset;
    uint8_t sha[32];
    std::memcpy(sha, hdr.header().sections[4].sha256, 32);
    hdr.close();
    if (!pf_.open(shard, err)) return false;
    if (sec4_off_ % ENGRAM_PAGE) { err = "section 4 offset not 4 KiB aligned"; return false; }
    // The header's section-4 byte_length is not trusted (it reads as 16504256, a page-count-like value); the table ends at EOF.
    total_pages_ = (pf_.size() - sec4_off_) / ENGRAM_PAGE;

    // --- section-2 seed: "ENGR", u32 format_id=8, u32 n_rows, u32 row_bytes=100, sha256[32] (== shard section-4 sha), index n*12, data at 64-aligned offset
    if (sec2 && sec2_bytes >= 64 && std::memcmp(sec2, "ENGR", 4) == 0) {
        uint32_t fmt = 0, n = 0, rb = 0;
        std::memcpy(&fmt, sec2 + 4, 4);
        std::memcpy(&n, sec2 + 8, 4);
        std::memcpy(&rb, sec2 + 12, 4);
        const size_t idx_bytes = (size_t)n * 12;
        const size_t data_off = ((64 + idx_bytes + 63) / 64) * 64;
        const size_t data_bytes = (size_t)n * ENGRAM_ROW_BYTES;
        if (fmt == 8 && rb == ENGRAM_ROW_BYTES && std::memcmp(sec2 + 16, sha, 32) == 0 && data_off + data_bytes <= sec2_bytes && n > 0) {
            seed_n_ = n;
            seed_ids_.resize(n);
            seed_data_.assign(sec2 + data_off, sec2 + data_off + data_bytes);
            size_t cap = 1;
            while (cap < (size_t)n * 2) cap <<= 1;
            seed_mask_ = cap - 1;
            seed_tab_keys_.assign(cap, EMPTY64);
            seed_tab_val_.assign(cap, 0);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t id; uint32_t slot;
                std::memcpy(&id, sec2 + 64 + (size_t)i * 12, 8);
                std::memcpy(&slot, sec2 + 64 + (size_t)i * 12 + 8, 4);
                seed_ids_[i] = id;
                size_t p = (size_t)(mix64(id) & seed_mask_);
                while (seed_tab_keys_[p] != EMPTY64) p = (p + 1) & seed_mask_;
                seed_tab_keys_[p] = id;
                seed_tab_val_[p] = slot;
            }
        }
    }
    // --- LRU
    if (lru_rows > 0) {
        lru_cap_ = lru_rows;
        lru_keys_.assign(lru_cap_, EMPTY64);
        lru_ref_.assign(lru_cap_, 0);
        lru_data_.resize(lru_cap_ * ENGRAM_ROW_BYTES);
        size_t cap = 1;
        while (cap < lru_cap_ + lru_cap_ / 3 + 1) cap <<= 1;
        lru_mask_ = cap - 1;
        lru_tab_.assign(cap, EMPTY32);
    }
    open_ = true;
    return true;
}

int EngramIO::lru_find(uint64_t key) const {
    size_t p = (size_t)(mix64(key) & lru_mask_);
    for (;;) {
        uint32_t s = lru_tab_[p];
        if (s == EMPTY32) return -1;
        if (lru_keys_[s] == key) return (int)s;
        p = (p + 1) & lru_mask_;
    }
}

void EngramIO::lru_tab_erase(uint64_t key) {
    size_t i = (size_t)(mix64(key) & lru_mask_);
    for (;;) {
        uint32_t s = lru_tab_[i];
        if (s == EMPTY32) return;
        if (lru_keys_[s] == key) break;
        i = (i + 1) & lru_mask_;
    }
    size_t j = i;
    for (;;) {
        lru_tab_[i] = EMPTY32;
        for (;;) {
            j = (j + 1) & lru_mask_;
            if (lru_tab_[j] == EMPTY32) return;
            size_t k = (size_t)(mix64(lru_keys_[lru_tab_[j]]) & lru_mask_);
            if ((i <= j) ? (i < k && k <= j) : (i < k || k <= j)) continue;
            break;
        }
        lru_tab_[i] = lru_tab_[j];
        i = j;
    }
}

void EngramIO::lru_insert(uint64_t key, const uint8_t* raw) {
    while (lru_ref_[lru_clock_]) {
        lru_ref_[lru_clock_] = 0;
        lru_clock_ = (lru_clock_ + 1) % lru_cap_;
    }
    size_t slot = lru_clock_;
    if (lru_keys_[slot] != EMPTY64) lru_tab_erase(lru_keys_[slot]);
    lru_keys_[slot] = key;
    lru_ref_[slot] = 1;
    std::memcpy(&lru_data_[slot * row_bytes_], raw, row_bytes_);
    size_t p = (size_t)(mix64(key) & lru_mask_);
    while (lru_tab_[p] != EMPTY32) p = (p + 1) & lru_mask_;
    lru_tab_[p] = (uint32_t)slot;
    lru_clock_ = (lru_clock_ + 1) % lru_cap_;
    if (lru_used_ < lru_cap_) ++lru_used_;
}

bool EngramIO::fetch_raw(const uint64_t* ids, size_t n, uint8_t* out, std::string& err) {
    if (!open_) { err = "EngramIO not open"; return false; }
    std::lock_guard<std::mutex> lk(mu_);
    auto t_start = Clock::now();
    if (n == 0) return true;
    if (n >= (1ULL << 34)) { err = "fetch_raw: too many rows"; return false; }

    // GGUF Engram path (BF16=192B, F8_E4M3=96B, Q8_0=102B, IQ4_NL=54B): data_start + row_id*rb, 4 KiB page-coalesced & straddle-safe!
    if (gguf_engram_) {
        const size_t rb = row_bytes_;
        struct GgufEngMiss { uint64_t row_id; size_t out_idx; uint64_t p0; uint16_t off0; bool straddle; };
        std::vector<GgufEngMiss> misses;
        misses.reserve(n);
        uint64_t n_lru = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t id = ids[i];
            if (id >= total_rows_) { err = "fetch_raw(gguf): row id out of range"; return false; }
            uint8_t* dst = out + i * rb;
            if (lru_cap_) {
                int s = lru_find(id);
                if (s >= 0) {
                    std::memcpy(dst, &lru_data_[(size_t)s * rb], rb);
                    lru_ref_[(size_t)s] = 1;
                    ++n_lru;
                    continue;
                }
            }
            const uint64_t abs_off = gguf_data_start_ + id * (uint64_t)rb;
            const uint64_t p0 = abs_off >> 12;
            const uint16_t off0 = (uint16_t)(abs_off & 4095u);
            misses.push_back({id, i, p0, off0, (off0 + rb) > ENGRAM_PAGE});
        }
        st_lookups_ += n;
        st_lru_ += n_lru;
        st_miss_ += misses.size();
        if (misses.empty()) { st_fetch_ns_ += ns_since(t_start); return true; }

        // Collect unique 4 KiB file pages across all misses (including straddle second pages)
        std::vector<uint64_t> pages;
        pages.reserve(misses.size() * 2);
        for (const auto& m : misses) {
            pages.push_back(m.p0);
            if (m.straddle) pages.push_back(m.p0 + 1);
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

        // Read all coalesced pages in parallel (Windows FILE_FLAG_OVERLAPPED / Linux pread)
        const size_t P = pages.size();
        const size_t B = 8192;
        std::unordered_map<uint64_t, size_t> pmap;
        pmap.reserve(P * 2);
        for (size_t i = 0; i < P; ++i) pmap.emplace(pages[i], i);

        // Sort misses by p0 so we can stream in batches when P > B without holding huge RAM
        if (P <= B) {
            uint8_t* buf = (uint8_t*)engram_aligned_alloc(P * ENGRAM_PAGE);
            if (!buf) { err = "fetch_raw(gguf): out of memory for page buffer"; return false; }
            std::string ioerr;
            auto t0 = Clock::now();
            const bool ok = pf_.read_pages(pages.data(), P, buf, io_threads_, qd_, ioerr);
            st_io_ns_ += ns_since(t0);
            st_pages_ += P;
            st_bytes_ += P * ENGRAM_PAGE;
            if (!ok) { engram_aligned_free(buf); err = "fetch_raw(gguf): " + ioerr; return false; }
            for (const auto& m : misses) {
                uint8_t* dst = out + m.out_idx * rb;
                const uint8_t* pg0 = buf + pmap[m.p0] * ENGRAM_PAGE;
                if (!m.straddle) {
                    std::memcpy(dst, pg0 + m.off0, rb);
                } else {
                    const size_t first = ENGRAM_PAGE - m.off0;
                    const uint8_t* pg1 = buf + pmap[m.p0 + 1] * ENGRAM_PAGE;
                    std::memcpy(dst, pg0 + m.off0, first);
                    std::memcpy(dst + first, pg1, rb - first);
                }
                if (lru_cap_ && lru_find(m.row_id) < 0) lru_insert(m.row_id, dst);
            }
            engram_aligned_free(buf);
        } else {
            // Large prefill batch (> 32 MiB unique pages): sort misses by p0 and read page windows of <= B pages
            std::sort(misses.begin(), misses.end(), [](const GgufEngMiss& a, const GgufEngMiss& b) { return a.p0 < b.p0; });
            uint8_t* buf = (uint8_t*)engram_aligned_alloc(B * ENGRAM_PAGE);
            if (!buf) { err = "fetch_raw(gguf): out of memory for page buffer"; return false; }
            size_t mi = 0;
            while (mi < misses.size()) {
                std::vector<uint64_t> bp;
                bp.reserve(B);
                size_t mj = mi;
                while (mj < misses.size()) {
                    const uint64_t p0 = misses[mj].p0;
                    const bool add0 = bp.empty() || bp.back() != p0;
                    const size_t need = (add0 ? 1u : 0u) + (misses[mj].straddle ? 1u : 0u);
                    if (bp.size() + need > B) break;
                    if (add0) bp.push_back(p0);
                    if (misses[mj].straddle) bp.push_back(p0 + 1);
                    ++mj;
                }
                std::sort(bp.begin(), bp.end());
                bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
                std::string ioerr;
                auto t0 = Clock::now();
                const bool ok = pf_.read_pages(bp.data(), bp.size(), buf, io_threads_, qd_, ioerr);
                st_io_ns_ += ns_since(t0);
                st_pages_ += bp.size();
                st_bytes_ += bp.size() * ENGRAM_PAGE;
                if (!ok) { engram_aligned_free(buf); err = "fetch_raw(gguf): " + ioerr; return false; }
                std::unordered_map<uint64_t, size_t> bpm;
                bpm.reserve(bp.size() * 2);
                for (size_t i = 0; i < bp.size(); ++i) bpm.emplace(bp[i], i);
                for (size_t k = mi; k < mj; ++k) {
                    const auto& m = misses[k];
                    uint8_t* dst = out + m.out_idx * rb;
                    const uint8_t* pg0 = buf + bpm[m.p0] * ENGRAM_PAGE;
                    if (!m.straddle) {
                        std::memcpy(dst, pg0 + m.off0, rb);
                    } else {
                        const size_t first = ENGRAM_PAGE - m.off0;
                        const uint8_t* pg1 = buf + bpm[m.p0 + 1] * ENGRAM_PAGE;
                        std::memcpy(dst, pg0 + m.off0, first);
                        std::memcpy(dst + first, pg1, rb - first);
                    }
                    if (lru_cap_ && lru_find(m.row_id) < 0) lru_insert(m.row_id, dst);
                }
                mi = mj;
            }
            engram_aligned_free(buf);
        }
        st_fetch_ns_ += ns_since(t_start);
        return true;
    }
    const uint64_t max_row = total_pages_ * ENGRAM_ROWS_PER_PAGE;
    int nt = cls_threads_ > 0 ? cls_threads_ : (int)std::min<unsigned>(12, std::max(1u, std::thread::hardware_concurrency()));
    if (n < 20000) nt = 1;
    std::vector<std::vector<uint64_t>> miss((size_t)nt);
    std::atomic<uint64_t> n_seed{0}, n_lru{0};
    std::atomic<bool> oob{false};
    parallel_for_chunks(n, nt, [&](int tid, size_t b, size_t e) {
        uint64_t cs = 0, cl = 0;
        auto& mv = miss[(size_t)tid];
        for (size_t i = b; i < e; ++i) {
            uint64_t id = ids[i];
            if (id >= max_row) { oob = true; continue; }
            uint8_t* dst = out + i * ENGRAM_ROW_BYTES;
            if (seed_n_) {
                size_t p = (size_t)(mix64(id) & seed_mask_);
                bool found = false;
                for (;;) {
                    uint64_t k = seed_tab_keys_[p];
                    if (k == EMPTY64) break;
                    if (k == id) { std::memcpy(dst, &seed_data_[(size_t)seed_tab_val_[p] * ENGRAM_ROW_BYTES], ENGRAM_ROW_BYTES); found = true; break; }
                    p = (p + 1) & seed_mask_;
                }
                if (found) { ++cs; continue; }
            }
            if (lru_cap_) {
                int s = lru_find(id);
                if (s >= 0) {
                    std::memcpy(dst, &lru_data_[(size_t)s * ENGRAM_ROW_BYTES], ENGRAM_ROW_BYTES);
                    lru_ref_[(size_t)s] = 1;
                    ++cl;
                    continue;
                }
            }
            uint64_t page = id / ENGRAM_ROWS_PER_PAGE, in_page = id % ENGRAM_ROWS_PER_PAGE;
            mv.push_back((page << 40) | (in_page << 34) | (uint64_t)i);
        }
        n_seed += cs;
        n_lru += cl;
    });
    if (oob.load()) { err = "fetch_raw: row id out of range"; return false; }
    st_lookups_ += n;
    st_seed_ += n_seed.load();
    st_lru_ += n_lru.load();
    std::vector<uint64_t> keys;
    {
        size_t tot = 0;
        for (auto& v : miss) tot += v.size();
        keys.reserve(tot);
        for (auto& v : miss) { keys.insert(keys.end(), v.begin(), v.end()); std::vector<uint64_t>().swap(v); }
    }
    st_miss_ += keys.size();
    if (keys.empty()) { st_fetch_ns_ += ns_since(t_start); return true; }
    std::sort(keys.begin(), keys.end());
    // distinct pages + start key index of each
    std::vector<uint64_t> pages;
    std::vector<size_t> kstart;
    for (size_t i = 0; i < keys.size(); ++i) {
        uint64_t pg = keys[i] >> 40;
        if (pages.empty() || pages.back() != pg) { pages.push_back(pg); kstart.push_back(i); }
    }
    kstart.push_back(keys.size());
    const size_t P = pages.size();
    const size_t B = 8192;  // pages per batch = 32 MiB
    const uint64_t base_page = sec4_off_ / ENGRAM_PAGE;
    const size_t BA = std::min(P, B);  // small fetches (decode: ~64 pages) must not allocate two 32 MiB buffers
    uint8_t* buf[2] = {(uint8_t*)engram_aligned_alloc(BA * ENGRAM_PAGE), (uint8_t*)engram_aligned_alloc(BA * ENGRAM_PAGE)};
    if (!buf[0] || !buf[1]) { engram_aligned_free(buf[0]); engram_aligned_free(buf[1]); err = "fetch_raw: out of memory for page buffers"; return false; }
    bool ok = true;
    std::string ioerr;
    auto read_batch = [&](size_t pb, size_t pe, uint8_t* dst) -> bool {
        std::vector<uint64_t> fp(pe - pb);
        for (size_t i = pb; i < pe; ++i) fp[i - pb] = base_page + pages[i];
        auto t0 = Clock::now();
        bool r = pf_.read_pages(fp.data(), fp.size(), dst, io_threads_, qd_, ioerr);
        st_io_ns_ += ns_since(t0);
        st_pages_ += fp.size();
        st_bytes_ += fp.size() * ENGRAM_PAGE;
        return r;
    };
    size_t nb = (P + B - 1) / B;
    ok = read_batch(0, std::min(P, B), buf[0]);
    for (size_t b = 0; b < nb && ok; ++b) {
        size_t pb = b * B, pe = std::min(P, pb + B);
        std::future<bool> fut;
        if (b + 1 < nb) {
            size_t nb0 = (b + 1) * B, ne = std::min(P, nb0 + B);
            uint8_t* nbuf = buf[(b + 1) & 1];
            fut = std::async(std::launch::async, [&, nb0, ne, nbuf] { return read_batch(nb0, ne, nbuf); });
        }
        const uint8_t* cur = buf[b & 1];
        for (size_t p = pb; p < pe; ++p) {
            const uint8_t* pg = cur + (p - pb) * ENGRAM_PAGE;
            for (size_t k = kstart[p]; k < kstart[p + 1]; ++k) {
                uint64_t key = keys[k];
                size_t oi = (size_t)(key & ((1ULL << 34) - 1));
                uint32_t inp = (uint32_t)((key >> 34) & 63);
                const uint8_t* src = pg + (size_t)inp * ENGRAM_ROW_BYTES;
                std::memcpy(out + oi * ENGRAM_ROW_BYTES, src, ENGRAM_ROW_BYTES);
                if (lru_cap_) {
                    uint64_t rid = pages[p] * ENGRAM_ROWS_PER_PAGE + inp;
                    if (lru_find(rid) < 0) lru_insert(rid, src);
                }
            }
        }
        if (fut.valid()) ok = fut.get();
    }
    engram_aligned_free(buf[0]);
    engram_aligned_free(buf[1]);
    st_fetch_ns_ += ns_since(t_start);
    if (!ok) { err = "fetch_raw: " + ioerr; return false; }
    return true;
}

EngramStats EngramIO::stats() const {
    EngramStats s;
    s.lookups = st_lookups_;
    s.seed_hits = st_seed_;
    s.lru_hits = st_lru_;
    s.misses = st_miss_;
    s.page_reads = st_pages_;
    s.bytes_read = st_bytes_;
    s.io_seconds = st_io_ns_ * 1e-9;
    s.fetch_seconds = st_fetch_ns_ * 1e-9;
    return s;
}

void EngramIO::reset_stats() {
    st_lookups_ = st_seed_ = st_lru_ = st_miss_ = st_pages_ = st_bytes_ = st_io_ns_ = st_fetch_ns_ = 0;
}

}  // namespace hy4
