// engine/metal/src/hy4flash_gguf/engram.cpp - see engram.h.
#include "engram.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "gguf_lite.h"
#include "own_quant.h"
#include "strata/ngram/ple_reader.hpp"   // ReaderStats - engram_io.hpp only forward-declares it

namespace strata::hy4_flash {

namespace {
double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Known Shard-2 SHA-256 digests (both are 63,360,616,128 B F8_E4M3, so size alone cannot separate Hy4.1 from Hy4.0).
constexpr const char* kHy41Shard2Sha256 = "653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3";
constexpr const char* kHy40Shard2Sha256 = "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839";

struct Sha256 {
    uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total = 0;
    uint8_t buf[64]{};
    size_t len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void block(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) p[4 * i] << 24) | ((uint32_t) p[4 * i + 1] << 16) | ((uint32_t) p[4 * i + 2] << 8) |
                   (uint32_t) p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    }

    void update(const uint8_t* data, size_t n) {
        total += n;
        size_t i = 0;
        if (len > 0) {
            const size_t take = std::min(64 - len, n);
            std::memcpy(buf + len, data, take);
            len += take;
            i += take;
            if (len == 64) { block(buf); len = 0; }
        }
        while (i + 64 <= n) { block(data + i); i += 64; }
        if (i < n) { std::memcpy(buf, data + i, n - i); len = n - i; }
    }

    std::string hex() {
        const uint64_t bits = total * 8ull;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (len != 56) update(&z, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = (uint8_t) ((bits >> (56 - 8 * i)) & 0xFFu);
        update(be, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", s[i]);
        out[64] = '\0';
        return std::string(out);
    }
};

std::string lower_ascii(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool looks_hy41(const std::string& s) {
    const std::string l = lower_ascii(s);
    return l.find("4.1") != std::string::npos || l.find("hy41") != std::string::npos ||
           l.find("hy4_1") != std::string::npos;
}

bool looks_hy40(const std::string& s) {
    const std::string l = lower_ascii(s);
    return !looks_hy41(l) &&
           (l.find("4.0") != std::string::npos || l.find("hy40") != std::string::npos ||
            l.find("hy4_0") != std::string::npos || l.find("v4-flash") != std::string::npos);
}

std::string meta_str_or(const gguf::File& f, const char* key, const std::string& def) {
    auto it = f.meta_str.find(key);
    return it == f.meta_str.end() ? def : it->second;
}

std::string verify_engram_shard(const Model& m) {
    // 1) Cross-check Shard-1 vs Shard-2 model metadata (general.name) to catch Hy4.0 / Hy4.1 mixups immediately.
    const std::string s1_name = meta_str_or(m.tensors, "general.name", m.shard1_path);
    std::string s2_name;
    {
        gguf::File sf;
        std::string gerr;
        if (sf.open(m.engram_path, gerr)) s2_name = meta_str_or(sf, "general.name", "");
    }
    const bool s1_is_41 = looks_hy41(s1_name) || looks_hy41(m.shard1_path) || s1_name == "Bf16";
    const bool s2_is_40 = looks_hy40(s2_name) || looks_hy40(m.engram_path);
    const bool s1_is_40 = looks_hy40(s1_name) || looks_hy40(m.shard1_path);
    const bool s2_is_41 = looks_hy41(s2_name) || looks_hy41(m.engram_path);
    if (s1_is_41 && s2_is_40)
        return "Engram Shard-2 mixup detected: Shard-1 is Hy4.1 (" + s1_name + ") but Shard-2 (" + m.engram_path +
               ") belongs to Hy4.0 (both are 63.36 GB; pair Hy4.1 with Shard-2 SHA-256 " +
               std::string(kHy41Shard2Sha256) + ")";
    if (s1_is_40 && s2_is_41)
        return "Engram Shard-2 mixup detected: Shard-1 is Hy4.0 (" + s1_name + ") but Shard-2 (" + m.engram_path +
               ") belongs to Hy4.1";

    // 2) Fast 3-point sample fingerprint (first 64 KiB + mid 64 KiB + last 64 KiB, F_NOCACHE) + optional full SHA-256.
    const int fd = ::open(m.engram_path.c_str(), O_RDONLY);
    if (fd < 0) return "cannot open Engram shard " + m.engram_path;
#ifdef F_NOCACHE
    ::fcntl(fd, F_NOCACHE, 1);
#endif
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return "cannot stat Engram shard " + m.engram_path;
    }
    const uint64_t fsz = (uint64_t) st.st_size;
    {
        Sha256 fp;
        std::vector<uint8_t> chunk(65536);
        const uint64_t offs[3] = {
            m.engram_offset,
            m.engram_offset + (fsz > m.engram_offset + 65536 ? (fsz - m.engram_offset - 65536) / 2 : 0),
            fsz > 65536 ? fsz - 65536 : 0,
        };
        for (uint64_t off : offs) {
            const ssize_t r = ::pread(fd, chunk.data(), (size_t) std::min<uint64_t>(chunk.size(), fsz - off), (off_t) off);
            if (r > 0) fp.update(chunk.data(), (size_t) r);
        }
        const std::string fph = fp.hex().substr(0, 16);
        std::fprintf(stderr, "strata_hy4_flash_metal: engram shard %s (%.2f GiB, type=%s, row=%u B, fp=%s)\n",
                     m.engram_path.c_str(), (double) fsz / (1024.0 * 1024.0 * 1024.0),
                     hy4q::type_name((int) m.engram_type), m.engram_row_bytes, fph.c_str());
    }

    const char* v_env = std::getenv("STRATA_VERIFY_ENGRAM_SHA");
    const bool verify_full = v_env != nullptr && v_env[0] != '\0' && std::atoi(v_env) != 0;
    if (verify_full) {
        Sha256 full;
        std::vector<uint8_t> buf(4u << 20);
        uint64_t pos = 0;
        while (pos < fsz) {
            const size_t want = (size_t) std::min<uint64_t>(buf.size(), fsz - pos);
            const ssize_t r = ::pread(fd, buf.data(), want, (off_t) pos);
            if (r <= 0) {
                ::close(fd);
                return "read error while hashing Engram shard " + m.engram_path;
            }
            full.update(buf.data(), (size_t) r);
            pos += (uint64_t) r;
        }
        const std::string got = full.hex();
        ::close(fd);
        if (s1_is_41 && got == kHy40Shard2Sha256)
            return "Engram Shard-2 SHA-256 matches Hy4.0 (" + got + "), NOT Hy4.1 (" + std::string(kHy41Shard2Sha256) + ")";
        // Only enforce the AngelSlim 63.36 GB FP8 Shard-2 digest for F8_E4M3 Engram tables; BF16/IQ4_NL/Q8_0
        // sidecar tables (e.g. ngram.gguf) carry different sizes and digests.
        if (s1_is_41 && m.engram_type == hy4q::F8_E4M3 && got != kHy41Shard2Sha256)
            return "Engram Shard-2 SHA-256 mismatch: got " + got + ", expected Hy4.1 " + std::string(kHy41Shard2Sha256);
        std::fprintf(stderr, "strata_hy4_flash_metal: engram shard SHA-256 verified (%s)\n", got.c_str());
        return {};
    }
    ::close(fd);
    return {};
}
}  // namespace

struct EngramSupply::Table {
    struct Slot {
        std::vector<int64_t> ids;
        std::vector<float> valid;
        std::vector<uint8_t> rows;
        std::string err;
        bool running = false;
        bool joined = false;
        bool armed = false;
        int p0_tag = -1;
        int n_tok_tag = 0;
        uint64_t token_hash = 0;
        double t_issue = 0;
    };

    int block_id = -1;
    int pool_slot = 0;
    hy4_flash::EngramHashParams p;
    hy4_flash::EngramRows reader;
    // An in-flight read owns its slot until join or cancellation. Adoption changes
    // which slot is current without moving buffers or the worker's error string.
    Slot slots[2];
    Slot* cur = &slots[0];
    Slot* next = &slots[1];
    double wait_us = 0;
};

namespace {
uint64_t hash_engram_tokens(const int32_t* tokens, int n_tok, int p0_tag) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t) (uint32_t) p0_tag;
    h *= 1099511628211ULL;
    h ^= (uint64_t) (uint32_t) n_tok;
    h *= 1099511628211ULL;
    // Sample up to 64 tokens across the chunk (first 16, strided middle, last 16) for fast O(1) identity validation.
    if (n_tok <= 64) {
        for (int i = 0; i < n_tok; ++i) {
            h ^= (uint64_t) (uint32_t) tokens[i];
            h *= 1099511628211ULL;
        }
    } else {
        for (int i = 0; i < 16; ++i) { h ^= (uint64_t) (uint32_t) tokens[i]; h *= 1099511628211ULL; }
        const int step = std::max(1, (n_tok - 32) / 32);
        for (int i = 16; i < n_tok - 16; i += step) { h ^= (uint64_t) (uint32_t) tokens[i]; h *= 1099511628211ULL; }
        for (int i = n_tok - 16; i < n_tok; ++i) { h ^= (uint64_t) (uint32_t) tokens[i]; h *= 1099511628211ULL; }
    }
    return h;
}
}  // namespace

EngramSupply::~EngramSupply() {
    cancel_prefetch();
    join_all();
    delete pool_;
    pool_ = nullptr;
    for (Table* t : tables_) delete t;
    tables_.clear();
}

int EngramSupply::pool_workers() const { return pool_ ? pool_->n_workers() : 0; }
uint64_t EngramSupply::pool_jobs_completed() const { return pool_ ? pool_->stats().jobs_completed : 0; }

int EngramSupply::block_of(int table) const { return tables_[(size_t) table]->block_id; }

EngramSupply::Table* EngramSupply::find(int block_id) const {
    for (Table* t : tables_)
        if (t->block_id == block_id) return t;
    return nullptr;
}

bool EngramSupply::reopen_table_reader(Table* t, std::string& err) {
    if (t == nullptr || engram_path_.empty()) {
        err = "EngramSupply: cannot reopen uninitialized reader";
        return false;
    }
    t->reader.close();
    return t->reader.open(engram_path_, engram_offset_, engram_rows_, row_bytes_, err);
}

std::string EngramSupply::open(const Model& m, const std::string& pack_dir) {
    if (m.geo.engram_tables.empty()) return "this model declares no Engram tables";
    if (m.engram_row_bytes == 0) return "the Engram table's row size is not known (an unsupported element type)";
    switch (m.engram_type) {
        case hy4q::F8_E4M3: case hy4q::BF16: case hy4q::IQ4_NL: case hy4q::Q8_0: case hy4q::F16: case hy4q::F32:
            break;
        default:
            return std::string("unsupported Engram table type ") + hy4q::type_name((int) m.engram_type) + " (" +
                   std::to_string(m.engram_type) + "); supported: F8_E4M3, BF16, IQ4_NL, Q8_0, F16, F32";
    }
    if (const std::string verr = verify_engram_shard(m); !verr.empty()) return verr;
    engram_path_ = m.engram_path;
    engram_offset_ = m.engram_offset;
    engram_rows_ = m.engram_rows;
    columns_ = m.geo.engram_heads;
    row_bytes_ = m.engram_row_bytes;
    next_prefetch_hits_ = 0;
    recovered_errors_ = 0;
    if (const char* fe = std::getenv("STRATA_HY4_ENGRAM_FAULT_ONCE"); fe != nullptr && *fe != '\0' && std::atoi(fe) != 0)
        fault_once_armed_ = true;
    std::string err;
    if (!hy4_flash::engram_token_map_load_or_gguf(pack_dir, m.shard1_path, token_map_, err)) return err;

    // Direct, not the mapping.  `EngramRows::open` is ALWAYS O_DIRECT through `PleReader` - the mode in
    // `engram_io.hpp` (STRATA_HY4_FLASH_ENGRAM_IO, default mmap) only tells the CUDA engine which of its two paths to
    // take, and this engine has no mapping path at all.  The variable is set anyway, before the first query (it is
    // cached in a function-local static), so that anything shared which asks agrees with what is really happening.
    ::setenv("STRATA_HY4_FLASH_ENGRAM_IO", "direct", 1);
    const bool direct_declared = hy4_flash::engram_io_mode() == hy4_flash::EngramIo::Direct;

    for (const hy4_flash::EngramTable& t : m.geo.engram_tables) {
        Table* e = new Table();
        e->block_id = t.block_id;
        e->pool_slot = (int) tables_.size();
        e->p.ngram_size = m.geo.engram_ngram_size;
        e->p.heads_per_ngram = m.geo.engram_heads_per_ngram;
        e->p.columns = m.geo.engram_heads;
        e->p.pad_token = m.geo.engram_pad_token;
        e->p.multipliers = t.multipliers;
        e->p.primes = t.head_bucket_counts;
        e->p.offsets = t.head_offsets;
        e->p.token_map = token_map_.data();
        e->p.token_map_len = (int64_t) token_map_.size();
        if (!e->p.check(err)) { delete e; return "Engram block " + std::to_string(t.block_id) + ": " + err; }
        // One reader per table, so the four reads really are independent and `join(block)` waits for its own
        // table only.  They are opened on the WHOLE merged tensor (the row ids the hash gives are global across
        // the four tables - geometry.hpp's EngramTable warns about that), so every reader sees every row.
        if (!e->reader.open(m.engram_path, m.engram_offset, m.engram_rows, row_bytes_, err)) {
            delete e;
            return "Engram block " + std::to_string(t.block_id) + ": " + err;
        }
        tables_.push_back(e);
    }
    delete pool_;
    pool_ = new v2::EngramThreadPool(std::max(1, (int) tables_.size()));
    if (!direct_declared)
        std::fprintf(stderr, "strata_hy4_flash_metal: STRATA_HY4_FLASH_ENGRAM_IO was already read as mmap before the Engram tables "
                             "were opened; the reads are O_DIRECT regardless (engram_io.cpp: EngramRows::open)\n");
    return {};
}

void EngramSupply::cancel_prefetch() {
    for (Table* t : tables_) {
        if (t->next->running) {
            if (pool_) pool_->wait(t->pool_slot);
            t->next->running = false;
        }
        t->next->armed = false;
        t->next->joined = false;
        t->next->p0_tag = -1;
        t->next->n_tok_tag = 0;
        t->next->token_hash = 0;
        t->next->err.clear();
    }
}

std::string EngramSupply::prefetch_next(const int32_t* tokens, const int32_t* pos, const int32_t* prev,
                                        int n_tok, int p0_tag) {
    if (tables_.empty() || n_tok <= 0 || p0_tag < 0 || pool_ == nullptr) return {};
    // Only launch next-chunk prefetch after all current-chunk jobs finished on pool_!
    join_all();
    cancel_prefetch();

    const uint64_t thash = hash_engram_tokens(tokens, n_tok, p0_tag);
    std::string err;
    std::vector<uint8_t> ple_zero((size_t) n_tok, 0);
    constexpr int32_t kImagePadTok = 120120;
    constexpr int32_t kVideoPadTok = 120124;
    for (int i = 0; i < n_tok; ++i) {
        const int32_t tk = tokens[i];
        if (tk == kImagePadTok || tk == kVideoPadTok || tk == 120002) ple_zero[(size_t) i] = 1;
    }
    for (Table* t : tables_) {
        for (int i = 0; i < n_tok; ++i)
            if ((int64_t) tokens[i] == t->p.pad_token) ple_zero[(size_t) i] = 1;
        if (!hy4_flash::engram_row_ids(t->p, tokens, pos, prev, ple_zero.data(), n_tok,
                                       t->next->ids, t->next->valid, err)) {
            cancel_prefetch();
            return "Engram prefetch block " + std::to_string(t->block_id) + ": " + err;
        }
        t->next->rows.assign(t->next->ids.size() * (size_t) row_bytes_, 0);
        t->next->err.clear();
        t->next->joined = false;
        t->next->running = true;
        t->next->armed = true;
        t->next->p0_tag = p0_tag;
        t->next->n_tok_tag = n_tok;
        t->next->token_hash = thash;
        t->next->t_issue = now_us();
        Table* raw = t;
        pool_->submit(raw->pool_slot, [this, raw, slot = raw->next] {
            std::string e;
            if (!raw->reader.gather(slot->ids.data(), slot->ids.size(), slot->rows.data(), e)) {
                // X12: recover from transient PleReader failure cleanly (reopen + 1 retry)
                std::string rerr;
                if (reopen_table_reader(raw, rerr)) {
                    std::string e2;
                    if (raw->reader.gather(slot->ids.data(), slot->ids.size(), slot->rows.data(), e2)) {
                        ++recovered_errors_;
                        return;
                    }
                    e = e2;
                    reopen_table_reader(raw, rerr);   // leave healthy for subsequent requests
                }
                slot->err = e;
            }
        });
    }
    return {};
}

std::string EngramSupply::issue(const int32_t* tokens, const int32_t* pos, const int32_t* prev,
                                int n_tok, int p0_tag) {
    // X5: Fast O(1) adoption when prefetch_next() already launched/completed this exact chunk!
    if (p0_tag >= 0 && !tables_.empty()) {
        const uint64_t thash = hash_engram_tokens(tokens, n_tok, p0_tag);
        bool all_match = true;
        for (const Table* t : tables_) {
            if (!t->next->armed || t->next->p0_tag != p0_tag || t->next->n_tok_tag != n_tok ||
                t->next->token_hash != thash) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            // Ensure current slot isn't running (it must already be joined before prefetch_next ran)
            for (Table* t : tables_) {
                if (t->cur->running) {
                    pool_->wait(t->pool_slot);
                    t->cur->running = false;
                    t->cur->joined = true;
                }
                std::swap(t->cur, t->next);
                t->next->armed = false;
                t->next->running = false;
                t->next->joined = false;
                t->next->p0_tag = -1;
                t->next->n_tok_tag = 0;
                t->next->token_hash = 0;
            }
            n_tok_ = n_tok;
            ++next_prefetch_hits_;
            ++tm_.windows;
            return {};
        }
    }

    // Discard any mismatched prefetch before starting a fresh read
    cancel_prefetch();

    // THE PREVIOUS WINDOW'S TAIL, charged where it belongs.  `join_all` here is not this window's work: it is a
    // reader of the last window that has not finished, so its time goes to `tail_us` (engram.h: Timing).
    const double t_tail = now_us();
    join_all();   // a caller cannot have two windows in flight: the buffers below are one window's
    tm_.tail_us += now_us() - t_tail;
    const double t_hash = now_us();
    n_tok_ = n_tok;
    std::string err;
    std::vector<uint8_t> ple_zero((size_t) std::max(0, n_tok), 0);
    // PR #50903 / FlashEngram parity: zero engram_output at image_pad (120120), video_pad (120124), and
    // ple_pad (120002 / pad_token) while leaving 120120/120124 intact inside `prev` n-gram history.
    constexpr int32_t kImagePadTok = 120120;
    constexpr int32_t kVideoPadTok = 120124;
    for (int i = 0; i < n_tok; ++i) {
        const int32_t tk = tokens[i];
        if (tk == kImagePadTok || tk == kVideoPadTok || tk == 120002) ple_zero[(size_t) i] = 1;
    }
    const bool inject_fault_now = fault_once_armed_;
    if (inject_fault_now) fault_once_armed_ = false;

    for (Table* t : tables_) {
        // Also zero if a checkpoint uses a custom pad_token id.
        for (int i = 0; i < n_tok; ++i)
            if ((int64_t) tokens[i] == t->p.pad_token) ple_zero[(size_t) i] = 1;
        // The hash stays on this thread: it is a few hundred multiplications, it is the part that must be
        // bit-exact (engram.hpp lists four ways to get it wrong), and keeping it here means the worker does
        // nothing but read.
        if (!hy4_flash::engram_row_ids(t->p, tokens, pos, prev, ple_zero.empty() ? nullptr : ple_zero.data(), n_tok,
                                       t->cur->ids, t->cur->valid, err))
            return "Engram block " + std::to_string(t->block_id) + ": " + err;
        t->cur->rows.assign(t->cur->ids.size() * (size_t) row_bytes_, 0);
        t->cur->err.clear();
        t->cur->joined = false;
        t->cur->running = true;
        t->cur->armed = true;
        t->cur->p0_tag = p0_tag;
        t->cur->n_tok_tag = n_tok;
        t->cur->t_issue = now_us();
        Table* raw = t;
        const bool fire_fault = inject_fault_now && (raw->pool_slot == 0);
        pool_->submit(raw->pool_slot, [this, raw, slot = raw->cur, fire_fault] {
            std::string e;
            bool ok = !fire_fault &&
                      raw->reader.gather(slot->ids.data(), slot->ids.size(), slot->rows.data(), e);
            if (!ok) {
                if (fire_fault) e = "injected transient Engram read fault (STRATA_HY4_ENGRAM_FAULT_ONCE)";
                // X12: PleReader permanently latches its error state and parks its worker on any read error.
                // Reopen the table's reader cleanly and retry ONCE so transient SSD glitches recover, and even
                // persistent failures never permanently brick subsequent requests!
                std::fprintf(stderr, "strata_hy4_flash_metal: Engram block %d read error (%s); reopening reader and retrying\n",
                             raw->block_id, e.c_str());
                std::string rerr;
                if (reopen_table_reader(raw, rerr)) {
                    std::string e2;
                    if (raw->reader.gather(slot->ids.data(), slot->ids.size(), slot->rows.data(), e2)) {
                        ++recovered_errors_;
                        return;
                    }
                    e = e2;
                    reopen_table_reader(raw, rerr);   // leave fresh open reader for the next request
                }
                slot->err = e;
            }
        });
    }
    tm_.hash_us += now_us() - t_hash;
    ++tm_.windows;
    return {};
}

const uint8_t* EngramSupply::join(int block_id, std::string& err) {
    Table* t = find(block_id);
    if (t == nullptr) { err = "block " + std::to_string(block_id) + " has no Engram table"; return nullptr; }
    if (t->cur->running) {
        const double t0 = now_us();
        pool_->wait(t->pool_slot);
        t->cur->running = false;
        t->cur->joined = true;
        t->wait_us = now_us() - t0;
        tm_.join_us += t->wait_us;
        ++tm_.joins;
    }
    if (!t->cur->joined) { err = "the Engram rows of block " + std::to_string(block_id) + " were never issued"; return nullptr; }
    if (!t->cur->err.empty()) {
        err = t->cur->err;
        t->cur->err.clear();
        return nullptr;
    }
    return t->cur->rows.data();
}

const float* EngramSupply::valid(int block_id) const {
    const Table* t = find(block_id);
    // Deliberately only after the join: a caller that reads the rows before `join` would get zeros, and a caller
    // that reads the mask before `join` would get the previous window's.  Both are silent wrong answers, so the
    // mask is gated on the same handshake as the rows (engram.h's wait-point contract).
    return t != nullptr && t->cur->joined ? t->cur->valid.data() : nullptr;
}

EngramSupply::IoStats EngramSupply::io_stats() const {
    IoStats a;
    double p50 = 0, p99 = 0;
    int n = 0;
    for (const Table* t : tables_) {
        const ngram::ReaderStats* s = t->reader.stats();
        if (s == nullptr) continue;
        a.requests += s->requests;
        a.cache_hits += s->cache_hits;
        a.dedup_rows += s->dedup_rows;
        a.reads += s->reads;
        a.bytes += s->bytes;
        a.wait_us += s->wait_us;
        a.read_us_sum += s->read_us_sum;
        // The percentiles are per reader and cannot be summed; averaged over the tables that have any reads,
        // which is what a window's wait is made of (it waits for all four).
        if (s->reads > 0) {
            p50 += s->percentile(0.50);
            p99 += s->percentile(0.99);
            ++n;
        }
    }
    if (n > 0) { a.p50_us = p50 / n; a.p99_us = p99 / n; }
    return a;
}

double EngramSupply::wait_us(int block_id) const {
    const Table* t = find(block_id);
    return t != nullptr ? t->wait_us : 0.0;
}

// Deliberately NOT charged to Timing::join_us: the only caller inside a window is `issue`, which charges this
// to `tail_us` (it is the previous window's reader, not this window's wait), and the destructor's call is not a
// window at all.  Charging here as well would count the same microseconds twice.
void EngramSupply::join_all() {
    for (Table* t : tables_)
        if (t->cur->running) {
            const double t0 = now_us();
            if (pool_) pool_->wait(t->pool_slot);
            t->cur->running = false;
            t->cur->joined = true;
            t->wait_us = now_us() - t0;
        }
}

}  // namespace strata::hy4_flash
