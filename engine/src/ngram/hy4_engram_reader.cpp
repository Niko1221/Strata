// src/ngram/hy4_engram_reader.cpp - 4-Module Native 8-Bit Engram (PLE) Reader for Hy4-Flash
#include "strata/ngram/hy4_engram_reader.hpp"
#include "strata/artifact/strata_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::ngram {
namespace {

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

struct Fp8E4M3Lut {
    float v[256]{};
    Fp8E4M3Lut() {
        for (int b = 0; b < 256; ++b) {
            const int sign = (b >> 7) & 1;
            const int exp  = (b >> 3) & 0xF;
            const int man  = b & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man) / 8.0f, -6);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;  // NaN guard
            } else {
                val = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
            }
            v[b] = sign ? -val : val;
        }
    }
};
const Fp8E4M3Lut kFp8Lut{};

struct Sha256ReaderCtx {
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
        for (int i = 16; i < 64; ++i)
            w[i] = w[i-16] + (rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3)) + w[i-7] + (rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10));
        uint32_t a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],f=s[5],g=s[6],h=s[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^((~e)&g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
    }
    void update(const uint8_t* data, size_t n) {
        bits += (uint64_t)n * 8u;
        if (len) {
            const size_t t = std::min(64u - len, n);
            std::memcpy(buf + len, data, t);
            len += t; data += t; n -= t;
            if (len == 64) { compress(buf); len = 0; }
        }
        while (n >= 64) { compress(data); data += 64; n -= 64; }
        if (n) { std::memcpy(buf, data, n); len = n; }
    }
    std::string hex() {
        buf[len++] = 0x80u;
        if (len > 56) { std::memset(buf + len, 0, 64 - len); compress(buf); len = 0; }
        std::memset(buf + len, 0, 56 - len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
        compress(buf);
        static constexpr char H[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) out[i*8+j] = H[(s[i] >> (28 - 4*j)) & 0xFu];
        return out;
    }
};

bool verify_gguf_shard2_reader(std::FILE* fp, uint64_t& data_start_out, uint64_t& rows_out, std::string& err) {
#if defined(_WIN32)
    _fseeki64(fp, 0, SEEK_END);
    const uint64_t fsz = (uint64_t)_ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);
#else
    fseeko(fp, 0, SEEK_END);
    const uint64_t fsz = (uint64_t)ftello(fp);
    fseeko(fp, 0, SEEK_SET);
#endif
    if (fsz != HY41_SHARD2_EXACT_BYTES) {
        err = "Unexpected GGUF Shard-2 size: " + std::to_string(fsz);
        return false;
    }
    auto rd = [&](void* dst, size_t n) { return std::fread(dst, 1, n, fp) == n; };
    char mg[4]{}; uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (!rd(mg, 4) || std::memcmp(mg, "GGUF", 4) != 0 || !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8) || nt != 1) {
        err = "Invalid GGUF Shard-2 header";
        return false;
    }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = 0; uint32_t vt = 0;
        if (!rd(&kl, 8) || kl > 4096) { err = "Bad Shard-2 KV"; return false; }
        std::string k((size_t)kl, '\0');
        if (kl && !rd(&k[0], (size_t)kl)) return false;
        if (!rd(&vt, 4)) return false;
        if (k == "general.alignment" && vt == 4) { uint32_t a = 32; if (!rd(&a, 4)) return false; align = a ? a : 32; }
        else if (vt == 8) { uint64_t sl = 0; if (!rd(&sl, 8)) return false; std::vector<char> s((size_t)sl); if (sl && !rd(s.data(), (size_t)sl)) return false; }
        else { size_t es = (vt <= 1 || vt == 7) ? 1 : (vt <= 3 ? 2 : (vt <= 6 ? 4 : 8)); uint8_t tmp[8]; if (!rd(tmp, es)) return false; }
    }
    uint64_t nl = 0; uint32_t ndim = 0, gtype = 0; uint64_t dims[4]{}, roff = 0;
    if (!rd(&nl, 8) || nl > 256) return false;
    std::string tname((size_t)nl, '\0');
    if (!rd(&tname[0], (size_t)nl) || !rd(&ndim, 4) || ndim != 2) return false;
    if (!rd(&dims[0], 8) || !rd(&dims[1], 8) || !rd(&gtype, 4) || !rd(&roff, 8)) return false;
    if (tname != "per_layer_token_embd.weight" || gtype != 43 || dims[0] != HY4_ENGRAM_ROW_DIM) {
        err = "Shard-2 tensor must be per_layer_token_embd.weight [96, N] F8_E4M3(43)";
        return false;
    }
#if defined(_WIN32)
    const uint64_t pos = (uint64_t)_ftelli64(fp);
#else
    const uint64_t pos = (uint64_t)ftello(fp);
#endif
    data_start_out = ((pos + align - 1u) & ~(align - 1u)) + roff;
    rows_out = dims[1];

    // Strict full SHA-256 verification (rejects Hy4.0 same-size shard!)
    if (!std::getenv("HY4_ENGRAM_SKIP_SHA256") || std::getenv("HY4_ENGRAM_SKIP_SHA256")[0] != '1') {
        seek_abs(fp, 0);
        std::vector<uint8_t> buf(4u << 20);
        Sha256ReaderCtx sha;
        for (;;) {
            const size_t n = std::fread(buf.data(), 1, buf.size(), fp);
            if (n > 0) sha.update(buf.data(), n);
            if (n < buf.size()) break;
        }
        const std::string got = sha.hex();
        if (got == HY40_SHARD2_SHA256) {
            err = "REJECTED Hy4.0 Engram Shard 2 (SHA-256 " + got + "); expected Hy4.1 " + std::string(HY41_SHARD2_SHA256);
            return false;
        }
        if (got != HY41_SHARD2_SHA256) {
            err = "Shard-2 Engram SHA-256 mismatch: got " + got + ", expected " + std::string(HY41_SHARD2_SHA256);
            return false;
        }
    }
    return true;
}

}  // namespace

float Hy4EngramReader::fp8_e4m3_to_f32(uint8_t b) noexcept {
    return kFp8Lut.v[b];
}

void Hy4EngramReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    gguf_fp8_ = false;
    row_bytes_ = HY4_ENGRAM_ROW_BYTES;
    gguf_data_start_ = 0;
    total_rows_ = 0;
    seed_index_.clear();
    seed_rows_.clear();
    lru_keys_.clear();
    lru_ref_.clear();
    lru_data_.clear();
    lru_map_.clear();
    lru_cap_ = 0;
    lru_clock_ = 0;
}

bool Hy4EngramReader::open(
    const std::string& shard_path,
    const uint8_t* section2_seed,
    size_t section2_bytes,
    size_t lru_capacity_rows,
    std::string& err) {
    close();

    // Auto-detect GGUF Shard-2 FP8 E4M3 vs legacy .strata EngramShard
    bool is_gguf = false;
    {
        std::FILE* pf = std::fopen(shard_path.c_str(), "rb");
        if (!pf) { err = "Failed to open Engram shard: " + shard_path; return false; }
        char mg[4]{};
        is_gguf = (std::fread(mg, 1, 4, pf) == 4 && std::memcmp(mg, "GGUF", 4) == 0);
        std::fclose(pf);
    }
    if (is_gguf) {
        fp_ = std::fopen(shard_path.c_str(), "rb");
        if (!fp_) { err = "Failed to open Engram shard: " + shard_path; return false; }
        if (!verify_gguf_shard2_reader(fp_, gguf_data_start_, total_rows_, err)) { close(); return false; }
        gguf_fp8_ = true;
        row_bytes_ = HY4_ENGRAM_ROW_BYTES_FP8;
        if (lru_capacity_rows > 0) {
            lru_cap_ = lru_capacity_rows;
            lru_keys_.assign(lru_cap_, UINT64_MAX);
            lru_ref_.assign(lru_cap_, 0);
            lru_data_.resize(lru_cap_ * row_bytes_);
            lru_map_.reserve(lru_cap_);
        }
        return true;
    }

    // Validate shard header & locate Section 4 (4 KiB page-framed Engram table)
    strata::artifact::StrataFileReader hdr_reader;
    if (!hdr_reader.open(shard_path, err)) return false;
    if (hdr_reader.header().profile != strata::artifact::StrataProfile::EngramShard) {
        err = "Expected EngramShard profile in " + shard_path;
        return false;
    }
    sec4_offset_ = hdr_reader.header().sections[4].file_offset;
    std::memcpy(shard_sha256_, hdr_reader.header().sections[4].sha256, 32);
    hdr_reader.close();

    fp_ = std::fopen(shard_path.c_str(), "rb");
    if (!fp_) {
        err = "Failed to open Engram shard: " + shard_path;
        return false;
    }

    // Parse optional 64 MiB Section 2 static seed table
    if (section2_seed && section2_bytes >= 64 && std::memcmp(section2_seed, "ENGR", 4) == 0) {
        uint32_t fmt_id = 0, n_rows = 0, row_b = 0;
        std::memcpy(&fmt_id, section2_seed + 4, 4);
        std::memcpy(&n_rows, section2_seed + 8, 4);
        std::memcpy(&row_b, section2_seed + 12, 4);
        // Verify seed SHA-256 matches the mounted shard (Cache Hit == Cache Miss invariant!)
        if (fmt_id == 8 && row_b == HY4_ENGRAM_ROW_BYTES &&
            std::memcmp(section2_seed + 16, shard_sha256_, 32) == 0) {
            const size_t idx_bytes = static_cast<size_t>(n_rows) * 12;
            const size_t data_off = ((64 + idx_bytes + 63) / 64) * 64;
            const size_t data_bytes = static_cast<size_t>(n_rows) * HY4_ENGRAM_ROW_BYTES;
            if (data_off + data_bytes <= section2_bytes) {
                seed_index_.resize(n_rows);
                for (uint32_t i = 0; i < n_rows; ++i) {
                    const uint8_t* p = section2_seed + 64 + static_cast<size_t>(i) * 12;
                    std::memcpy(&seed_index_[i].row_id, p, 8);
                    std::memcpy(&seed_index_[i].slot, p + 8, 4);
                }
                seed_rows_.assign(section2_seed + data_off, section2_seed + data_off + data_bytes);
            }
        }
    }

    if (lru_capacity_rows > 0) {
        lru_cap_ = lru_capacity_rows;
        lru_keys_.assign(lru_cap_, UINT64_MAX);
        lru_ref_.assign(lru_cap_, 0);
        lru_data_.resize(lru_cap_ * HY4_ENGRAM_ROW_BYTES);
        lru_map_.reserve(lru_cap_);
    }
    return true;
}

bool Hy4EngramReader::lookup_seed(uint64_t row_id, uint8_t out_raw[HY4_ENGRAM_ROW_BYTES]) const noexcept {
    if (seed_index_.empty()) return false;
    size_t lo = 0, hi = seed_index_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (seed_index_[mid].row_id < row_id) lo = mid + 1;
        else hi = mid;
    }
    if (lo < seed_index_.size() && seed_index_[lo].row_id == row_id) {
        const uint32_t slot = seed_index_[lo].slot;
        std::memcpy(out_raw, seed_rows_.data() + static_cast<size_t>(slot) * HY4_ENGRAM_ROW_BYTES, HY4_ENGRAM_ROW_BYTES);
        return true;
    }
    return false;
}

void Hy4EngramReader::decode_raw_row(const uint8_t raw[HY4_ENGRAM_ROW_BYTES], float* dst96) const noexcept {
    float scale = 0.0f;
    std::memcpy(&scale, raw, 4);
    const int8_t* q = reinterpret_cast<const int8_t*>(raw + 4);
    for (uint32_t i = 0; i < HY4_ENGRAM_ROW_DIM; ++i) {
        dst96[i] = static_cast<float>(q[i]) * scale;
    }
}

bool Hy4EngramReader::fetch_rows_f32(const uint64_t* global_row_ids, size_t n, float* out_f32, std::string& err) {
    if (!fp_) {
        err = "Hy4EngramReader not open";
        return false;
    }
    if (gguf_fp8_) {
        struct MissFp8 { uint64_t p0; uint16_t off0; bool straddle; size_t out_idx; uint64_t row_id; };
        std::vector<MissFp8> misses;
        misses.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t rid = global_row_ids[i];
            if (rid >= total_rows_) { err = "Engram FP8 row id out of range"; return false; }
            ++stats_.total_lookups;
            if (lru_cap_ > 0) {
                auto it = lru_map_.find(rid);
                if (it != lru_map_.end()) {
                    ++stats_.lru_hits;
                    lru_ref_[it->second] = 1;
                    const uint8_t* raw = lru_data_.data() + static_cast<size_t>(it->second) * HY4_ENGRAM_ROW_BYTES_FP8;
                    for (uint32_t j = 0; j < HY4_ENGRAM_ROW_DIM; ++j) out_f32[i * HY4_ENGRAM_ROW_DIM + j] = kFp8Lut.v[raw[j]];
                    continue;
                }
            }
            const uint64_t abs_off = gguf_data_start_ + rid * HY4_ENGRAM_ROW_BYTES_FP8;
            const uint16_t off0 = static_cast<uint16_t>(abs_off & 4095u);
            misses.push_back({abs_off >> 12, off0, (off0 + HY4_ENGRAM_ROW_BYTES_FP8) > HY4_ENGRAM_PAGE_BYTES, i, rid});
        }
        if (misses.empty()) return true;
        std::sort(misses.begin(), misses.end(), [](const MissFp8& a, const MissFp8& b) { return a.p0 < b.p0; });
        uint8_t page0[HY4_ENGRAM_PAGE_BYTES]{}, page1[HY4_ENGRAM_PAGE_BYTES]{};
        uint64_t cur_p0 = UINT64_MAX, cur_p1 = UINT64_MAX;
        auto load_page = [&](uint64_t pid, uint8_t* dst, uint64_t& tag) -> bool {
            if (tag == pid) return true;
            if (!seek_abs(fp_, pid * HY4_ENGRAM_PAGE_BYTES)) return false;
            const size_t got = std::fread(dst, 1, HY4_ENGRAM_PAGE_BYTES, fp_);
            if (got == 0) return false;
            if (got < HY4_ENGRAM_PAGE_BYTES) std::memset(dst + got, 0, HY4_ENGRAM_PAGE_BYTES - got);
            tag = pid;
            ++stats_.ssd_page_reads;
            stats_.ssd_bytes_read += HY4_ENGRAM_PAGE_BYTES;
            return true;
        };
        uint8_t row[HY4_ENGRAM_ROW_BYTES_FP8];
        for (const auto& m : misses) {
            if (!load_page(m.p0, page0, cur_p0)) { err = "Engram FP8 4 KiB read failed"; return false; }
            if (!m.straddle) {
                std::memcpy(row, page0 + m.off0, HY4_ENGRAM_ROW_BYTES_FP8);
            } else {
                const size_t first = HY4_ENGRAM_PAGE_BYTES - m.off0;
                if (!load_page(m.p0 + 1, page1, cur_p1)) { err = "Engram FP8 straddle read failed"; return false; }
                std::memcpy(row, page0 + m.off0, first);
                std::memcpy(row + first, page1, HY4_ENGRAM_ROW_BYTES_FP8 - first);
            }
            for (uint32_t j = 0; j < HY4_ENGRAM_ROW_DIM; ++j) out_f32[m.out_idx * HY4_ENGRAM_ROW_DIM + j] = kFp8Lut.v[row[j]];
            if (lru_cap_ > 0 && lru_map_.find(m.row_id) == lru_map_.end()) {
                while (lru_ref_[lru_clock_]) { lru_ref_[lru_clock_] = 0; lru_clock_ = (lru_clock_ + 1) % lru_cap_; }
                const uint32_t slot = static_cast<uint32_t>(lru_clock_);
                if (lru_keys_[slot] != UINT64_MAX) lru_map_.erase(lru_keys_[slot]);
                lru_keys_[slot] = m.row_id;
                lru_ref_[slot] = 1;
                std::memcpy(lru_data_.data() + static_cast<size_t>(slot) * HY4_ENGRAM_ROW_BYTES_FP8, row, HY4_ENGRAM_ROW_BYTES_FP8);
                lru_map_.emplace(m.row_id, slot);
                lru_clock_ = (lru_clock_ + 1) % lru_cap_;
            }
        }
        return true;
    }
    struct Miss {
        uint64_t page_id;
        uint32_t in_page;
        size_t   out_idx;
        uint64_t row_id;
    };
    std::vector<Miss> misses;
    misses.reserve(n);
    uint8_t tmp[HY4_ENGRAM_ROW_BYTES];

    for (size_t i = 0; i < n; ++i) {
        const uint64_t rid = global_row_ids[i];
        ++stats_.total_lookups;
        if (lookup_seed(rid, tmp)) {
            ++stats_.seed_hits;
            decode_raw_row(tmp, out_f32 + i * HY4_ENGRAM_ROW_DIM);
            continue;
        }
        if (lru_cap_ > 0) {
            auto it = lru_map_.find(rid);
            if (it != lru_map_.end()) {
                ++stats_.lru_hits;
                lru_ref_[it->second] = 1;
                decode_raw_row(lru_data_.data() + static_cast<size_t>(it->second) * HY4_ENGRAM_ROW_BYTES,
                               out_f32 + i * HY4_ENGRAM_ROW_DIM);
                continue;
            }
        }
        misses.push_back({rid / HY4_ENGRAM_ROWS_PER_PAGE,
                          static_cast<uint32_t>(rid % HY4_ENGRAM_ROWS_PER_PAGE),
                          i, rid});
    }

    if (misses.empty()) return true;

    // Sort misses by physical 4 KiB page for sequential/deduplicated NVMe reads
    std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.page_id < b.page_id; });

    uint8_t page_buf[HY4_ENGRAM_PAGE_BYTES];
    uint64_t cur_page = UINT64_MAX;

    for (const auto& m : misses) {
        if (m.page_id != cur_page) {
            if (!seek_abs(fp_, sec4_offset_ + m.page_id * HY4_ENGRAM_PAGE_BYTES) ||
                std::fread(page_buf, 1, HY4_ENGRAM_PAGE_BYTES, fp_) != HY4_ENGRAM_PAGE_BYTES) {
                err = "Engram SSD 4 KiB page read failed at page " + std::to_string(m.page_id);
                return false;
            }
            cur_page = m.page_id;
            ++stats_.ssd_page_reads;
            stats_.ssd_bytes_read += HY4_ENGRAM_PAGE_BYTES;
        }
        const uint8_t* raw_row = page_buf + static_cast<size_t>(m.in_page) * HY4_ENGRAM_ROW_BYTES;
        decode_raw_row(raw_row, out_f32 + m.out_idx * HY4_ENGRAM_ROW_DIM);

        // Insert into clock-eviction LRU
        if (lru_cap_ > 0 && lru_map_.find(m.row_id) == lru_map_.end()) {
            while (lru_ref_[lru_clock_]) {
                lru_ref_[lru_clock_] = 0;
                lru_clock_ = (lru_clock_ + 1) % lru_cap_;
            }
            const uint32_t slot = static_cast<uint32_t>(lru_clock_);
            if (lru_keys_[slot] != UINT64_MAX) lru_map_.erase(lru_keys_[slot]);
            lru_keys_[slot] = m.row_id;
            lru_ref_[slot] = 1;
            std::memcpy(lru_data_.data() + static_cast<size_t>(slot) * HY4_ENGRAM_ROW_BYTES, raw_row, HY4_ENGRAM_ROW_BYTES);
            lru_map_.emplace(m.row_id, slot);
            lru_clock_ = (lru_clock_ + 1) % lru_cap_;
        }
    }
    return true;
}

}  // namespace strata::ngram
