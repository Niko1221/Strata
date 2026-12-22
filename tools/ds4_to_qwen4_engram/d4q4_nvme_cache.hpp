// d4q4_nvme_cache.hpp - Strict Worst-Case O(1) 4-Way Set-Associative NVMe Q8_0 Engram Cache
// Shared by Qwen4 and Muse-Glimmer DSV4.1 DSE1 N-gram runtimes.
//
// Architecture:
//   - Strict worst-case O(1) lookup, insert, and eviction: every operation touches exactly ONE
//     64-byte cache-line-aligned 4-way set (`Set`), checking 4 keys in constant unrolled time
//     with zero probing loops, zero tombstones, and zero heap allocations on the hot path.
//   - Fixed IEEE-754 binary16 -> float32 subnormal exponent handling + NaN/Inf zero clamp.
//   - Windows zero-seek 64-bit random I/O via CreateFileA + ReadFile(OVERLAPPED) (1 syscall/read,
//     safe for >194 GB GGUF shards, automatic file-size bounds guard).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::d4q4 {

inline constexpr std::uint64_t kDs4L1ByteOffset  = 192ULL;
inline constexpr std::uint64_t kDs4L14ByteOffset = 104449677888ULL;
inline constexpr std::uint64_t kDs4L1RowCount    = 384006168ULL;
inline constexpr std::uint64_t kDs4L14RowCount   = 384016682ULL;
inline constexpr std::size_t   kDs4RowBytesQ8    = 272;  // 8 blocks * (2B fp16 scale + 32B int8)
inline constexpr std::size_t   kDs4HeadDim       = 256;
inline constexpr std::size_t   kDs4Cols          = 24;   // 3 n-gram orders * 8 heads

// Hardened IEEE-754 binary16 -> float32 with exact subnormal handling and NaN/Inf zero guard.
inline float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    std::uint32_t mant = h & 0x03FFU;
    std::uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFU;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        return 0.0f;
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return std::isfinite(f) ? f : 0.0f;
}

inline void dequant_q8_row(const std::uint8_t* __restrict raw272, float* __restrict out256) noexcept {
    for (int b = 0; b < 8; ++b) {
        const std::uint8_t* blk = raw272 + b * 34;
        std::uint16_t h = 0;
        std::memcpy(&h, blk, sizeof(h));
        const float scale = fp16_to_fp32(h);
        const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        float* dst = out256 + b * 32;
        for (int i = 0; i < 32; ++i) {
            dst[i] = static_cast<float>(qs[i]) * scale;
        }
    }
}

// Strict worst-case O(1) 4-way set-associative CLOCK cache storing raw 272B Q8_0 rows.
// One 64-byte cache line holds all 4 keys, 4 slots, 4 ref bits, and the set clock hand.
class NvmeQ8RowCache {
public:
    static constexpr std::size_t kWays = 4;

    struct Stats {
        std::uint64_t lookups = 0;
        std::uint64_t hits = 0;
        std::uint64_t nvme_reads = 0;
        std::uint64_t nvme_bytes = 0;
        std::uint64_t io_errors = 0;
    };

    NvmeQ8RowCache() = default;
    ~NvmeQ8RowCache() { close(); }
    NvmeQ8RowCache(const NvmeQ8RowCache&) = delete;
    NvmeQ8RowCache& operator=(const NvmeQ8RowCache&) = delete;

    void close() noexcept {
#ifdef _WIN32
        if (win_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(win_handle_);
            win_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (file_.is_open()) file_.close();
#endif
        file_size_ = 0;
        max_rows_ = 0;
    }

    bool is_open() const noexcept {
#ifdef _WIN32
        return win_handle_ != INVALID_HANDLE_VALUE;
#else
        return file_.is_open();
#endif
    }

    bool init(const std::string& shard3_path, std::uint64_t layer_offset, std::size_t cap_rows) {
        close();
        layer_offset_ = layer_offset;
        stats_ = {};

#ifdef _WIN32
        win_handle_ = CreateFileA(
            shard3_path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (win_handle_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(win_handle_, &fsz) || fsz.QuadPart <= 0) {
            close();
            return false;
        }
        file_size_ = static_cast<std::uint64_t>(fsz.QuadPart);
#else
        file_.open(shard3_path, std::ios::binary | std::ios::ate);
        if (!file_) return false;
        const auto pos = file_.tellg();
        if (pos <= 0) {
            close();
            return false;
        }
        file_size_ = static_cast<std::uint64_t>(pos);
#endif
        if (file_size_ <= layer_offset_) {
            close();
            return false;
        }
        max_rows_ = (file_size_ - layer_offset_) / kDs4RowBytesQ8;

        if (cap_rows > 0) {
            // Round number of 4-way sets up to a power of 2 for single-cycle bitmask indexing.
            std::size_t n_sets = 64;
            const std::size_t want_sets = (cap_rows + kWays - 1) / kWays;
            while (n_sets < want_sets) n_sets <<= 1;
            set_mask_ = n_sets - 1;
            cap_rows_ = n_sets * kWays;
            sets_.assign(n_sets, Set{});
            for (std::size_t s = 0; s < n_sets; ++s) {
                for (std::size_t w = 0; w < kWays; ++w) {
                    sets_[s].keys[w] = kEmptyKey;
                    sets_[s].ref[w] = 0;
                }
                sets_[s].hand = 0;
            }
            raw_pool_.resize(cap_rows_ * kDs4RowBytesQ8);
        } else {
            cap_rows_ = 0;
            set_mask_ = 0;
            sets_.clear();
            raw_pool_.clear();
        }
        return true;
    }

    void reset_stats() noexcept { stats_ = {}; }
    const Stats& stats() const noexcept { return stats_; }
    std::size_t capacity_bytes() const noexcept { return raw_pool_.size(); }

    // Strict O(1) lookup + zero-seek 64-bit read for a single Q8_0 row.
    bool fetch_row(std::int64_t rid, float* __restrict out256) noexcept {
        ++stats_.lookups;
        if (!is_open() || rid < 0 || static_cast<std::uint64_t>(rid) >= max_rows_) {
            std::memset(out256, 0, kDs4HeadDim * sizeof(float));
            return false;
        }
        const std::uint64_t urid = static_cast<std::uint64_t>(rid);
        if (cap_rows_ > 0) {
            const std::uint8_t* cached = lookup_o1(urid);
            if (cached != nullptr) {
                ++stats_.hits;
                dequant_q8_row(cached, out256);
                return true;
            }
        }
        std::uint8_t tmp_row[kDs4RowBytesQ8];
        if (!read_raw_row(urid, tmp_row)) {
            ++stats_.io_errors;
            std::memset(out256, 0, kDs4HeadDim * sizeof(float));
            return false;
        }
        ++stats_.nvme_reads;
        stats_.nvme_bytes += kDs4RowBytesQ8;
        if (cap_rows_ > 0) {
            const std::uint8_t* dst = insert_o1(urid, tmp_row);
            dequant_q8_row(dst, out256);
        } else {
            dequant_q8_row(tmp_row, out256);
        }
        return true;
    }

    // Strict O(1) per-column lookup + seek-sorted miss read for 24 Q8_0 rows.
    bool fetch_token(const std::int64_t row_ids[kDs4Cols], float* __restrict out6144) noexcept {
        if (!is_open()) {
            std::memset(out6144, 0, kDs4Cols * kDs4HeadDim * sizeof(float));
            return false;
        }
        std::array<int, kDs4Cols> miss_idx{};
        int n_miss = 0;

        for (int c = 0; c < static_cast<int>(kDs4Cols); ++c) {
            const std::int64_t rid = row_ids[c];
            ++stats_.lookups;
            if (rid < 0 || static_cast<std::uint64_t>(rid) >= max_rows_) {
                std::memset(out6144 + c * kDs4HeadDim, 0, kDs4HeadDim * sizeof(float));
                continue;
            }
            if (cap_rows_ > 0) {
                const std::uint8_t* cached = lookup_o1(static_cast<std::uint64_t>(rid));
                if (cached != nullptr) {
                    ++stats_.hits;
                    dequant_q8_row(cached, out6144 + c * kDs4HeadDim);
                    continue;
                }
            }
            miss_idx[n_miss++] = c;
        }

        if (n_miss == 0) return true;

        std::sort(miss_idx.begin(), miss_idx.begin() + n_miss,
                  [&](int a, int b) { return row_ids[a] < row_ids[b]; });

        std::uint8_t tmp_row[kDs4RowBytesQ8];
        bool all_ok = true;
        for (int m = 0; m < n_miss; ++m) {
            const int c = miss_idx[m];
            const std::uint64_t rid = static_cast<std::uint64_t>(row_ids[c]);
            if (!read_raw_row(rid, tmp_row)) {
                ++stats_.io_errors;
                std::memset(out6144 + c * kDs4HeadDim, 0, kDs4HeadDim * sizeof(float));
                all_ok = false;
                continue;
            }
            ++stats_.nvme_reads;
            stats_.nvme_bytes += kDs4RowBytesQ8;
            if (cap_rows_ > 0) {
                const std::uint8_t* dst = insert_o1(rid, tmp_row);
                dequant_q8_row(dst, out6144 + c * kDs4HeadDim);
            } else {
                dequant_q8_row(tmp_row, out6144 + c * kDs4HeadDim);
            }
        }
        return all_ok;
    }

private:
    static constexpr std::uint64_t kEmptyKey = ~0ULL;

    // 40 bytes per set (fits inside a single 64-byte CPU cache line).
    struct alignas(64) Set {
        std::uint64_t keys[kWays];  // 32 bytes
        std::uint8_t  ref[kWays];   // 4 bytes
        std::uint8_t  hand;         // 1 byte
        std::uint8_t  pad[27];      // pad to 64 bytes
    };
    static_assert(sizeof(Set) == 64);

    static inline std::size_t hash64(std::uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }

    // Strict worst-case O(1): exactly 4 key comparisons in one 64-byte cache line.
    inline const std::uint8_t* lookup_o1(std::uint64_t key) noexcept {
        const std::size_t s_idx = hash64(key) & set_mask_;
        Set& s = sets_[s_idx];
        const std::size_t base_slot = s_idx * kWays;
        if (s.keys[0] == key) { s.ref[0] = 1; return raw_pool_.data() + (base_slot + 0) * kDs4RowBytesQ8; }
        if (s.keys[1] == key) { s.ref[1] = 1; return raw_pool_.data() + (base_slot + 1) * kDs4RowBytesQ8; }
        if (s.keys[2] == key) { s.ref[2] = 1; return raw_pool_.data() + (base_slot + 2) * kDs4RowBytesQ8; }
        if (s.keys[3] == key) { s.ref[3] = 1; return raw_pool_.data() + (base_slot + 3) * kDs4RowBytesQ8; }
        return nullptr;
    }

    // Strict worst-case O(1): bounded 4-way CLOCK replacement within a single 64-byte set.
    inline const std::uint8_t* insert_o1(std::uint64_t key, const std::uint8_t* raw272) noexcept {
        const std::size_t s_idx = hash64(key) & set_mask_;
        Set& s = sets_[s_idx];
        // Prefer an empty way if available (at most 4 checks)
        std::size_t victim = kWays;
        for (std::size_t w = 0; w < kWays; ++w) {
            if (s.keys[w] == kEmptyKey || s.keys[w] == key) {
                victim = w;
                break;
            }
        }
        // Bounded CLOCK sweep: at most 2 * kWays = 8 constant steps
        if (victim == kWays) {
            std::uint8_t h = s.hand & 3U;
            for (int step = 0; step < 8; ++step) {
                if (s.ref[h] == 0U) {
                    victim = h;
                    s.hand = static_cast<std::uint8_t>((h + 1U) & 3U);
                    break;
                }
                s.ref[h] = 0U;
                h = static_cast<std::uint8_t>((h + 1U) & 3U);
            }
            if (victim == kWays) {
                victim = h;
                s.hand = static_cast<std::uint8_t>((h + 1U) & 3U);
            }
        }
        s.keys[victim] = key;
        s.ref[victim] = 1U;
        std::uint8_t* dst = raw_pool_.data() + (s_idx * kWays + victim) * kDs4RowBytesQ8;
        std::memcpy(dst, raw272, kDs4RowBytesQ8);
        return dst;
    }

    bool read_raw_row(std::uint64_t rid, std::uint8_t* dst272) noexcept {
        const std::uint64_t pos = layer_offset_ + rid * kDs4RowBytesQ8;
        if (pos + kDs4RowBytesQ8 > file_size_) return false;
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD got = 0;
        if (!ReadFile(win_handle_, dst272, static_cast<DWORD>(kDs4RowBytesQ8), &got, &ov)) {
            return false;
        }
        return got == static_cast<DWORD>(kDs4RowBytesQ8);
#else
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
        file_.read(reinterpret_cast<char*>(dst272), kDs4RowBytesQ8);
        return static_cast<bool>(file_);
#endif
    }

#ifdef _WIN32
    HANDLE win_handle_ = INVALID_HANDLE_VALUE;
#else
    std::ifstream file_;
#endif
    std::uint64_t file_size_ = 0;
    std::uint64_t max_rows_ = 0;
    std::uint64_t layer_offset_ = 0;
    std::size_t cap_rows_ = 0;
    std::size_t set_mask_ = 0;
    std::vector<Set> sets_;
    std::vector<std::uint8_t> raw_pool_;
    Stats stats_;
};

}  // namespace strata::d4q4
