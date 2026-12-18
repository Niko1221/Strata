// d4q4_nvme_cache.hpp - C++20 Allocation-Free NVMe Q8_0 Engram Row Cache + Dequantizer
// Pairs directly with d4q4_loader.hpp for Strata single-workstation SSD+RAM/VRAM serving.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "d4q4_loader.hpp"

namespace strata::d4q4 {

inline constexpr std::uint64_t kDs4L1ByteOffset  = 192ULL;
inline constexpr std::uint64_t kDs4L14ByteOffset = 104449677888ULL;
inline constexpr std::size_t   kDs4RowBytesQ8    = 272;  // 8 blocks * (2B fp16 scale + 32B int8)
inline constexpr std::size_t   kDs4HeadDim       = 256;
inline constexpr std::size_t   kDs4Cols          = 24;   // 3 n-gram orders * 8 heads

// IEEE 754 binary16 -> float32 (branchless-friendly exact conversion for Q8_0 block scales).
inline float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    std::uint32_t exp = (h >> 10) & 0x1FU;
    std::uint32_t mant = h & 0x03FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void dequant_q8_row(const std::uint8_t* raw272, float* out256) noexcept {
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

// Fixed-capacity open-addressing hash map + CLOCK ring buffer storing raw 272B Q8_0 rows.
// Zero heap allocations on the hot path (fetch_token).
class NvmeQ8RowCache {
public:
    struct Stats {
        std::uint64_t lookups = 0;
        std::uint64_t hits = 0;
        std::uint64_t nvme_reads = 0;
        std::uint64_t nvme_bytes = 0;
    };

    bool init(const std::string& shard3_path, std::uint64_t layer_offset, std::size_t cap_rows) {
        layer_offset_ = layer_offset;
        cap_rows_ = cap_rows;
        clock_hand_ = 0;
        stats_ = {};

        file_.open(shard3_path, std::ios::binary);
        if (!file_) return false;

        if (cap_rows_ > 0) {
            // Table size = next power of 2 >= 2 * cap_rows (load factor <= 0.5)
            std::size_t sz = 1024;
            while (sz < cap_rows_ * 2) sz <<= 1;
            hash_mask_ = sz - 1;
            ht_keys_.assign(sz, kEmptyKey);
            ht_slots_.assign(sz, 0);
            slot_keys_.assign(cap_rows_, kEmptyKey);
            ref_bits_.assign(cap_rows_, 0);
            raw_pool_.resize(cap_rows_ * kDs4RowBytesQ8);
        }
        return true;
    }

    void reset_stats() noexcept { stats_ = {}; }
    const Stats& stats() const noexcept { return stats_; }
    std::size_t capacity_bytes() const noexcept { return raw_pool_.size(); }

    // Fetch 24 Q8_0 rows for one token and dequantize into out6144 (zero allocations).
    bool fetch_token(const std::int64_t row_ids[kDs4Cols], float* out6144) {
        std::array<int, kDs4Cols> miss_idx{};
        int n_miss = 0;

        for (int c = 0; c < static_cast<int>(kDs4Cols); ++c) {
            const std::int64_t rid = row_ids[c];
            ++stats_.lookups;
            if (rid < 0) {
                std::memset(out6144 + c * kDs4HeadDim, 0, kDs4HeadDim * sizeof(float));
                continue;
            }
            if (cap_rows_ > 0) {
                const std::uint32_t slot = find_slot(static_cast<std::uint64_t>(rid));
                if (slot != kInvalidSlot) {
                    ++stats_.hits;
                    ref_bits_[slot] = 1;
                    dequant_q8_row(raw_pool_.data() + static_cast<std::size_t>(slot) * kDs4RowBytesQ8,
                                   out6144 + c * kDs4HeadDim);
                    continue;
                }
            }
            miss_idx[n_miss++] = c;
        }

        if (n_miss == 0) return true;

        // Sort misses by ascending row ID to minimize NVMe seek distance.
        std::sort(miss_idx.begin(), miss_idx.begin() + n_miss,
                  [&](int a, int b) { return row_ids[a] < row_ids[b]; });

        std::uint8_t tmp_row[kDs4RowBytesQ8];
        for (int m = 0; m < n_miss; ++m) {
            const int c = miss_idx[m];
            const std::uint64_t rid = static_cast<std::uint64_t>(row_ids[c]);
            const std::uint64_t pos = layer_offset_ + rid * kDs4RowBytesQ8;
            file_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
            file_.read(reinterpret_cast<char*>(tmp_row), kDs4RowBytesQ8);
            if (!file_) return false;
            ++stats_.nvme_reads;
            stats_.nvme_bytes += kDs4RowBytesQ8;

            if (cap_rows_ > 0) {
                const std::uint32_t slot = insert_clock(rid, tmp_row);
                dequant_q8_row(raw_pool_.data() + static_cast<std::size_t>(slot) * kDs4RowBytesQ8,
                               out6144 + c * kDs4HeadDim);
            } else {
                dequant_q8_row(tmp_row, out6144 + c * kDs4HeadDim);
            }
        }
        return true;
    }

private:
    static constexpr std::uint64_t kEmptyKey = ~0ULL;
    static constexpr std::uint64_t kTombstone = ~1ULL;
    static constexpr std::uint32_t kInvalidSlot = ~0U;

    static std::size_t hash64(std::uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }

    std::uint32_t find_slot(std::uint64_t key) const noexcept {
        std::size_t idx = hash64(key) & hash_mask_;
        for (;;) {
            const std::uint64_t k = ht_keys_[idx];
            if (k == key) return ht_slots_[idx];
            if (k == kEmptyKey) return kInvalidSlot;
            idx = (idx + 1) & hash_mask_;
        }
    }

    void ht_erase(std::uint64_t key) noexcept {
        std::size_t idx = hash64(key) & hash_mask_;
        for (;;) {
            const std::uint64_t k = ht_keys_[idx];
            if (k == key) {
                ht_keys_[idx] = kTombstone;
                return;
            }
            if (k == kEmptyKey) return;
            idx = (idx + 1) & hash_mask_;
        }
    }

    void ht_insert(std::uint64_t key, std::uint32_t slot) noexcept {
        std::size_t idx = hash64(key) & hash_mask_;
        std::size_t first_tomb = hash_mask_ + 1;
        for (;;) {
            const std::uint64_t k = ht_keys_[idx];
            if (k == key) {
                ht_slots_[idx] = slot;
                return;
            }
            if (k == kTombstone && first_tomb > hash_mask_) {
                first_tomb = idx;
            }
            if (k == kEmptyKey) {
                const std::size_t dst = (first_tomb <= hash_mask_) ? first_tomb : idx;
                ht_keys_[dst] = key;
                ht_slots_[dst] = slot;
                return;
            }
            idx = (idx + 1) & hash_mask_;
        }
    }

    std::uint32_t insert_clock(std::uint64_t key, const std::uint8_t* raw272) noexcept {
        for (;;) {
            const std::uint32_t s = static_cast<std::uint32_t>(clock_hand_);
            clock_hand_ = (clock_hand_ + 1) % cap_rows_;
            if (ref_bits_[s] != 0) {
                ref_bits_[s] = 0;
                continue;
            }
            if (slot_keys_[s] != kEmptyKey) {
                ht_erase(slot_keys_[s]);
            }
            slot_keys_[s] = key;
            ref_bits_[s] = 1;
            std::memcpy(raw_pool_.data() + static_cast<std::size_t>(s) * kDs4RowBytesQ8, raw272, kDs4RowBytesQ8);
            ht_insert(key, s);
            return s;
        }
    }

    std::ifstream file_;
    std::uint64_t layer_offset_ = 0;
    std::size_t cap_rows_ = 0;
    std::size_t hash_mask_ = 0;
    std::size_t clock_hand_ = 0;
    std::vector<std::uint64_t> ht_keys_;
    std::vector<std::uint32_t> ht_slots_;
    std::vector<std::uint64_t> slot_keys_;
    std::vector<std::uint8_t> ref_bits_;
    std::vector<std::uint8_t> raw_pool_;
    Stats stats_;
};

}  // namespace strata::d4q4
