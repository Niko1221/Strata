// SPDX-License-Identifier: MIT
// sy_gguf_tables.cpp - Host-only TU instantiating Strata's canonical cleanroom IQ2/IQ3/IQ4 codebooks.
#include "sy_gguf_tables.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif

namespace hy4s {
namespace gguf_raw_tables {
#include "strata/quant/strata-quant-common.h"
}  // namespace gguf_raw_tables

namespace {

void collect_levels(const uint8_t* bytes, size_t nbytes, uint8_t* out, int expected) {
    bool seen[256] = {};
    int c = 0;
    for (size_t i = 0; i < nbytes; ++i) seen[bytes[i]] = true;
    for (int v = 0; v < 256; ++v) {
        if (seen[v]) {
            if (c < expected) out[c] = static_cast<uint8_t>(v);
            ++c;
        }
    }
}

void build_iq4_xe2_table(uint8_t out[128], const int8_t codebook[16]) {
    std::memset(out, 0, 128);
    unsigned hi[16], used = 0;
    int twin = -1;
    for (int i = 0; i < 16; ++i) {
        hi[i] = static_cast<unsigned>(static_cast<uint8_t>(codebook[i])) >> 4;
        if ((used >> hi[i]) & 1u) {
            if (twin >= 0) {
                std::fprintf(stderr, "[hy4-sycl] IQ4 relabelling expects at most one high-nibble twin\n");
                std::abort();
            }
            twin = i;
        }
        used |= 1u << hi[i];
    }
    unsigned free_n = 0;
    if (used != 0xFFFFu) {
        while ((used >> free_n) & 1u) ++free_n;
    }
    uint32_t low[16];
    for (int i = 0; i < 16; ++i) {
        const unsigned c = (i == twin) ? 0u : (hi[i] ^ free_n);
        low[c] = (static_cast<unsigned>(static_cast<uint8_t>(codebook[i])) & 15u) * 0x11111111u;
        out[72 + i] = static_cast<uint8_t>(c);
        out[88 + c] = static_cast<uint8_t>(i);
    }
    const uint32_t flip = free_n * 0x11111111u;
    const uint32_t fix = (twin >= 0) ? ((free_n ^ hi[twin]) * 0x11111111u) : 0u;
    std::memcpy(out, low, 64);
    std::memcpy(out + 64, &flip, 4);
    std::memcpy(out + 68, &fix, 4);
}

void fill_iq2_xe2(uint8_t* dst, const uint64_t* grid, size_t entries) {
    const size_t gbytes = entries * 8;
    std::memcpy(dst + 64, grid, gbytes);
    uint8_t lv[3] = {};
    collect_levels(dst + 64, gbytes, lv, 3);
    for (int i = 0; i < 3; ++i) std::memset(dst + 4 * i, lv[i], 4);
}

void fill_iq3_xe2(uint8_t* dst, const uint32_t* grid, size_t entries) {
    const size_t gbytes = entries * 4;
    std::memcpy(dst + 128, grid, gbytes);
    uint8_t lv[8] = {};
    collect_levels(dst + 128, gbytes, lv, 8);
    std::memcpy(dst + 104, lv, 8);
}

}  // namespace

const GgufHostTables& gguf_host_tables() {
    static uint8_t s_iq4_xe2[128];
    static const GgufHostTables tbl = [] {
        build_iq4_xe2_table(s_iq4_xe2, gguf_raw_tables::kvalues_iq4nl);
        return GgufHostTables{
            gguf_raw_tables::iq2xxs_grid,
            gguf_raw_tables::iq2xs_grid,
            gguf_raw_tables::iq2s_grid,
            gguf_raw_tables::iq3xxs_grid,
            gguf_raw_tables::iq3s_grid,
            gguf_raw_tables::kvalues_iq4nl,
            s_iq4_xe2,
        };
    }();
    return tbl;
}

const GgufDevTables& gguf_dev_tables(sycl::queue& q) {
    struct DevEntry {
        sycl::device dev;
        std::unique_ptr<GgufDevTables> dt;
    };
    static std::vector<DevEntry> entries;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    const sycl::device dev = q.get_device();
    for (const auto& e : entries) {
        if (e.dev == dev && e.dt && e.dt->ready) return *e.dt;
    }

    const GgufHostTables& ht = gguf_host_tables();
    constexpr size_t kIq2XxsXe2 = 64 + 256 * 8;    // 2112 B
    constexpr size_t kIq2XsXe2  = 64 + 512 * 8;    // 4160 B
    constexpr size_t kIq2SXe2   = 64 + 1024 * 8;   // 8256 B
    constexpr size_t kIq3XxsXe2 = 128 + 256 * 4;   // 1152 B
    constexpr size_t kIq3SXe2   = 128 + 512 * 4;   // 2176 B
    constexpr size_t kIq4Xe2    = 128;             // 128 B
    constexpr size_t kIq2XxsRaw = 256 * 8;         // 2048 B
    constexpr size_t kIq2XsRaw  = 512 * 8;         // 4096 B
    constexpr size_t kIq2SRaw   = 1024 * 8;        // 8192 B
    constexpr size_t kIq3XxsRaw = 256 * 4;         // 1024 B
    constexpr size_t kIq3SRaw   = 512 * 4;         // 2048 B
    constexpr size_t kIq4NlRaw  = 64;              // 16 B padded to 64 B

    constexpr size_t off_iq2xxs_xe2 = 0;
    constexpr size_t off_iq2xs_xe2  = off_iq2xxs_xe2 + kIq2XxsXe2;
    constexpr size_t off_iq2s_xe2   = off_iq2xs_xe2  + kIq2XsXe2;
    constexpr size_t off_iq3xxs_xe2 = off_iq2s_xe2   + kIq2SXe2;
    constexpr size_t off_iq3s_xe2   = off_iq3xxs_xe2 + kIq3XxsXe2;
    constexpr size_t off_iq4_xe2    = off_iq3s_xe2   + kIq3SXe2;
    constexpr size_t off_iq2xxs_raw = off_iq4_xe2    + kIq4Xe2;
    constexpr size_t off_iq2xs_raw  = off_iq2xxs_raw + kIq2XxsRaw;
    constexpr size_t off_iq2s_raw   = off_iq2xs_raw  + kIq2XsRaw;
    constexpr size_t off_iq3xxs_raw = off_iq2s_raw   + kIq2SRaw;
    constexpr size_t off_iq3s_raw   = off_iq3xxs_raw + kIq3XxsRaw;
    constexpr size_t off_iq4nl_raw  = off_iq3s_raw   + kIq3SRaw;
    constexpr size_t kTotal         = off_iq4nl_raw  + kIq4NlRaw;

    std::vector<uint8_t> staging(kTotal, 0);
    fill_iq2_xe2(staging.data() + off_iq2xxs_xe2, ht.iq2xxs_grid, 256);
    fill_iq2_xe2(staging.data() + off_iq2xs_xe2,  ht.iq2xs_grid,  512);
    fill_iq2_xe2(staging.data() + off_iq2s_xe2,   ht.iq2s_grid,   1024);
    fill_iq3_xe2(staging.data() + off_iq3xxs_xe2, ht.iq3xxs_grid, 256);
    fill_iq3_xe2(staging.data() + off_iq3s_xe2,   ht.iq3s_grid,   512);
    std::memcpy(staging.data() + off_iq4_xe2,     ht.iq4_xe2,     kIq4Xe2);

    std::memcpy(staging.data() + off_iq2xxs_raw, ht.iq2xxs_grid, kIq2XxsRaw);
    std::memcpy(staging.data() + off_iq2xs_raw,  ht.iq2xs_grid,  kIq2XsRaw);
    std::memcpy(staging.data() + off_iq2s_raw,   ht.iq2s_grid,   kIq2SRaw);
    std::memcpy(staging.data() + off_iq3xxs_raw, ht.iq3xxs_grid, kIq3XxsRaw);
    std::memcpy(staging.data() + off_iq3s_raw,   ht.iq3s_grid,   kIq3SRaw);
    std::memcpy(staging.data() + off_iq4nl_raw,  ht.kvalues_iq4nl, 16);

    uint8_t* d = sycl::malloc_device<uint8_t>(kTotal, q);
    if (!d) {
        std::fprintf(stderr, "[hy4-sycl] failed to allocate %zu B GGUF codebook tables\n", kTotal);
        std::abort();
    }
    q.memcpy(d, staging.data(), kTotal).wait();

    auto dt = std::make_unique<GgufDevTables>();
    dt->arena = d;
    dt->iq2xxs_xe2    = d + off_iq2xxs_xe2;
    dt->iq2xs_xe2     = d + off_iq2xs_xe2;
    dt->iq2s_xe2      = d + off_iq2s_xe2;
    dt->iq3xxs_xe2    = d + off_iq3xxs_xe2;
    dt->iq3s_xe2      = d + off_iq3s_xe2;
    dt->iq4_xe2       = d + off_iq4_xe2;
    dt->iq2xxs_raw    = reinterpret_cast<const uint64_t*>(d + off_iq2xxs_raw);
    dt->iq2xs_raw     = reinterpret_cast<const uint64_t*>(d + off_iq2xs_raw);
    dt->iq2s_raw      = reinterpret_cast<const uint64_t*>(d + off_iq2s_raw);
    dt->iq3xxs_raw    = reinterpret_cast<const uint32_t*>(d + off_iq3xxs_raw);
    dt->iq3s_raw      = reinterpret_cast<const uint32_t*>(d + off_iq3s_raw);
    dt->kvalues_iq4nl = reinterpret_cast<const int8_t*>(d + off_iq4nl_raw);
    dt->ready = true;
    entries.push_back({dev, std::move(dt)});
    return *entries.back().dt;
}

}  // namespace hy4s
