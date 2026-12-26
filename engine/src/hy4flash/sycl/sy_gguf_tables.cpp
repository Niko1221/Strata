// SPDX-License-Identifier: MIT
// sy_gguf_tables.cpp - Host-only TU instantiating Strata's canonical cleanroom IQ2_XXS / IQ3_XXS grids.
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

const GgufHostTables& gguf_host_tables() {
    static const GgufHostTables tbl{
        gguf_raw_tables::iq2xxs_grid,
        gguf_raw_tables::iq3xxs_grid,
    };
    return tbl;
}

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

}  // namespace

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
    constexpr size_t kIq2Xe2Bytes = 64 + 256 * 8;      // 2112 B
    constexpr size_t kIq3Xe2Bytes = 128 + 256 * 4;     // 1152 B
    constexpr size_t kIq2RawBytes = 256 * 8;           // 2048 B
    constexpr size_t kIq3RawBytes = 256 * 4;           // 1024 B
    constexpr size_t kTotal = kIq2Xe2Bytes + kIq3Xe2Bytes + kIq2RawBytes + kIq3RawBytes;

    std::vector<uint8_t> staging(kTotal, 0);
    // 1. IQ2_XXS Xe2 compact table: 64 B header (3 sorted levels x 4 bytes) + 2048 B grid
    uint8_t* p2 = staging.data();
    std::memcpy(p2 + 64, ht.iq2xxs_grid, 256 * 8);
    uint8_t lv2[3] = {};
    collect_levels(p2 + 64, 256 * 8, lv2, 3);
    for (int i = 0; i < 3; ++i) std::memset(p2 + 4 * i, lv2[i], 4);

    // 2. IQ3_XXS Xe2 compact table: 128 B header + 1024 B grid
    uint8_t* p3 = staging.data() + kIq2Xe2Bytes;
    std::memcpy(p3 + 128, ht.iq3xxs_grid, 256 * 4);
    uint8_t lv3[8] = {};
    collect_levels(p3 + 128, 256 * 4, lv3, 8);
    std::memcpy(p3 + 104, lv3, 8);

    // 3. Raw grids for portable SYCL fallback (Alchemist / Core Ultra / spir64)
    uint8_t* r2 = staging.data() + kIq2Xe2Bytes + kIq3Xe2Bytes;
    std::memcpy(r2, ht.iq2xxs_grid, kIq2RawBytes);
    uint8_t* r3 = r2 + kIq2RawBytes;
    std::memcpy(r3, ht.iq3xxs_grid, kIq3RawBytes);

    uint8_t* d = sycl::malloc_device<uint8_t>(kTotal, q);
    if (!d) {
        std::fprintf(stderr, "[hy4-sycl] failed to allocate %zu B GGUF codebook tables\n", kTotal);
        std::abort();
    }
    q.memcpy(d, staging.data(), kTotal).wait();

    auto dt = std::make_unique<GgufDevTables>();
    dt->arena = d;
    dt->iq2xxs_xe2 = d;
    dt->iq3xxs_xe2 = d + kIq2Xe2Bytes;
    dt->iq2xxs_raw = reinterpret_cast<const uint64_t*>(d + kIq2Xe2Bytes + kIq3Xe2Bytes);
    dt->iq3xxs_raw = reinterpret_cast<const uint32_t*>(d + kIq2Xe2Bytes + kIq3Xe2Bytes + kIq2RawBytes);
    dt->ready = true;
    entries.push_back({dev, std::move(dt)});
    return *entries.back().dt;
}

}  // namespace hy4s
