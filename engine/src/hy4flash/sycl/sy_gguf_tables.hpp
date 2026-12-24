// SPDX-License-Identifier: MIT
// sy_gguf_tables.hpp - Cleanroom host & device codebook table manager for IQ2_XXS & IQ3_XXS on Intel Arc SYCL.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

namespace hy4s {

struct GgufHostTables {
    const uint64_t* iq2xxs_grid = nullptr;  // [256] x 8 bytes
    const uint32_t* iq3xxs_grid = nullptr;  // [256] x 4 bytes
};

// Host-side canonical cleanroom tables (instantiated once in sy_gguf_tables.cpp).
const GgufHostTables& gguf_host_tables();

// Device-side compact codebook tables (3,200 B total, hits L1 cache on Xe2 & Alchemist).
struct GgufDevTables {
    uint8_t* arena = nullptr;
    const uint8_t* iq2xxs_xe2 = nullptr;   // 64 B levels + 2048 B grid = 2112 B (for Xe2 compact tile)
    const uint8_t* iq3xxs_xe2 = nullptr;   // 128 B lookup + 1024 B grid = 1152 B (for Xe2 compact tile)
    const uint64_t* iq2xxs_raw = nullptr;  // [256] raw u64 grid (for portable SYCL fallback)
    const uint32_t* iq3xxs_raw = nullptr;  // [256] raw u32 grid (for portable SYCL fallback)
    bool ready = false;
};

// Allocates & uploads the tables once per process queue (safe to call repeatedly).
const GgufDevTables& gguf_dev_tables(sycl::queue& q);

}  // namespace hy4s
