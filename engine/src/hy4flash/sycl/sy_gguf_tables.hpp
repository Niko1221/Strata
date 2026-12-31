// SPDX-License-Identifier: MIT
// sy_gguf_tables.hpp - Cleanroom host & device codebook table manager for IQ2/IQ3/IQ4 formats on Intel Arc SYCL.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

namespace hy4s {

struct GgufHostTables {
    const uint64_t* iq2xxs_grid = nullptr;  // [256] x 8 bytes
    const uint64_t* iq2xs_grid = nullptr;   // [512] x 8 bytes
    const uint64_t* iq2s_grid = nullptr;    // [1024] x 8 bytes
    const uint32_t* iq3xxs_grid = nullptr;  // [256] x 4 bytes
    const uint32_t* iq3s_grid = nullptr;    // [512] x 4 bytes
    const int8_t* kvalues_iq4nl = nullptr;  // [16] x 1 byte
    const uint8_t* iq4_xe2 = nullptr;       // [128] relabelled Xe2 IQ4_NL/IQ4_XS lookup table
};

// Host-side canonical cleanroom tables (instantiated once in sy_gguf_tables.cpp).
const GgufHostTables& gguf_host_tables();

// Device-side compact codebook tables (~35.5 KiB total, hits L1/L2 cache on Xe2 & Alchemist).
struct GgufDevTables {
    uint8_t* arena = nullptr;
    const uint8_t* iq2xxs_xe2 = nullptr;    // 64 B levels + 2048 B grid = 2112 B
    const uint8_t* iq2xs_xe2 = nullptr;     // 64 B levels + 4096 B grid = 4160 B
    const uint8_t* iq2s_xe2 = nullptr;      // 64 B levels + 8192 B grid = 8256 B
    const uint8_t* iq3xxs_xe2 = nullptr;    // 128 B lookup + 1024 B grid = 1152 B
    const uint8_t* iq3s_xe2 = nullptr;      // 128 B lookup + 2048 B grid = 2176 B
    const uint8_t* iq4_xe2 = nullptr;       // 128 B relabelled lookup table (IQ4_NL & IQ4_XS)
    const uint64_t* iq2xxs_raw = nullptr;   // [256] raw u64 grid (portable SYCL fallback)
    const uint64_t* iq2xs_raw = nullptr;    // [512] raw u64 grid (portable SYCL fallback)
    const uint64_t* iq2s_raw = nullptr;     // [1024] raw u64 grid (portable SYCL fallback)
    const uint32_t* iq3xxs_raw = nullptr;   // [256] raw u32 grid (portable SYCL fallback)
    const uint32_t* iq3s_raw = nullptr;     // [512] raw u32 grid (portable SYCL fallback)
    const int8_t* kvalues_iq4nl = nullptr;  // [16] signed IQ4_NL codebook (portable SYCL + Engram)
    bool ready = false;
};

// Allocates & uploads the tables once per device (safe to call repeatedly).
const GgufDevTables& gguf_dev_tables(sycl::queue& q);

}  // namespace hy4s
