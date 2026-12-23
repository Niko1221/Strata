#pragma once
// ncsy_iq_tables.hpp - Host-only provider for GGUF IQ* codebook tables (compiled once in ncsy_iq_tables.cpp).
#include <cstdint>

namespace ncsy {

struct IqHostTables {
    const uint64_t* iq2xxs_grid;  // [256]
    const uint64_t* iq2xs_grid;   // [512]
    const uint64_t* iq2s_grid;    // [1024]
    const uint32_t* iq3xxs_grid;  // [256]
    const uint32_t* iq3s_grid;    // [512]
    const uint64_t* iq1s_grid_s8;  // [2048] unpacked 8 x int8_t in {-1, 0, +1}
    const uint64_t* iq1s_grid_s8x8; // [2048] unpacked 8 x int8_t in {-8, 0, +8}
    const uint8_t*  ksigns_iq2xs; // [128]
    const int8_t*   kvalues_iq4nl; // [16]
};

const IqHostTables& iq_host_tables();

}  // namespace ncsy
