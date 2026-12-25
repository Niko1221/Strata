// ncsy_iq_tables.cpp - Single host-only TU instantiating Strata's canonical quant codebooks for ncsy.
#include "ncsy_iq_tables.hpp"

#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif

namespace ncsy {
namespace iq_raw {
#include "strata/quant/strata-quant-common.h"
}  // namespace iq_raw

const IqHostTables& iq_host_tables() {
    static uint64_t s_iq1s_s8x8[2048];
    static bool s_init = false;
    if (!s_init) {
        for (int i = 0; i < 2048; ++i) {
            const uint64_t g = iq_raw::iq1s_grid[i];
            uint64_t u8 = 0;
            for (int k = 0; k < 8; ++k) {
                const int8_t v = static_cast<int8_t>((g >> (8 * k)) & 0xFFu);
                u8 |= static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(v * 8))) << (8 * k);
            }
            s_iq1s_s8x8[i] = u8;
        }
        s_init = true;
    }
    static const IqHostTables tbl{
        iq_raw::iq2xxs_grid,
        iq_raw::iq2xs_grid,
        iq_raw::iq2s_grid,
        iq_raw::iq3xxs_grid,
        iq_raw::iq3s_grid,
        iq_raw::iq1s_grid,
        s_iq1s_s8x8,
        iq_raw::ksigns_iq2xs,
        iq_raw::kvalues_iq4nl,
    };
    return tbl;
}

}  // namespace ncsy
