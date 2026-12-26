// SPDX-License-Identifier: MIT
// xe2_qwen4_formats.hpp - Cleanroom format descriptors for Wave-3 Xe2 Qwen4 raw-GGUF kernels.
#pragma once

#include "strata/xe2/xe2_q4_0.hpp"
#include "strata/xe2/xe2_raw_iq2.hpp"
#include "strata/xe2/xe2_raw_iq3.hpp"
#include "strata/xe2/xe2_raw_iq4.hpp"
#include "strata/xe2/xe2_raw_q4_k.hpp"

#include <cstdint>

namespace strata::xe2 {

// Standard IQ4_NL 16-entry signed int8 codebook (matches strata/quant/strata-quant-common.h).
struct Qwen4Iq4nlCodes {
    static constexpr int kTable[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    static constexpr int at(int i) { return kTable[i & 15]; }
};

using RawIQ4_NL_Q4 = RawIQ4_NL<Qwen4Iq4nlCodes>;
using IQ4_NL_Q4 = Iq4Logic<IQ4_NL, Qwen4Iq4nlCodes>;

}  // namespace strata::xe2
