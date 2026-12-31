// SPDX-License-Identifier: MIT
// xe2_qwen4_formats.hpp - Cleanroom format descriptors for Wave-3 Xe2 Qwen4 raw-GGUF kernels.
#pragma once

#include "strata/xe2/xe2_q4_0.hpp"
#include "strata/xe2/xe2_q8_0.hpp"
#include "strata/xe2/xe2_raw_iq2.hpp"
#include "strata/xe2/xe2_raw_iq3.hpp"
#include "strata/xe2/xe2_raw_iq4.hpp"
#include "strata/xe2/xe2_raw_q4_0.hpp"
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
using RawIQ4_XS_Q4 = RawIQ4_XS<Qwen4Iq4nlCodes>;
using IQ4_NL_Q4 = Iq4Logic<IQ4_NL, Qwen4Iq4nlCodes>;

// Raw GGUF Q8_0 (32 weights = 2B fp16 d + 32B int8 qs = 34 B; 2 blocks = 64 weights = 68 B = 17 dwords).
struct RawQ8_0 : RawFormat<Q8_0, 64, 17, 0, true> {
    static constexpr int WD = 128, DECODE = 32;
    static constexpr int part_at(int i) { return 68 * i; }
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) {
        es::simd<uint32_t, WD> w;
        if constexpr (B % 2 == 0) {
            urange<8>([&](auto k) XE2_LAMBDA {
                w.template select<16, 1>(16 * k) = middle(dw(k), dw(std::integral_constant<int, k + 1>{}));
            });
        } else {
            urange<8>([&](auto k) XE2_LAMBDA {
                w.template select<16, 1>(16 * k) = dw(std::integral_constant<int, 9 + k>{});
            });
        }
        return w;
    }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16>& s) {
        if constexpr (B % 2 == 0) s = half_row(Row(dw(std::integral_constant<int, 0>{}) & 0xFFFFu));
        else s = half_row(Row(dw(std::integral_constant<int, 8>{}) >> 16));
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// Double-buffered ring (SLOTS=2 -> 36 GRFs instead of 72) keeps RawQ8_0 at strictly 0 B spills in GRF128.
template <int G> struct RawShape<RawQ8_0, G> {
    static constexpr int NPC = 4, SPP = 2;
    static constexpr bool LED = false;
    static constexpr int GD = 18;
    static constexpr int SEQ = 8 * G, ARING = 2, FAR = G == 4 ? 4 : 8;
    static constexpr int RING = 2, SLOTS = 2;
    static constexpr bool CUT = true;
};

}  // namespace strata::xe2
