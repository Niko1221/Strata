// metal/src/engine/prompt_v6_types.h - which models' prompt chunks take the v6 ragged expert tiles (mm_gu6 / mm_down6, moe_mm.metal) instead
// of the v3 ones (mm_gu3 / mm_down3), by the routed-expert types of the trunk layers: the rule Window::pc_setup (prompt_chain.inc) applies,
// as plain logic so it can be tested without a Mac (metal/tests/prompt_v6_types_test.cpp).
//
//   every trunk layer's gate and up must have a v6 gate/up kernel and its down a v6 down kernel (the kernels are instantiated for these
//   types only); one layer outside the lists sends the whole file to v3.
//   Q2_0 gate/up takes v6 only BESIDE other gate/up types (the kquants GSQ-RCO-Q3_K / Q3_K_XXS: a few Q2_0 layers among Q2_K / Q3_K).
//   A file whose gate/up are ALL Q2_0 (Flash-Next GSQ-RCO-Q2_0) stays on v3: there v3's wider tile is the faster one (moe_mm_parity at
//   2560 / 640, T 2048, M5 Max: gate/up 2.88 vs 3.40 ms); the output is bitwise the same either way.
#pragma once

#include "ref_quant.h"

namespace strata::metal_engine {

inline bool v6_gu_type(int t) {
    return t == ref::Q2_K || t == ref::Q3_K || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K || t == ref::Q8_0 || t == ref::IQ3_XXS || t == ref::IQ2_S ||
           t == ref::IQ4_XS || t == ref::IQ3_S || t == ref::IQ2_XS || t == ref::IQ2_XXS || t == ref::IQ1_M || t == ref::NVFP4 || t == ref::Q2_0;
}

inline bool v6_dn_type(int t) {   // (the last seven: Q4-KQ, UD downs at widths divisible by 256)
    return t == ref::Q5_1 || t == ref::Q8_0 || t == ref::Q5_0 || t == ref::IQ4_NL || t == ref::Q2_0 || t == ref::IQ3_XXS ||
           t == ref::IQ2_XXS || t == ref::IQ2_XS || t == ref::IQ2_S ||   // the GSQ-RCO Qwen4 packs' IQ2 downs
           t == ref::NVFP4 || t == ref::Q2_K || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K || t == ref::Q3_K || t == ref::IQ4_XS || t == ref::IQ3_S;
}

// The expert types of one trunk layer.
struct ExpertTypes {
    int gate, up, down;
};

// v6 for these layers?  `layer(l)` returns layer l's ExpertTypes, for l in 0 .. n_layers - 1.
template <typename LayerFn>
inline bool v6_prompt_types(int n_layers, LayerFn layer) {
    bool other_gu = false;
    for (int l = 0; l < n_layers; ++l) {
        const ExpertTypes e = layer(l);
        if (!v6_gu_type(e.gate) || !v6_gu_type(e.up) || !v6_dn_type(e.down)) return false;
        other_gu = other_gu || e.gate != ref::Q2_0 || e.up != ref::Q2_0;
    }
    return other_gu;
}

}  // namespace strata::metal_engine
