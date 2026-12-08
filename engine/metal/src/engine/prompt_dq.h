// Host dispatch unit for the dense_mm.metal dq_f16 kernel's fmt<F>::UNIT
// (quant.metal). One thread dequantizes one unit, independent of expert storage.
#pragma once

#include "ref_quant.h"

namespace strata_metal {

inline constexpr int prompt_dq_unit(int t) {
    switch (t) {
        case ref::F32: case ref::BF16: case ref::Q2_0: case ref::NVFP4:
        case ref::IQ3_XXS: case ref::IQ3_S:
        // These IQ2 formats also have 16-value units; dense_mm.metal does not
        // currently instantiate dq_f16 for them.
        case ref::IQ2_XXS: case ref::IQ2_XS: case ref::IQ2_S:
            return 16;
        default:
            return 32;
    }
}

}  // namespace strata_metal
