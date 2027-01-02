// engine/metal/src/engine/stubs_b16t32.cpp - Metal stub for CUDA-only T=17..32 Q8_0 TC kernel.
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {

bool native_q8_0_tc_exact_w32_multi(const void*, int, int,
                                    const void*, float*, int,
                                    const void*, float*, int,
                                    const void*, float*, int,
                                    void*) {
    return false;
}

}  // namespace strata::kernels
