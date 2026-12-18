// engine/metal/src/engine/stubs_q8v2.cpp - Metal no-op stub for CUDA-only
// native_q8_0_tc_exact_v2_multi (always returns false; 0-ULP opt-in CUDA path).
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {

bool native_q8_0_tc_exact_v2_multi(
    const void*, int, int,
    const void*, float*, int,
    const void*, float*, int,
    const void*, float*, int,
    void*) {
    return false;
}

}  // namespace strata::kernels
