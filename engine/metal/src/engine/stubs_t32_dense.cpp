// engine/metal/src/engine/stubs_t32_dense.cpp - Metal stub for CUDA-only T=17..32 dense exact TC.
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {

bool native_t32_dense_exact_q8_multi(const void*, int, int,
                                     const void*, float*, int,
                                     const void*, float*, int,
                                     const void*, float*, int,
                                     void*) {
    return false;
}

}  // namespace strata::kernels
