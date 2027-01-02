// engine/metal/src/engine/stubs_mtp_indirect.cpp
// Metal link stubs for STRATA_BATCH_MTP_INDIRECT=1|2 CUDA-only indirect kernels.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

namespace strata::kernels {

void gather_rows_indirect_f32(const float* const*, float*, int, int64_t, void*) {}

void kv_append_fp16_indirect(const QsaAttnPools*, const int32_t*, int, const float*, const float*,
                             int, int, const QsaShapes&, void*) {}

void kv_append_q8_indirect(const QsaAttnPools*, const int32_t*, int, const float*, const float*,
                           int, int, const QsaShapes&, void*) {}

void kv_append_q4_indirect(const QsaAttnPools*, const int32_t*, int, const float*, const float*,
                           int, int, const QsaShapes&, void*) {}

bool qsa_decode_attn_slots_indirect(const float*, const QsaAttnPools*, int, bool, const int32_t*,
                                    const int32_t*, int64_t, const QsaShapes&, float*, float*,
                                    int64_t, void*) {
    return false;
}

}  // namespace strata::kernels
