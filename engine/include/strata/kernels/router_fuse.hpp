// include/strata/kernels/router_fuse.hpp - router product, top-8, softmax and the all-resident expert plan in one launch for 1..32 tokens
// (src/kernels/cuda/router_fuse.cu).  Opt-in: STRATA_ROUTER_FUSE=1.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include <cstdint>

namespace strata::kernels {

bool router_fuse_on();   ///< STRATA_ROUTER_FUSE
/// The present pair bf16_gemv_fp32_mmvf_multi(_aux) + route_and_plan_256x8 for a 2048 -> 256 BF16 router: the same logits, gate values, ids and weights,
/// and a plan with the same experts, counts and entries.  `w_aux` (may be null): one more row, y_aux[t].  `counters`: 9 words of device memory, zero before
/// the first launch; every launch leaves them zero.  False: nothing launched.
bool router_fuse(const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy, const uint16_t* w_aux, float* y_aux, int32_t* ids,
                 float* weights, int n_tok, const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                 int32_t* plan, long long capx, uint32_t* plan_err, uint32_t* counters, void* stream);

}  // namespace strata::kernels
