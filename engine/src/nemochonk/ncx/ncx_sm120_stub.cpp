// ncx_sm120_stub.cpp - No-op stub for non-Blackwell / HIP / CUDA < 12.8 builds.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_sm120.hpp"

namespace ncx::sm120 {

bool init(int) { return false; }
bool supports_iq_code(int) { return false; }
bool supports_zeroskip_code(int) { return false; }
size_t zeroskip_w2_bytes(int) { return 0; }
bool zeroskip_repack_w2(int, const uint8_t*, uint8_t*) { return false; }
bool launch_routed_experts(int, int, const uint8_t* const*, const uint8_t* const*, bool,
                           const int32_t*, const float*, const void*, int, void*, cudaStream_t) {
    return false;
}

}  // namespace ncx::sm120
