// ncx_sm120_stub.cpp - No-op stub for non-Blackwell / HIP / CUDA < 12.8 builds.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_sm120.hpp"

namespace ncx::sm120 {

bool init(int) { return false; }
bool supports_iq_code(int) { return false; }
size_t zeroskip_w2_bytes(int) { return 0; }
bool zeroskip_repack_w2(int, const uint8_t*, uint8_t*) { return false; }
bool launch_routed_experts(int, int, const uint8_t* const*, const uint8_t* const*, bool,
                           const int32_t*, const float*, const void*, int, void*, cudaStream_t) {
    return false;
}
bool launch_iq_single_bf16(int, const uint8_t*, const void*, int, int, int, bool, float, void*, cudaStream_t) {
    return false;
}
bool supports_prefill_code(int) { return false; }
bool launch_prefill_dense_bf16(int, const uint8_t*, const void*, int, int, int, bool, float, void*, cudaStream_t) {
    return false;
}
bool overlap_init(int, const int*, const int*, const uint32_t*, const uint8_t* const*, const uint8_t* const*,
                  const float* const*, const uint8_t*, size_t, double, cudaStream_t) {
    return false;
}
bool overlap_update_tables(const uint8_t* const*, const uint8_t* const*, cudaStream_t) { return false; }
bool overlap_supports_layer(int) { return false; }
bool overlap_launch_layer(int, const float*, const void*, void*, cudaStream_t) { return false; }
void overlap_wake_all() {}
bool overlap_healthy() { return true; }
void overlap_destroy() {}

bool kv_store_q8_planar(const void*, const void*, int8_t*, void*, int8_t*, void*, int, int, cudaStream_t) {
    return false;
}
bool kv_attention_q8_planar(const void*, const int8_t*, const int8_t*, const void*, const void*,
                            int, const int32_t*, int, int, int, void*, cudaStream_t) {
    return false;
}
bool kv_store_fp8_planar(const void*, const void*, uint8_t*, float*, uint8_t*, float*, int, int, cudaStream_t) {
    return false;
}
bool kv_attention_fp8_planar(const void*, const uint8_t*, const uint8_t*, const float*, const float*,
                             int, const int32_t*, int, int, int, void*, cudaStream_t) {
    return false;
}
bool idx_append_fp16(const void*, void*, int, int, cudaStream_t) { return false; }
bool index_topk_fp16(const void*, const void*, const void*, int, int, int, int, int32_t*, cudaStream_t) {
    return false;
}

bool peer_ar_init(int, int, int, bool) { return false; }
bool peer_ar_launch(int, const float*, float*, int, int, cudaStream_t, bool) { return false; }
bool peer_ar_ok() { return true; }
void peer_ar_destroy() {}

bool v3_init(int) { return false; }
bool v3_supports_iq_code(int) { return false; }
bool v3_launch_routed_experts(int, int, const uint8_t* const*, const uint8_t* const*,
                              const int32_t*, const float*, const void*, int, float, void*, cudaStream_t) {
    return false;
}
bool v3_launch_iq_single_bf16(int, const uint8_t*, const void*, int, int, int, bool, float, void*, cudaStream_t) {
    return false;
}
bool v3_launch_iq_single_f32(int, const uint8_t*, const void*, int, int, int, float*, cudaStream_t) {
    return false;
}
void v3_print_dispatch_summary() {}

}  // namespace ncx::sm120
