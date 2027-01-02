// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_stub.cpp - No-op stubs for non-Xe2 / STRATA_I8_NO_ESIMD SYCL builds.
#include "strata/kernels/qwen4_xe2_w3.hpp"

namespace strata::kernels {

bool qwen4_xe2_w3_compiled() noexcept { return false; }
bool qwen4_xe2_w3_supported(void*) noexcept { return false; }

bool qwen4_xe2_w3_moe_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_gdn_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_gdn_decode_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_gdn_prefill_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_iq_dpas_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_gemm_jobs_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_rmsnorm_q81_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_kvpack_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w3_l0_replay_enabled(void*) noexcept { return false; }
void qwen4_xe2_w3_print_startup_features(void*) noexcept {}
void qwen4_xe2_w3_print_dispatch_stats() noexcept {}

bool qwen4_xe2_w3_moe_pair_supported(int, int) noexcept { return false; }

bool qwen4_xe2_w3_prewarm_moe(int, int, int, int, int, int, const Qwen4W3MoeLayerDesc*,
                              const int32_t*, const uint8_t*, const uint64_t*, int64_t,
                              void*) noexcept {
    return false;
}

void qwen4_xe2_w3_refresh_moe_slots(const int32_t*, const uint8_t*, const uint64_t*, int64_t, void*, bool) noexcept {}

bool qwen4_xe2_w3_layer_ready(int, int, int, int, int, int, int, int, void*) noexcept { return false; }

void qwen4_xe2_w3_release() noexcept {}

bool qwen4_xe2_w3_try_moe_layer(int, int, int, int, int, int, int, int, const float*,
                                const float*, const float*, const float*, float*, void*, void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_try_iq_gemm(int, const uint8_t*, const float*, float*, int, int, int, void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_try_iq_gemm_f16(int, const uint8_t*, const uint16_t*, float*, int, int, int, void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_try_rmsnorm_q8_1(float*, const float*, const float*, float*, void*, int, int, float,
                                   void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_try_gemm_jobs(int, const Qwen4W3GemmJob*, int, const float*, int, int, void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_prewarm_kvpack(int, double, int, void*) noexcept { return false; }

bool qwen4_xe2_w3_try_kvpack_q(const float*, int, int, const float*, float*, int, int, int, int, float,
                               const int32_t*, void*) noexcept {
    return false;
}

bool qwen4_xe2_w3_replay_supported(void*, bool, std::string* why) noexcept {
    if (why) *why = "Wave-3 Xe2 kernels not compiled in this build";
    return false;
}

bool qwen4_xe2_w3_prewarm_gdn(int, int, int, int, int, const Qwen4W3GdnLayerDesc*, void*) noexcept { return false; }
void qwen4_xe2_w3_gdn_ensure_synced(float*, int64_t, uint64_t, int64_t, void*) noexcept {}
void qwen4_xe2_w3_gdn_note_commit(int64_t) noexcept {}
void qwen4_xe2_w3_gdn_flush_to_flat(float*, int64_t, uint64_t, void*) noexcept {}
void qwen4_xe2_w3_gdn_invalidate() noexcept {}
bool qwen4_xe2_w3_try_gdn_decode(int, int, int, int, int, int, const float*, const uint16_t*, const uint16_t*,
                                 const float*, const float*, float, bool, float*, void*, void*) noexcept { return false; }
bool qwen4_xe2_w3_gdn_commit_all(const int32_t*, void*) noexcept { return false; }
bool qwen4_xe2_w3_try_gdn_prefill(int, int, int, int, int, float*, float*, const float*, const float*, const float*,
                                  const float*, const float*, const float*, const float*, uint16_t*, int, float,
                                  void*) noexcept { return false; }

bool qwen4_xe2_w4_head_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w4_prewarm_head_host(int, const void*, const void*, int, int, int, void*) noexcept { return false; }
void qwen4_xe2_w4_rebind_head_key(const void*, const void*) noexcept {}
bool qwen4_xe2_w4_head_ready(int, const void*, int, int, int, void*) noexcept { return false; }
bool qwen4_xe2_w4_try_head_argmax(const float*, int, int32_t*, void*) noexcept { return false; }
bool qwen4_xe2_w4_try_head_logits(const float*, int, float*, void*) noexcept { return false; }

bool qwen4_xe2_w4_moep_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w4_moep_pair_supported(int, int) noexcept { return false; }
bool qwen4_xe2_w4_try_prompt_moe(int, int, const uint8_t* const*, size_t, size_t, int, int, int, int, int,
                                 const float*, const float*, const float*, const float*, float*, void*) noexcept {
    return false;
}

bool qwen4_xe2_w4_stream_enabled(void*) noexcept { return false; }
bool qwen4_xe2_w4_prewarm_stream(int, int, int, int, int, int, const Qwen4W3MoeLayerDesc*, const int32_t*,
                                 const uint8_t*, const uint64_t*, int64_t, const uint8_t* const*, void*) noexcept {
    return false;
}
void qwen4_xe2_w4_stream_refresh_slots(const int32_t*, const uint8_t*, const uint64_t*, int64_t, void*, bool) noexcept {}
bool qwen4_xe2_w4_stream_ready(void*) noexcept { return false; }
bool qwen4_xe2_w4_try_stream_moe_layer(int, int, int, int, int, int, int, int, const float*, const float*,
                                       const float*, const float*, float*, void*, void*) noexcept {
    return false;
}
void qwen4_xe2_w4_stream_note_step(int, void*) noexcept {}

}  // namespace strata::kernels
