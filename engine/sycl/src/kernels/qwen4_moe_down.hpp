#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cstdint>

namespace strata::kernels {
#ifdef STRATA_Q4_LITE
struct Qwen4RoutedTerms;
#endif
struct Qwen4SharedDown {
    const int8_t* codes = nullptr;
    const void* scales = nullptr;
    const void* activation = nullptr;
    const float* scalar = nullptr;
    const int32_t *expert_ids = nullptr;
    const uint8_t *direct_cache = nullptr;
    const int32_t *resident_slots = nullptr;
    const unsigned long long *slot_offsets = nullptr;
    int64_t blob_stride = 0;
#ifdef STRATA_Q4_LITE
    // Existing [token][rank][column] verification workspace for resident IQ4_XS.
    float* partials = nullptr;
    // Host handoff populated only by the grouped kernel that produces partials.
    Qwen4RoutedTerms* to_hc = nullptr;
    const float *next_norm = nullptr, *next_inject = nullptr;
#endif
};
bool qwen4_merge_down_supported(const NativeExpertLayout&, void* stream);
#ifdef STRATA_Q4_LITE
struct Qwen4RoutePlan;
struct Qwen4SharedRoute {
    const uint16_t* matrix;
    float* logits;
    int32_t* ids;
    float* weights;
};
bool qwen4_route_shared_prepare(const Qwen4SharedRoute& route, const Qwen4RoutePlan& plan,
                               const float* x, const void* xq, const uint16_t* scalar_weight,
                               const void* gate_weight, const void* up_weight, const void* down_weight,
                               float* gate, float* up, void* hidden, float* scalar, int tokens,
                               Qwen4SharedDown& result, void* stream);
#endif
bool qwen4_shared_prepare(const float* x, const void* xq, const uint16_t* scalar_weight,
                         const void* gate_weight, const void* up_weight, const void* down_weight,
                         float* gate, float* up, void* hidden, float* scalar, int tokens,
                         Qwen4SharedDown& result, void* stream);
void qwen4_grouped_merge_down(const NativeExpertLayout&, const unsigned long long* ptr, const int32_t* starts,
                              const int32_t* counts, const int32_t* dst, const int32_t* token, int rows,
                              const void* xq, void* scratch, const Qwen4SharedDown&, const float* weights,
                              float* out, void* stream);
}
