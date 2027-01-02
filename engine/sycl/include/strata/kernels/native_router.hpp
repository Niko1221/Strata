#pragma once
#include <cstdint>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// SYCL port: the same for 256 experts (the Coder) as well as 512; logits [n, n_expert].
void native_router_top10_multi_ne(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, void* stream);
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
struct Qwen4RoutePlan {
    const int32_t* residency;
    const uint8_t* cache_base;
    const unsigned long long* offsets;
    long long blob_bytes;
    int32_t* storage;
    long long capacity;
    uint32_t* error;
};
bool resident_plan_has_aux(const int32_t* residency);
void native_router_plan_one(const float* logits, int32_t* ids, float* weights,
                            const Qwen4RoutePlan& plan, void* stream);
void native_router_plan_many(const float* logits, int32_t* ids, float* weights, int rows,
                             const Qwen4RoutePlan& plan, void* stream);
}
