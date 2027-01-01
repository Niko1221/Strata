#pragma once
// dsv41_sm120.cuh — DeepSeek-V4.1-Flash on NVIDIA Blackwell (sm_120a): every matrix product of the model at its exact shape, the latent
// attention over an FP8 or FP16 cache, the sparse-attention indexer and the kernels between them. model_ops_sm120.cuh explains the calling convention.
//
//   weights     experts in IQ2_XXS, IQ2_S, IQ3_S, Q4_K, trunk in Q6_K, Q8_0, BF16
//   attention   dsv41_attention_sm120.cuh: rows of 512 values that are key and value at the same time, one learned sink per head, window of 128 rows and the
//               rows that the index search picked. The attention() of the first pack read rows of 576 values and had no sink: it is gone
//   indexer     index_topk(): 32 heads, k = 512. One key per 2 tokens in layers 2, 8 and 14, one per token in layer 20. Layers 24, 28, 32 and 36 choose only among
//               the best 2048 blocks of 8 rows of layer 20; this header has no kernel for that filter
//   grouped     attn_wo_a_grouped: experts = {ptr, ids, 8} with the 8 group matrices, x rows [group * M + m][4096]
#include "model_ops_sm120.cuh"

namespace strata::cuda::sm120_v3::dsv41 {

using models::dense_op;
using models::formats;
using models::Op;
using models::OpList;
using models::Product;
using models::routed;

// ============================================================================
// Matrix products: name, N, K, [experts, top-k,] weight formats [, further formats for only<>()]
// ============================================================================
namespace ops {
inline constexpr Op moe_routed_gate = routed("moe_routed_gate", 2304, 5120, 384, 6, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::MXFP4), formats(WeightFormat::Q4_0));
inline constexpr Op moe_routed_up = routed("moe_routed_up", 2304, 5120, 384, 6, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::MXFP4));
inline constexpr Op moe_routed_gate_up = routed("moe_routed_gate_up", 4608, 5120, 384, 6, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::MXFP4));
inline constexpr Op moe_routed_down = routed("moe_routed_down", 5120, 2304, 384, 6, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::MXFP4), formats(WeightFormat::Q4_0));
inline constexpr Op moe_router = dense_op("moe_router", 384, 5120, formats(WeightFormat::BF16, WeightFormat::F32));
inline constexpr Op attn_wq_a = dense_op("attn_wq_a", 1280, 5120, formats(WeightFormat::Q8_0, WeightFormat::Q6_K, WeightFormat::BF16));
inline constexpr Op attn_wq_b = dense_op("attn_wq_b", 32768, 1280, formats(WeightFormat::Q8_0, WeightFormat::Q6_K, WeightFormat::BF16));
inline constexpr Op attn_wkv = dense_op("attn_wkv", 512, 5120, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op attn_wo_a_grouped{"attn_wo_a_grouped", 1024, 4096, 0, 0, 8, formats(WeightFormat::Q8_0, WeightFormat::Q6_K, WeightFormat::BF16), 0};
inline constexpr Op attn_wo_b = dense_op("attn_wo_b", 5120, 8192, formats(WeightFormat::Q8_0, WeightFormat::Q6_K, WeightFormat::BF16));
inline constexpr Op lm_head = dense_op("lm_head", 129280, 5120, formats(WeightFormat::Q6_K, WeightFormat::Q8_0, WeightFormat::BF16));
}  // namespace ops
using AllOps = OpList<ops::moe_routed_gate, ops::moe_routed_up, ops::moe_routed_gate_up, ops::moe_routed_down, ops::moe_router, ops::attn_wq_a, ops::attn_wq_b, ops::attn_wkv, ops::attn_wo_a_grouped, ops::attn_wo_b, ops::lm_head>;

// Each of these is called like a function: moe_...(device, WeightFormat, GroupedGemv<Act>, stream, pdl [, plan]).
inline constexpr Product<ops::moe_routed_gate> moe_routed_gate{};
inline constexpr Product<ops::moe_routed_up> moe_routed_up{};
inline constexpr Product<ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<ops::moe_routed_down> moe_routed_down{};
inline constexpr Product<ops::moe_router> moe_router{};
inline constexpr Product<ops::attn_wq_a> attn_wq_a{};
inline constexpr Product<ops::attn_wq_b> attn_wq_b{};
inline constexpr Product<ops::attn_wkv> attn_wkv{};
inline constexpr Product<ops::attn_wo_a_grouped> attn_wo_a_grouped{};
inline constexpr Product<ops::attn_wo_b> attn_wo_b{};
inline constexpr Product<ops::lm_head> lm_head{};

// ============================================================================
// Between the matrix products (kernels and their formulas: glue_sm120.cuh)
// ============================================================================
constexpr int kHidden = 5120;
constexpr float kNormEps = 1e-20f;

// RMSNorm of M hidden rows; Out<Q> takes the FP32 result, the quantised one, or both.
template <typename Q>
inline cudaError_t norm(const float* x, const float* gamma, const glue::Out<Q>& out, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_rmsnorm(x, gamma, out, M, kHidden, kNormEps, stream, pdl, trigger);
}
// SwiGLU with the limit 10 of [gate | up] rows: count slots x M rows of 2 x 2304 values -> 2304 values. The shared expert has the same limit: ids = nullptr, count = 1.
template <typename Q>
inline cudaError_t expert_activation(const float* gate_up, const glue::Out<Q>& out, const std::int32_t* ids, int count, int M, cudaStream_t stream, bool pdl,
                                     glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_swiglu(gate_up, out, ids, count, M, 2304, 10.0f, stream, pdl, trigger);
}

// The routed experts of M = 1 ... 8 tokens, from the router's picks (form kPairs) to the gate-weighted sum, in one launch per matrix.
// models::RoutedExperts describes the buffers. RoutedExperts::work needs expert_work_bytes(M) bytes.
constexpr std::size_t expert_work_bytes(int M) { return models::expert_work<ops::moe_routed_gate_up, ops::moe_routed_down>(M).bytes; }
template <std::uint32_t kUpFormats = models::kAnyFormat, std::uint32_t kDownFormats = models::kAnyFormat>
inline cudaError_t routed_experts(const models::Device& d, WeightFormat up, WeightFormat down, const models::RoutedExperts& e, int M, cudaStream_t stream, bool pdl, const models::Plan* up_plan = nullptr,
                                  const models::Plan* down_plan = nullptr) {
    return models::run_routed_experts<ops::moe_routed_gate_up, ops::moe_routed_down, kUpFormats, kDownFormats>(
        d, up, down, e, M, stream, pdl, up_plan, down_plan, [](const float* rows, const glue::Out<std::int8_t>& out, const std::int32_t* ids, int slots, cudaStream_t s) {
            return expert_activation(rows, out, ids, slots, 1, s, true);
        });
}

// Top 6 of 384 by s + bias with s = sqrt(log(1 + e^logit)); the gates are 1.5 s, divided by the sum of the 6 values of s.
inline glue::Router router(const float* logits, const float* bias, int M, glue::SlotForm form, std::int32_t* ids, float* gate, std::int32_t* overflow = nullptr, int slots = 0) {
    return models::make_router(glue::RouterKind::kSqrtSoftplusBiasNorm, 1.5f, 384, 6, logits, bias, M, form, slots, ids, gate, overflow);
}

// ============================================================================
// Sparse-attention indexer
// ============================================================================
// M queries of 32 heads x 128. Problem::entries is the number of keys, see the top of this file; Problem::k is at most 2048.
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device& d, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config = nullptr) {
    return models::run_indexer<F, 32, M>(d, 2048, p, state, out, stream, config);
}

}  // namespace strata::cuda::sm120_v3::dsv41
