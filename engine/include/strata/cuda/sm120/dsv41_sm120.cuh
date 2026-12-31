#pragma once
// dsv41_sm120.cuh — DeepSeek-V4.1-Flash on NVIDIA Blackwell (sm_120a): matrix products, router, norm and activation.
// model_ops_sm120.cuh explains the calling convention.
//
//   SAFE / VERIFIED FOR STRATA DSV41 (Lane 5):
//     - attn_wo_a_grouped (experts = {ptr, ids, 8}, x rows [group * M + m][4096])
//     - MoE IQ / Q4 / MXFP4 experts & prefill (N = 2304 split, or contiguous N = 4608 without kSlack gap between w1/w3)
//     - Dense GEMVs (attn_wq_a, attn_wq_b, attn_wkv, attn_wo_b, moe_router, lm_head)
//     - Router (normalized sqrt(softplus) + bias[_vl] + 1.5f routed_scale + s + 1e-20f + NaN fallback)
//     - Task 20 AllReduce (allreduce_sm120.cuh)
//
//   BLOCKED AT COMPILE TIME (Wave 0 Patch 6 Guardrail):
//     - dsv41::attention* and dsv41::plan_attention* are INCOMPATIBLE with live Strata DeepSeek-V4.1!
//       Live DSV41 uses 512-dim MQA (in-place RoPE on cols 448..511) + per-head sink logit + BF16_win/FP4_comp KV (ds4_attn_split.cuh),
//       NOT 576-dim dense FP8/FP16 MLA.
//     - dsv41::index_topk is INCOMPATIBLE with live Strata DeepSeek-V4.1!
//       Live DSV41 uses kKvFp4p/BF16 2-stage candidate-block (blk=8) -> fine top-512 indexer (ds4_kernels.cu), NOT 1-key-per-token FP8.
//     Do NOT wire dsv41::attention* or dsv41::index_topk in engine/src/dsv41/.
#include "model_ops_sm120.cuh"

namespace strata::cuda::sm120::dsv41 {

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
constexpr float kNormEps = 1e-6f;
constexpr float kRoutedScale = 1.5f;  // ds4_direct_gguf.cpp:1410

// RMSNorm of M hidden rows; Out<Q> takes the FP32 result, the quantised one, or both. Pass explicit eps to override kNormEps.
template <typename Q>
inline cudaError_t norm(const float* x, const float* gamma, const glue::Out<Q>& out, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait,
                        float eps = kNormEps) {
    return glue::launch_rmsnorm(x, gamma, out, M, kHidden, eps, stream, pdl, trigger);
}
// Clamped SwiGLU of the experts' [gate | up] rows: count slots x M rows of 2 x 2304 values -> 2304 values.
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

// Top 6 of 384 by s + bias[_vl] with s = sqrt(softplus(logit)); gates = s / (sum + 1e-20f) * routed_scale (default 1.5f), with NaN fallback.
inline glue::Router router(const float* logits, const float* bias, int M, glue::SlotForm form, std::int32_t* ids, float* gate, std::int32_t* overflow = nullptr, int slots = 0,
                           float routed_scale = kRoutedScale, const float* bias_vl = nullptr, std::uint32_t vl_mask = 0u, std::int32_t* bad_flag = nullptr) {
    return models::make_router(glue::RouterKind::kSqrtSoftplusBias, 384, 6, logits, bias, M, form, slots, ids, gate, overflow, routed_scale, bias_vl, vl_mask, true, bad_flag);
}

// ============================================================================
// Attention & Indexer — GUARDED / DISABLED FOR STRATA DSV41 (Wave 0 Patch 6)
// ============================================================================
// Live Strata DeepSeek-V4.1 uses 512-dim MQA (in-place RoPE on cols 448..511) + per-head sink + BF16_win/FP4_comp KV
// (engine/src/dsv41/ds4_attn_split.cuh) and a 2-stage FP4p/BF16 block-8 indexer (engine/src/dsv41/ds4_kernels.cu).
// Calling dsv41::attention*, dsv41::plan_attention*, or dsv41::index_topk is a compile-time error by default to prevent
// silent corruption from incompatible 576-dim dense MLA or 1-key-per-token FP8 indexing.
constexpr int kHeads = 64;

#ifdef STRATA_SM120_ALLOW_INCOMPATIBLE_DSV41_ATTN_INDEXER
inline models::AttentionPlan plan_attention(const models::Device& d, int M, int len) { return models::plan_mla(d, kHeads, M, len); }
inline std::size_t attention_workspace_bytes(const models::Device& d, int M, int max_len) { return models::mla_workspace_bytes(d, kHeads, M, max_len); }
template <int PARTS = 3>
inline cudaError_t attention(const models::Device& d, const kv::MlaCache& cache, int M, const float* q, float scale, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                             const kv::Config* config = nullptr) {
    return models::run_mla<PARTS>(d, kHeads, cache, M, q, scale, ws, out, stream, link, config);
}
inline models::WideAttentionPlan plan_attention_fp16(const models::Device& d, int M, int len) { return models::plan_wide_mla(d, kHeads, M, len); }
inline std::size_t attention_fp16_workspace_bytes(const models::Device& d, int M, int max_len) { return models::wide_mla_workspace_bytes(d, kHeads, M, max_len); }
inline cudaError_t attention_fp16(const models::Device& d, const kv::MlaCacheF16& cache, int M, const float* q, float scale, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                  const kv::HalfConfig* config = nullptr) {
    return models::run_wide_mla(d, kHeads, cache, M, q, scale, ws, out, stream, link, config);
}
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device& d, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config = nullptr) {
    return models::run_indexer<F, 32, M>(d, 2048, p, state, out, stream, config);
}
#else
namespace detail {
template <int> struct IncompatibleDsv41Guard : std::false_type {};
}  // namespace detail
inline models::AttentionPlan plan_attention(const models::Device&, int, int) = delete;
inline std::size_t attention_workspace_bytes(const models::Device&, int, int) = delete;
template <int PARTS = 3>
inline cudaError_t attention(const models::Device&, const kv::MlaCache&, int, const float*, float, const models::AttentionWorkspace&, float*, cudaStream_t, bool, const kv::Config* = nullptr) {
    static_assert(detail::IncompatibleDsv41Guard<PARTS>::value,
                  "BLOCKED (Patch 6): dsv41::attention() expects 576-dim dense MLA and is INCOMPATIBLE with live Strata DeepSeek-V4.1 "
                  "(512-dim MQA + sink + BF16_win/FP4_comp KV in ds4_attn_split.cuh). Keep ds4_attn_split.cuh!");
    return cudaErrorNotSupported;
}
inline models::WideAttentionPlan plan_attention_fp16(const models::Device&, int, int) = delete;
inline std::size_t attention_fp16_workspace_bytes(const models::Device&, int, int) = delete;
inline cudaError_t attention_fp16(const models::Device&, const kv::MlaCacheF16&, int, const float*, float, const models::AttentionWorkspace&, float*, cudaStream_t, bool, const kv::HalfConfig* = nullptr) = delete;
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device&, const indexer::Problem&, const indexer::State&, const indexer::Output&, cudaStream_t, const indexer::Config* = nullptr) {
    static_assert(detail::IncompatibleDsv41Guard<M>::value,
                  "BLOCKED (Patch 6): dsv41::index_topk() expects 1-key-per-token FP8 and is INCOMPATIBLE with live Strata DeepSeek-V4.1 "
                  "(2-stage FP4p/BF16 block-8 -> top-512 indexer in ds4_kernels.cu). Keep ds4_kernels.cu!");
    return cudaErrorNotSupported;
}
#endif

}  // namespace strata::cuda::sm120::dsv41
