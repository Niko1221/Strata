#pragma once
// qwen4_sm120.cuh — Qwen4-35B-A3B on NVIDIA Blackwell (sm_120a): every matrix product of the model at its exact shape, the 16:2 attention over
// an FP8 cache, the sparse-attention indexer and the kernels between them. model_ops_sm120.cuh explains the calling convention.
//
//   weights     experts in IQ2_S, IQ3_S, Q4_K, Q8_0, trunk in Q4_K, Q8_0, BF16
//   attention   attention(): 16 query heads on 2 key/value heads, 256 values per head; rotate queries and keys before the call.
//               attention_fp16() and attention_q8() for an FP16 or a Q8_0 cache
//   indexer     index_topk(): 4 heads, one key per 4 tokens; the budget of 2048 tokens is k = 512 entries
// The shape list does not say how this model's router turns logits into gates, so there is no router here. glue_sm120.cuh has three kinds.
#include "model_ops_sm120.cuh"

namespace strata::cuda::sm120::qwen4 {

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
inline constexpr Op moe_routed_gate_up = routed("moe_routed_gate_up", 1024, 2048, 256, 8, formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op moe_routed_down = routed("moe_routed_down", 2048, 512, 256, 8, formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op moe_shared_gate_up = dense_op("moe_shared_gate_up", 1024, 2048, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op moe_shared_down = dense_op("moe_shared_down", 2048, 512, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op gdn_in_proj_qkv = dense_op("gdn_in_proj_qkv", 8192, 2048, formats(WeightFormat::Q4_K, WeightFormat::Q8_0, WeightFormat::BF16), formats(WeightFormat::Q4_0));
inline constexpr Op gdn_in_proj_z = dense_op("gdn_in_proj_z", 4096, 2048, formats(WeightFormat::Q4_K, WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op gdn_out_proj = dense_op("gdn_out_proj", 2048, 4096, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op qsa_attn_q_gated = dense_op("qsa_attn_q_gated", 8192, 2048, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op qsa_attn_kv = dense_op("qsa_attn_kv", 512, 2048, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op qsa_attn_o = dense_op("qsa_attn_o", 2048, 4096, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op hc_down = dense_op("hc_down", 256, 8192, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op hc_up = dense_op("hc_up", 8192, 256, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op lm_head = dense_op("lm_head", 248320, 2048, formats(WeightFormat::Q8_0, WeightFormat::Q4_K));
}  // namespace ops
using AllOps = OpList<ops::moe_routed_gate_up, ops::moe_routed_down, ops::moe_shared_gate_up, ops::moe_shared_down, ops::gdn_in_proj_qkv, ops::gdn_in_proj_z, ops::gdn_out_proj, ops::qsa_attn_q_gated, ops::qsa_attn_kv, ops::qsa_attn_o, ops::hc_down, ops::hc_up, ops::lm_head>;

// Each of these is called like a function: moe_...(device, WeightFormat, GroupedGemv<Act>, stream, pdl [, plan]).
inline constexpr Product<ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<ops::moe_routed_down> moe_routed_down{};
inline constexpr Product<ops::moe_shared_gate_up> moe_shared_gate_up{};
inline constexpr Product<ops::moe_shared_down> moe_shared_down{};
inline constexpr Product<ops::gdn_in_proj_qkv> gdn_in_proj_qkv{};
inline constexpr Product<ops::gdn_in_proj_z> gdn_in_proj_z{};
inline constexpr Product<ops::gdn_out_proj> gdn_out_proj{};
inline constexpr Product<ops::qsa_attn_q_gated> qsa_attn_q_gated{};
inline constexpr Product<ops::qsa_attn_kv> qsa_attn_kv{};
inline constexpr Product<ops::qsa_attn_o> qsa_attn_o{};
inline constexpr Product<ops::hc_down> hc_down{};
inline constexpr Product<ops::hc_up> hc_up{};
inline constexpr Product<ops::lm_head> lm_head{};

// ============================================================================
// Between the matrix products (kernels and their formulas: glue_sm120.cuh)
// ============================================================================
constexpr int kHidden = 2048;
constexpr float kNormEps = 1e-6f;

// RMSNorm of M hidden rows; Out<Q> takes the FP32 result, the quantised one, or both. Pass explicit eps to override kNormEps.
template <typename Q>
inline cudaError_t norm(const float* x, const float* gamma, const glue::Out<Q>& out, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait,
                        float eps = kNormEps) {
    return glue::launch_rmsnorm(x, gamma, out, M, kHidden, eps, stream, pdl, trigger);
}
// SwiGLU without a clamp of the experts' [gate | up] rows: count slots x M rows of 2 x 512 values -> 512 values.
template <typename Q>
inline cudaError_t expert_activation(const float* gate_up, const glue::Out<Q>& out, const std::int32_t* ids, int count, int M, cudaStream_t stream, bool pdl,
                                     glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_swiglu(gate_up, out, ids, count, M, 512, HUGE_VALF, stream, pdl, trigger);
}
// Top 8 of 256 raw logits (no bias), then softmax over the 8 selected logits with 2^-14 zero-sum guard (matches native_router.cu:209-256).
inline glue::Router router(const float* logits, int M, glue::SlotForm form, std::int32_t* ids, float* gate, std::int32_t* overflow = nullptr, int slots = 0,
                           float routed_scale = 1.0f) {
    return models::make_router(glue::RouterKind::kSoftmaxTopK, 256, 8, logits, nullptr, M, form, slots, ids, gate, overflow, routed_scale);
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

// ============================================================================
// Attention over an FP8 E4M3 cache (rows, layouts, precision: kv_fp8_sm120.cuh)
// ============================================================================
constexpr int kHeads = 16, kKvHeads = 2;

inline models::AttentionPlan plan_attention(const models::Device& d, int M, int len) { return models::plan_gqa(d, kHeads, kKvHeads, M, len); }
// The workspace for every length up to max_len and M = 1, 4, 8 up to the given M. Not the plan of the longest length: see models::AttentionWorkspace.
inline std::size_t attention_workspace_bytes(const models::Device& d, int M, int max_len) { return models::gqa_workspace_bytes(d, kHeads, kKvHeads, M, max_len); }

// PARTS = 3 for ordinary decoding, 4 where the output has to follow an FP32 reference. link: may start before the kernel in front has finished.
// token_major: query and output rows are [M][heads][256], as a matrix product writes them, instead of [heads][M][256].
template <int PARTS = 3>
inline cudaError_t attention(const models::Device& d, const kv::GqaCache& cache, int M, const float* q, float scale, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link, bool token_major = false,
                             const kv::Config* config = nullptr) {
    return models::run_gqa<PARTS>(d, kHeads, kKvHeads, token_major, cache, M, q, scale, ws, out, stream, link, config);
}

// The same over an FP16 or a Q8_0 cache (rows and precision: kv_fp16_q8_sm120.cuh). One plan serves both.
inline models::WideAttentionPlan plan_attention_fp16_q8(const models::Device& d, int M, int len) { return models::plan_wide_gqa(d, kHeads, kKvHeads, M, len); }
inline std::size_t attention_fp16_q8_workspace_bytes(const models::Device& d, int M, int max_len) { return models::wide_gqa_workspace_bytes(d, kHeads, kKvHeads, M, max_len); }
inline cudaError_t attention_fp16(const models::Device& d, const kv::GqaCacheF16& cache, int M, const float* q, float scale, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link, bool token_major = false,
                                  const kv::HalfConfig* config = nullptr) {
    return models::run_wide_gqa(d, kHeads, kKvHeads, token_major, cache, M, q, scale, ws, out, stream, link, config);
}
inline cudaError_t attention_q8(const models::Device& d, const kv::GqaCacheQ8& cache, int M, const float* q, float scale, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link, bool token_major = false,
                                const kv::HalfConfig* config = nullptr) {
    return models::run_wide_gqa(d, kHeads, kKvHeads, token_major, cache, M, q, scale, ws, out, stream, link, config);
}

// M queries of 4 heads x 128 against one key per 4 tokens; Problem::k is at most 512 entries (2048 tokens).
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device& d, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config = nullptr) {
    return models::run_indexer<F, 4, M>(d, 512, p, state, out, stream, config);
}

}  // namespace strata::cuda::sm120::qwen4
