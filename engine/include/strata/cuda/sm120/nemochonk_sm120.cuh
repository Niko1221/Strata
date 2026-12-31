#pragma once
// nemochonk_sm120.cuh — NemoChonk-Nano-95B-A7B on NVIDIA Blackwell (sm_120a): every matrix product of the model at its exact shape, the 16:1
// attention over an FP8 cache, the sparse-attention indexer and the kernels between them. model_ops_sm120.cuh explains the calling convention.
//
//   weights     experts in IQ2_XXS ... IQ3_S, trunk in IQ4_XS, Q4_K, Q8_0, BF16
//   attention   attention(): 16 query heads on 1 key/value head, 256 values per head, no rotary part; attention_fp16(), attention_q8()
//   indexer     index_topk(): 4 heads, one key per token, top 2048
#include "model_ops_sm120.cuh"

namespace strata::cuda::sm120::nemochonk {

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
inline constexpr Op moe_routed_w1 = routed("moe_routed_w1", 4096, 768, 512, 10, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_XS, WeightFormat::IQ2_S, WeightFormat::IQ3_XXS, WeightFormat::IQ3_S, WeightFormat::MXFP4));
inline constexpr Op moe_routed_w2 = routed("moe_routed_w2", 768, 4096, 512, 10, formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_XS, WeightFormat::IQ2_S, WeightFormat::IQ3_XXS, WeightFormat::IQ3_S, WeightFormat::MXFP4), formats(WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op moe_latent_down = dense_op("moe_latent_down", 768, 3072, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op moe_latent_up = dense_op("moe_latent_up", 3072, 768, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op moe_shared_w1 = dense_op("moe_shared_w1", 4096, 3072, formats(WeightFormat::IQ4_XS, WeightFormat::Q4_K, WeightFormat::Q8_0, WeightFormat::BF16), formats(WeightFormat::Q4_0));
inline constexpr Op moe_shared_w2 = dense_op("moe_shared_w2", 3072, 4096, formats(WeightFormat::IQ4_XS, WeightFormat::Q4_K, WeightFormat::Q8_0, WeightFormat::BF16), formats(WeightFormat::Q4_0));
inline constexpr Op moe_router = dense_op("moe_router", 512, 3072, formats(WeightFormat::F32, WeightFormat::BF16));
inline constexpr Op dense_ffn_w1 = dense_op("dense_ffn_w1", 12288, 3072, formats(WeightFormat::Q8_0, WeightFormat::Q4_K, WeightFormat::BF16), formats(WeightFormat::Q4_0));
inline constexpr Op dense_ffn_w2 = dense_op("dense_ffn_w2", 3072, 12288, formats(WeightFormat::Q8_0, WeightFormat::Q4_K, WeightFormat::BF16), formats(WeightFormat::Q4_0));
inline constexpr Op dsa_attn_q = dense_op("dsa_attn_q", 4096, 3072, formats(WeightFormat::Q8_0, WeightFormat::Q4_K, WeightFormat::BF16));
inline constexpr Op dsa_attn_kv = dense_op("dsa_attn_kv", 256, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op dsa_attn_o = dense_op("dsa_attn_o", 3072, 4096, formats(WeightFormat::Q8_0, WeightFormat::Q4_K, WeightFormat::BF16));
inline constexpr Op gdp_q = dense_op("gdp_q", 3072, 3072, formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op gdp_k = dense_op("gdp_k", 9216, 3072, formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op gdp_v = dense_op("gdp_v", 4608, 3072, formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_K, WeightFormat::Q8_0));
inline constexpr Op gdp_o = dense_op("gdp_o", 3072, 1536, formats(WeightFormat::Q4_K, WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op lm_head = dense_op("lm_head", 262144, 3072, formats(WeightFormat::IQ4_XS, WeightFormat::Q4_K, WeightFormat::Q8_0));
}  // namespace ops
using AllOps = OpList<ops::moe_routed_w1, ops::moe_routed_w2, ops::moe_latent_down, ops::moe_latent_up, ops::moe_shared_w1, ops::moe_shared_w2, ops::moe_router, ops::dense_ffn_w1, ops::dense_ffn_w2, ops::dsa_attn_q, ops::dsa_attn_kv, ops::dsa_attn_o, ops::gdp_q, ops::gdp_k, ops::gdp_v, ops::gdp_o, ops::lm_head>;

// Each of these is called like a function: moe_...(device, WeightFormat, GroupedGemv<Act>, stream, pdl [, plan]).
inline constexpr Product<ops::moe_routed_w1> moe_routed_w1{};
inline constexpr Product<ops::moe_routed_w2> moe_routed_w2{};
inline constexpr Product<ops::moe_latent_down> moe_latent_down{};
inline constexpr Product<ops::moe_latent_up> moe_latent_up{};
inline constexpr Product<ops::moe_shared_w1> moe_shared_w1{};
inline constexpr Product<ops::moe_shared_w2> moe_shared_w2{};
inline constexpr Product<ops::moe_router> moe_router{};
inline constexpr Product<ops::dense_ffn_w1> dense_ffn_w1{};
inline constexpr Product<ops::dense_ffn_w2> dense_ffn_w2{};
inline constexpr Product<ops::dsa_attn_q> dsa_attn_q{};
inline constexpr Product<ops::dsa_attn_kv> dsa_attn_kv{};
inline constexpr Product<ops::dsa_attn_o> dsa_attn_o{};
inline constexpr Product<ops::gdp_q> gdp_q{};
inline constexpr Product<ops::gdp_k> gdp_k{};
inline constexpr Product<ops::gdp_v> gdp_v{};
inline constexpr Product<ops::gdp_o> gdp_o{};
inline constexpr Product<ops::lm_head> lm_head{};

// ============================================================================
// Between the matrix products (kernels and their formulas: glue_sm120.cuh)
// ============================================================================
constexpr int kHidden = 3072;
constexpr float kNormEps = 1e-5f;      // Trunk RMSNorm eps (nc_config.hpp:49)
constexpr float kDsaNormEps = 1e-6f;   // DSA attention/indexer RMSNorm eps (nc_config.hpp:60)
constexpr float kMtpNormEps = 1e-6f;   // MTP RMSNorm eps (nc_config.hpp:101)
constexpr float kRoutedScale = 3.16f;  // MoE routed_scale (nc_config.hpp:83)

// RMSNorm of M hidden rows; Out<Q> takes the FP32 result, the quantised one, or both.
// Pass explicit eps = kDsaNormEps (1e-6f) or kMtpNormEps (1e-6f) for DSA/MTP norms (trunk defaults to kNormEps = 1e-5f).
template <typename Q>
inline cudaError_t norm(const float* x, const float* gamma, const glue::Out<Q>& out, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait,
                        float eps = kNormEps) {
    return glue::launch_rmsnorm(x, gamma, out, M, kHidden, eps, stream, pdl, trigger);
}
// Explicit-width & explicit-eps RMSNorm for NemoChonk DSA/MTP layers (defaults to kDsaNormEps = 1e-6f).
template <typename Q>
inline cudaError_t norm_dsa(const float* x, const float* gamma, const glue::Out<Q>& out, int M, int K, cudaStream_t stream, bool pdl,
                            glue::Trigger trigger = glue::Trigger::kAfterWait, float eps = kDsaNormEps) {
    return glue::launch_rmsnorm(x, gamma, out, M, K, eps, stream, pdl, trigger);
}
// Soft-tanh clamped squared ReLU: (16 * tanhf(x / 16))^2 for x > 0, else 0 (matches nc_kernels.cu / ncx_kernels.cu).
template <typename Q>
inline cudaError_t expert_activation(const float* w1, const glue::Out<Q>& out, const std::int32_t* ids, int count, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_relu2(w1, out, ids, count, M, 4096, 16.0f, stream, pdl, trigger);
}
// Top 10 of 512 by sigmoid(logit) + bias (or logit + bias when !bias_in_score_space); gates = (sum > 0 ? score * routed_scale / sum : 0).
inline glue::Router router(const float* logits, const float* bias, int M, glue::SlotForm form, std::int32_t* ids, float* gate, std::int32_t* overflow = nullptr, int slots = 0,
                           float routed_scale = kRoutedScale, bool bias_in_score_space = true) {
    return models::make_router(glue::RouterKind::kSigmoidBias, 512, 10, logits, bias, M, form, slots, ids, gate, overflow, routed_scale, nullptr, 0u, bias_in_score_space);
}

// The routed experts of M = 1 ... 8 tokens, from the router's picks (form kPairs) to the gate-weighted sum, in one launch per matrix.
// models::RoutedExperts describes the buffers. RoutedExperts::work needs expert_work_bytes(M) bytes.
constexpr std::size_t expert_work_bytes(int M) { return models::expert_work<ops::moe_routed_w1, ops::moe_routed_w2>(M).bytes; }
template <std::uint32_t kUpFormats = models::kAnyFormat, std::uint32_t kDownFormats = models::kAnyFormat>
inline cudaError_t routed_experts(const models::Device& d, WeightFormat up, WeightFormat down, const models::RoutedExperts& e, int M, cudaStream_t stream, bool pdl, const models::Plan* up_plan = nullptr,
                                  const models::Plan* down_plan = nullptr) {
    return models::run_routed_experts<ops::moe_routed_w1, ops::moe_routed_w2, kUpFormats, kDownFormats>(
        d, up, down, e, M, stream, pdl, up_plan, down_plan, [](const float* rows, const glue::Out<std::int8_t>& out, const std::int32_t* ids, int slots, cudaStream_t s) {
            return expert_activation(rows, out, ids, slots, 1, s, true);
        });
}

// ============================================================================
// Attention over an FP8 E4M3 cache (rows, layouts, precision: kv_fp8_sm120.cuh)
// ============================================================================
constexpr int kHeads = 16, kKvHeads = 1;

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

// M queries of 4 heads x 128 against one key per token; Problem::k is at most 2048.
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device& d, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config = nullptr) {
    return models::run_indexer<F, 4, M>(d, 2048, p, state, out, stream, config);
}

}  // namespace strata::cuda::sm120::nemochonk
