#pragma once
// hy41_sm120.cuh — Hy4.1-Flash on NVIDIA Blackwell (sm_120a): every matrix product of the model at its exact shape, the two kinds of latent
// attention over an FP8 cache, the sparse-attention indexer and the kernels between them. model_ops_sm120.cuh explains the calling convention.
//
//   weights     IQ2_CH = IQ2_XXS gate/up + IQ3_XXS down, IQ2_AH = IQ2_XXS + Q4_K, trunk BF16 or Q8_0
//   attention   attention_sparse(): 32 heads, layers 0, 1, 5, 9, ...; attention_swa(): 64 heads, the last 512 tokens.
//               ..._fp16() for an FP16 cache, attention_sparse_q8() for a Q8_0 cache. Every head has a learned sink, see kv_fp8_sm120.cuh; the caller multiplies
//               by attn_k_b before and by attn_v_b behind. hy41_attention_sm120.cuh and hy41_sparse_sm120.cuh do all of this in fewer launches and take
//               the rows that the index search picked; these entry points read a contiguous cache, which is the same up to 2048 tokens.
//   indexer     index_topk(): 16 heads, one key per 4 tokens. The model takes the best 511 complete groups in front of the token's own group (k = 511),
//               and the 1 to 4 tokens of the own group always
#include "model_ops_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41 {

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
inline constexpr Op moe_routed_gate = routed("moe_routed_gate", 1536, 1536, 512, 16, formats(WeightFormat::IQ2_XXS, WeightFormat::Q4_K, WeightFormat::BF16));
inline constexpr Op moe_routed_up = routed("moe_routed_up", 1536, 1536, 512, 16, formats(WeightFormat::IQ2_XXS, WeightFormat::Q4_K, WeightFormat::BF16));
inline constexpr Op moe_routed_gate_up = routed("moe_routed_gate_up", 3072, 1536, 512, 16, formats(WeightFormat::IQ2_XXS, WeightFormat::Q4_K, WeightFormat::BF16), formats(WeightFormat::IQ2_S, WeightFormat::IQ3_XXS, WeightFormat::IQ3_S, WeightFormat::Q4_0));
inline constexpr Op moe_routed_down = routed("moe_routed_down", 1536, 1536, 512, 16, formats(WeightFormat::IQ3_XXS, WeightFormat::Q4_K, WeightFormat::Q6_K, WeightFormat::BF16), formats(WeightFormat::IQ2_S, WeightFormat::IQ3_S, WeightFormat::Q4_0));
inline constexpr Op moe_latent_down = dense_op("moe_latent_down", 1536, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op moe_latent_up = dense_op("moe_latent_up", 3072, 1536, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op moe_shared_gate_up = dense_op("moe_shared_gate_up", 3072, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op moe_shared_down = dense_op("moe_shared_down", 3072, 1536, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op moe_router = dense_op("moe_router", 512, 3072, formats(WeightFormat::BF16, WeightFormat::F32));
inline constexpr Op dense_ffn_gate_up = dense_op("dense_ffn_gate_up", 13824, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op dense_ffn_down = dense_op("dense_ffn_down", 3072, 13824, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op attn_q_a = dense_op("attn_q_a", 1024, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op attn_q_b_sparse = dense_op("attn_q_b_sparse", 8192, 1024, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op attn_q_b_swa = dense_op("attn_q_b_swa", 16384, 1024, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op attn_kv_a_mqa = dense_op("attn_kv_a_mqa", 576, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op attn_gate_sparse = dense_op("attn_gate_sparse", 8192, 3072, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op attn_gate_swa = dense_op("attn_gate_swa", 16384, 3072, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op attn_o_sparse = dense_op("attn_o_sparse", 3072, 8192, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op attn_o_swa = dense_op("attn_o_swa", 3072, 16384, formats(WeightFormat::Q8_0, WeightFormat::BF16));
inline constexpr Op indexer_q_b = dense_op("indexer_q_b", 2048, 1024, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op engram_kv = dense_op("engram_kv", 15360, 1536, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op dfly21_mlp_gate_up = dense_op("dfly21_mlp_gate_up", 9216, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op dfly21_mlp_down = dense_op("dfly21_mlp_down", 3072, 9216, formats(WeightFormat::BF16, WeightFormat::Q8_0));
inline constexpr Op lm_head = dense_op("lm_head", 120832, 3072, formats(WeightFormat::BF16, WeightFormat::Q8_0));
}  // namespace ops
using AllOps = OpList<ops::moe_routed_gate, ops::moe_routed_up, ops::moe_routed_gate_up, ops::moe_routed_down, ops::moe_latent_down, ops::moe_latent_up, ops::moe_shared_gate_up, ops::moe_shared_down, ops::moe_router, ops::dense_ffn_gate_up, ops::dense_ffn_down, ops::attn_q_a, ops::attn_q_b_sparse, ops::attn_q_b_swa, ops::attn_kv_a_mqa, ops::attn_gate_sparse, ops::attn_gate_swa, ops::attn_o_sparse, ops::attn_o_swa, ops::indexer_q_b, ops::engram_kv, ops::dfly21_mlp_gate_up, ops::dfly21_mlp_down, ops::lm_head>;

// Each of these is called like a function: moe_...(device, WeightFormat, GroupedGemv<Act>, stream, pdl [, plan]).
inline constexpr Product<ops::moe_routed_gate> moe_routed_gate{};
inline constexpr Product<ops::moe_routed_up> moe_routed_up{};
inline constexpr Product<ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<ops::moe_routed_down> moe_routed_down{};
inline constexpr Product<ops::moe_latent_down> moe_latent_down{};
inline constexpr Product<ops::moe_latent_up> moe_latent_up{};
inline constexpr Product<ops::moe_shared_gate_up> moe_shared_gate_up{};
inline constexpr Product<ops::moe_shared_down> moe_shared_down{};
inline constexpr Product<ops::moe_router> moe_router{};
inline constexpr Product<ops::dense_ffn_gate_up> dense_ffn_gate_up{};
inline constexpr Product<ops::dense_ffn_down> dense_ffn_down{};
inline constexpr Product<ops::attn_q_a> attn_q_a{};
inline constexpr Product<ops::attn_q_b_sparse> attn_q_b_sparse{};
inline constexpr Product<ops::attn_q_b_swa> attn_q_b_swa{};
inline constexpr Product<ops::attn_kv_a_mqa> attn_kv_a_mqa{};
inline constexpr Product<ops::attn_gate_sparse> attn_gate_sparse{};
inline constexpr Product<ops::attn_gate_swa> attn_gate_swa{};
inline constexpr Product<ops::attn_o_sparse> attn_o_sparse{};
inline constexpr Product<ops::attn_o_swa> attn_o_swa{};
inline constexpr Product<ops::indexer_q_b> indexer_q_b{};
inline constexpr Product<ops::engram_kv> engram_kv{};
inline constexpr Product<ops::dfly21_mlp_gate_up> dfly21_mlp_gate_up{};
inline constexpr Product<ops::dfly21_mlp_down> dfly21_mlp_down{};
inline constexpr Product<ops::lm_head> lm_head{};

// ============================================================================
// Between the matrix products (kernels and their formulas: glue_sm120.cuh)
// ============================================================================
constexpr int kHidden = 3072;
constexpr float kNormEps = 1e-5f;

// RMSNorm of M hidden rows; Out<Q> takes the FP32 result, the quantised one, or both.
template <typename Q>
inline cudaError_t norm(const float* x, const float* gamma, const glue::Out<Q>& out, int M, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_rmsnorm(x, gamma, out, M, kHidden, kNormEps, stream, pdl, trigger);
}
// SwiGLU with the limit 10 of the ROUTED experts' [gate | up] rows: count slots x M rows of 2 x 1536 values -> 1536 values. The shared expert (width 1536) and the
// dense layer 0 (width 13824) have no limit: feed_forward_activation().
template <typename Q>
inline cudaError_t expert_activation(const float* gate_up, const glue::Out<Q>& out, const std::int32_t* ids, int count, int M, cudaStream_t stream, bool pdl,
                                     glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_swiglu(gate_up, out, ids, count, M, 1536, 10.0f, stream, pdl, trigger);
}
template <typename Q>
inline cudaError_t feed_forward_activation(const float* gate_up, const glue::Out<Q>& out, int M, int width, cudaStream_t stream, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    return glue::launch_swiglu(gate_up, out, nullptr, 1, M, width, HUGE_VALF, stream, pdl, trigger);
}
// Top 16 of 512 by sigmoid(logit) + bias; the gates are 3.998 sigmoid(logit), divided by the sum of the 16 sigmoids.
inline glue::Router router(const float* logits, const float* bias, int M, glue::SlotForm form, std::int32_t* ids, float* gate, std::int32_t* overflow = nullptr, int slots = 0) {
    return models::make_router(glue::RouterKind::kSigmoidBiasNorm, 3.998f, 512, 16, logits, bias, M, form, slots, ids, gate, overflow);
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
constexpr int kSparseHeads = 32, kSwaHeads = 64, kSwaWindow = 512;

inline models::AttentionPlan plan_attention_sparse(const models::Device& d, int M, int len) { return models::plan_mla(d, kSparseHeads, M, len); }
inline models::AttentionPlan plan_attention_swa(const models::Device& d, int M, int len) { return models::plan_mla(d, kSwaHeads, M, len); }
// The workspace for every length up to max_len and M = 1, 4, 8 up to the given M. Not the plan of the longest length: see models::AttentionWorkspace.
// max_len is the largest number of cache rows that you pass, for the window layers 512 + M - 1 if you pass no more than they need.
inline std::size_t attention_sparse_workspace_bytes(const models::Device& d, int M, int max_len) { return models::mla_workspace_bytes(d, kSparseHeads, M, max_len); }
inline std::size_t attention_swa_workspace_bytes(const models::Device& d, int M, int max_len) { return models::mla_workspace_bytes(d, kSwaHeads, M, max_len); }

// sink: FP32 [heads], the layer's attn_sinks. scale: 1 / 16. PARTS = 3 for ordinary decoding, 4 where the output has to follow an FP32 reference. link: may start before the kernel in front has finished.
template <int PARTS = 3>
inline cudaError_t attention_sparse(const models::Device& d, const kv::MlaCache& cache, int M, const float* q, float scale, const float* sink, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                    const kv::Config* config = nullptr) {
    return models::run_mla<PARTS>(d, kSparseHeads, cache, M, q, scale, sink, ws, out, stream, link, config);
}
// The cache rows passed have to reach back 512 tokens for every one of the M tokens: at least min(position, 512 + M - 1) rows.
template <int PARTS = 3>
inline cudaError_t attention_swa(const models::Device& d, kv::MlaCache cache, int M, const float* q, float scale, const float* sink, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                 const kv::Config* config = nullptr) {
    if (cache.window != 0 && cache.window != kSwaWindow) return cudaErrorInvalidValue;
    cache.window = kSwaWindow;
    return models::run_mla<PARTS>(d, kSwaHeads, cache, M, q, scale, sink, ws, out, stream, link, config);
}

// The same over an FP16 cache, and for the sparse layers over a Q8_0 cache (rows and precision: kv_fp16_q8_sm120.cuh). plan_attention_sparse_fp16_q8() serves both.
inline models::WideAttentionPlan plan_attention_sparse_fp16_q8(const models::Device& d, int M, int len) { return models::plan_wide_mla(d, kSparseHeads, M, len); }
inline models::WideAttentionPlan plan_attention_swa_fp16(const models::Device& d, int M, int len) { return models::plan_wide_mla(d, kSwaHeads, M, len); }
inline std::size_t attention_sparse_fp16_q8_workspace_bytes(const models::Device& d, int M, int max_len) { return models::wide_mla_workspace_bytes(d, kSparseHeads, M, max_len); }
inline std::size_t attention_swa_fp16_workspace_bytes(const models::Device& d, int M, int max_len) { return models::wide_mla_workspace_bytes(d, kSwaHeads, M, max_len); }
inline cudaError_t attention_sparse_fp16(const models::Device& d, const kv::MlaCacheF16& cache, int M, const float* q, float scale, const float* sink, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                         const kv::HalfConfig* config = nullptr) {
    return models::run_wide_mla(d, kSparseHeads, cache, M, q, scale, sink, ws, out, stream, link, config);
}
inline cudaError_t attention_sparse_q8(const models::Device& d, const kv::MlaCacheQ8& cache, int M, const float* q, float scale, const float* sink, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                       const kv::HalfConfig* config = nullptr) {
    return models::run_wide_mla(d, kSparseHeads, cache, M, q, scale, sink, ws, out, stream, link, config);
}
inline cudaError_t attention_swa_fp16(const models::Device& d, kv::MlaCacheF16 cache, int M, const float* q, float scale, const float* sink, const models::AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                      const kv::HalfConfig* config = nullptr) {
    if (cache.window != 0 && cache.window != kSwaWindow) return cudaErrorInvalidValue;
    cache.window = kSwaWindow;
    return models::run_wide_mla(d, kSwaHeads, cache, M, q, scale, sink, ws, out, stream, link, config);
}

// M queries of 16 heads x 128 against one key per 4 tokens. Problem::k = 511 is what the model takes, see the top of this file; more than 512 is refused.
template <indexer::KeyFormat F, int M>
inline cudaError_t index_topk(const models::Device& d, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config = nullptr) {
    return models::run_indexer<F, 16, M>(d, 512, p, state, out, stream, config);
}

}  // namespace strata::cuda::sm120_v3::hy41
