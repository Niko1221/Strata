// test_sm120_neg_guards.cu — Compile-time guardrail negative tests (each -DNEG_CASE=N MUST FAIL compilation!).
#include "strata/cuda/sm120/dsv41_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

namespace sm = strata::cuda::sm120;

void neg_guard_entry() {
#if NEG_CASE == 1
    // Patch 5: IQ2_XXS MUST fail assert_wave1_iq_allowed
    sm::models::assert_wave1_iq_allowed<sm::WeightFormat::IQ2_XXS>();
#elif NEG_CASE == 2
    // Patch 5: IQ3_XXS MUST fail assert_wave1_iq_allowed
    sm::models::assert_wave1_iq_allowed<sm::WeightFormat::IQ3_XXS>();
#elif NEG_CASE == 3
    // Patch 5: IQ2_S MUST fail assert_wave1_iq_allowed_v2
    sm::assert_wave1_iq_allowed_v2<sm::QuantV2::IQ2_S>();
#elif NEG_CASE == 4
    // Patch 6: dsv41::attention() MUST fail compilation by default
    sm::models::Device d{};
    sm::kv::MlaCache c{};
    sm::models::AttentionWorkspace ws{};
    (void)sm::dsv41::attention(d, c, 1, nullptr, 1.0f, ws, nullptr, nullptr, false);
#elif NEG_CASE == 5
    // Patch 6: dsv41::attention_fp16() MUST fail compilation by default
    sm::models::Device d{};
    sm::kv::MlaCacheF16 c{};
    sm::models::AttentionWorkspace ws{};
    (void)sm::dsv41::attention_fp16(d, c, 1, nullptr, 1.0f, ws, nullptr, nullptr, false);
#elif NEG_CASE == 6
    // Patch 6: dsv41::index_topk() MUST fail compilation by default
    sm::models::Device d{};
    sm::indexer::Problem p{};
    sm::indexer::State s{};
    sm::indexer::Output o{};
    (void)sm::dsv41::index_topk<sm::indexer::KeyFormat::FP8, 1>(d, p, s, o, nullptr);
#endif
}
