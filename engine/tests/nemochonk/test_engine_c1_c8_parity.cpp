// =============================================================================
// engine/tests/nemochonk/test_engine_c1_c8_parity.cpp
//
// End-to-end 44-block Megatron topology, Graph-Capture replay, and C1..C8
// continuous batching verification:
//   1. Scaled 44-block / 72-sublayer (`32 GDP + 8 NoPE DSA + 4 Dense + 28 MoE`)
//      load-time capture of all 7 bucketed zero-doorbell graphs `{1,2,4,8,16,32,64}`
//      + 14 warmup passes with pad-row zeroing and GDP state sanitizing.
//   2. Bitwise / exact numerical parity between Graph-Captured execution,
//      Eager execution, and `forward_naive_fp32_oracle`.
//   3. Bitwise identity between `C1` solo decode and `C8` 8-slot concurrent
//      continuous batching (`std::memcmp == 0` on FP32 logits & greedy tokens).
//   4. Short-prompt folding (`<= short_read_limit`) into active decode windows
//      and active decode preemption over multi-chunk long prefills.
// =============================================================================

#include "strata/nemochonk/nemochonk_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

ModelConfig make_scaled_44block_config() {
    ModelConfig cfg{};
    cfg.dim                 = 64u;
    cfg.vocab_size          = 256u;
    cfg.n_logical_sublayers = 72u;
    cfg.n_megatron_blocks   = 44u;
    cfg.n_gdp_layers        = 32u;
    cfg.gdp_heads           = 2u;
    cfg.gdp_dk              = 32u;
    cfg.gdp_dv              = 16u;
    cfg.gdp_householder_p   = 3u;
    cfg.n_dsa_layers        = 8u;
    cfg.dsa_q_heads         = 4u;
    cfg.dsa_kv_heads        = 1u;
    cfg.dsa_head_dim        = 32u;
    cfg.dsa_kv_latent_dim   = 64u;
    cfg.dsa_idx_heads       = 2u;
    cfg.dsa_idx_dim         = 16u;
    cfg.dsa_topk            = 16u;
    cfg.n_dense_layers      = 4u;
    cfg.dense_hidden_dim    = 128u;
    cfg.n_moe_layers        = 28u;
    cfg.n_experts           = 8u;
    cfg.experts_top_k       = 2u;
    cfg.latent_dim          = 32u;
    cfg.expert_hidden_dim   = 128u;
    cfg.shared_hidden_dim   = 64u;
    cfg.blocks              = make_production_44_blocks();
    return cfg;
}

void test_44block_graph_vs_oracle_and_c1_vs_c8_identity() {
    const ModelConfig cfg = make_scaled_44block_config();
    CHECK(cfg.blocks.size() == 44u);

    const auto weights = NemoChonkModelWeights::make_synthetic_for_test(cfg, 20261218ull, CODEC_MXFP4);
    std::string err;
    CHECK(weights.validate(&err));

    NemoChonkEngineOptions opts{};
    opts.max_running      = 8u;
    opts.max_context      = 512u;
    opts.kv_format        = KvCacheFormat::K8V4_Paged;
    opts.short_read_limit = 8u;
    opts.chunk_size       = 16u;
    opts.enable_graphs    = true;

    NemoChonkBatchEngine engine;
    CHECK(engine.init(weights, opts, &err));
    CHECK(engine.capture_and_warmup_graphs(&err));
    CHECK(engine.graph_bucket_count() == 7u);
    CHECK(engine.graph_warmup_passes() == 14u);

    // 1) Graph-captured vs Eager vs Naive FP32 Oracle
    const std::vector<int32_t> seq = {11, 42, 7, 99, 123, 5};
    std::vector<float> logits_graph, logits_eager, logits_oracle;
    CHECK(engine.forward_tokens(0u, seq.data(), static_cast<uint32_t>(seq.size()), &logits_graph, nullptr, false, &err));
    engine.reset_slot(0u);
    CHECK(engine.forward_tokens(0u, seq.data(), static_cast<uint32_t>(seq.size()), &logits_eager, nullptr, true, &err));
    CHECK(engine.forward_naive_fp32_oracle(seq.data(), static_cast<uint32_t>(seq.size()), &logits_oracle, nullptr, &err));

    CHECK(logits_graph.size() == cfg.vocab_size);
    CHECK(std::memcmp(logits_graph.data(), logits_eager.data(), cfg.vocab_size * sizeof(float)) == 0);
    float max_oracle_diff = 0.0f;
    for (size_t i = 0; i < cfg.vocab_size; ++i) {
        max_oracle_diff = std::max(max_oracle_diff, std::fabs(logits_graph[i] - logits_oracle[i]));
    }
    CHECK(max_oracle_diff < 1e-4f);
    CHECK(engine.graph_launch_count() >= 1u);

    // 2) C1 Solo Decode vs C8 8-Slot Concurrent Batching Bitwise Identity + Short-Prompt Folding + Preemption
    engine.reset_all_slots();
    const std::vector<int32_t> target_prompt = {3, 19, 88, 64};
    CHECK(engine.submit_request(0u, target_prompt, 5u, -1, 100u, &err));
    CHECK(engine.run_until_all_finished(200u, &err));
    const std::vector<int32_t> solo_tokens = engine.slot(0u).generated_tokens;
    const std::vector<float>   solo_logits = engine.slot(0u).last_logits;
    CHECK(solo_tokens.size() == 5u);

    // Now run the exact same request in slot 3 alongside 7 other slots (mix of short folded prompts and long multi-chunk prompts!)
    engine.reset_all_slots();
    for (uint32_t s = 0; s < 8u; ++s) {
        if (s == 3u) {
            CHECK(engine.submit_request(s, target_prompt, 5u, -1, 200u + s, &err));
        } else if (s % 2u == 0u) {
            // Long prompt (36 tokens > short_read_limit=8, chunk_size=16 -> 3 prefill chunks, preempted by active decode!)
            std::vector<int32_t> long_p(36u);
            for (uint32_t t = 0; t < 36u; ++t) long_p[t] = static_cast<int32_t>((s * 17u + t * 5u) % cfg.vocab_size);
            CHECK(engine.submit_request(s, long_p, 4u, -1, 200u + s, &err));
        } else {
            // Short prompt (<= 8 tokens -> folded straight into batched decode windows!)
            std::vector<int32_t> short_p = {static_cast<int32_t>(10u + s), static_cast<int32_t>(20u + s), static_cast<int32_t>(30u + s)};
            CHECK(engine.submit_request(s, short_p, 5u, -1, 200u + s, &err));
        }
    }

    uint32_t saw_folded = 0u, saw_preempt = 0u;
    for (uint32_t step = 0; step < 500u && engine.has_unfinished_slots(); ++step) {
        BatchStepReport rep{};
        CHECK(engine.step_continuous_batch(&rep, &err));
        saw_folded  += rep.folded_short_prompt_slots;
        saw_preempt += rep.preempted_long_prefill ? 1u : 0u;
    }
    CHECK(!engine.has_unfinished_slots());
    CHECK(saw_folded >= 1u);
    CHECK(saw_preempt >= 1u);

    // Slot 3 in C8 batch MUST match C1 solo generation bit-for-bit!
    CHECK(engine.slot(3u).generated_tokens == solo_tokens);
    CHECK(engine.slot(3u).last_logits.size() == solo_logits.size());
    CHECK(std::memcmp(engine.slot(3u).last_logits.data(), solo_logits.data(), solo_logits.size() * sizeof(float)) == 0);
}

} // namespace

int main() {
    const uint64_t l0 = gpu::device_kernel_launches();
    test_44block_graph_vs_oracle_and_c1_vs_c8_identity();
    std::printf("[gpu] device kernel launches=%llu host fallbacks=%llu\n",
                static_cast<unsigned long long>(gpu::device_kernel_launches() - l0),
                static_cast<unsigned long long>(gpu::device_fallbacks()));
#if defined(NEMOCHONK_CUDA_REAL)
    // Real CUDA build: GDP scan + WideResidual write + DSA envelope ran on the device
    CHECK(gpu::device_fallbacks() == 0u);
    CHECK(gpu::device_kernel_launches() > l0);
#endif
    std::printf("PASS: test_engine_c1_c8_parity (44-block 7-bucket graphs, oracle parity, C1==C8 bitwise, short-read fold, prefill preemption)\n");
    return 0;
}
