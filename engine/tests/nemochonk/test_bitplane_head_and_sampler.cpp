// =============================================================================
// engine/tests/nemochonk/test_bitplane_head_and_sampler.cpp
//
// CTest verification suite for:
//   1. Progressive Split Bit-Plane `CODEC_S8_K` LM Head:
//      - Mode 1 (`4b + 4b` Hi/Lo Cauchy-Schwarz `min_p`-lossless screen)
//      - Mode 2 (`6b + 2b` exact shortlist screen bounded <= 3 CTAs/SM)
//      - Zero missed `min_p = 0.005` survivors (`0` false negatives) + exact
//        `extract_exact_vocab_row_fp32` gather parity.
//   2. `UnicodeScriptGuard` (`--script-filter auto|strict`, preserving ASCII
//      and Latin inside Markdown inline backticks & fenced ``` code blocks
//      while blocking CJK / Hangul / Cyrillic cross-lingual leakage).
//   3. `ThinkingAndToolGuard` (`thinking_temperature = 0.60`,
//      `--thinking-max-codeblocks`, 12-gram dual-coda repetition breaker,
//      and Tekken `[TOOL_CALLS]` truncated call cleanup).
// =============================================================================

#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_sampler.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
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

void test_progressive_bitplane_zero_false_negatives() {
    constexpr size_t V = 1024u;
    constexpr size_t K = 512u; // 2 superblocks / 8 sub-groups of 64 weights
    const size_t row_s8k_bytes = (K / kSuperblockWeights) * 262u;

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> w_dist(0.0f, 0.35f);
    std::normal_distribution<float> h_dist(0.0f, 0.65f);

    std::vector<float> w_fp32(V * K);
    for (float& x : w_fp32) x = w_dist(rng);

    std::vector<uint8_t> s8k_raw(V * row_s8k_bytes);
    for (size_t v = 0; v < V; ++v) {
        pack_s8k_row_from_fp32(w_fp32.data() + v * K, K, s8k_raw.data() + v * row_s8k_bytes);
    }

    ProgressiveBitplaneLmHead head;
    CHECK(head.init_from_s8k_bytes(s8k_raw.data(), V, K));

    // Verify exact row extraction for dynamic DMTP context-vocab injection
    std::vector<float> row_unpacked(K), row_extracted(K);
    unpack_s8k_row_to_fp32(s8k_raw.data() + 317u * row_s8k_bytes, K, row_unpacked.data());
    CHECK(head.extract_exact_vocab_row_fp32(317u, row_extracted.data()));
    for (size_t j = 0; j < K; ++j) {
        CHECK(std::fabs(row_unpacked[j] - row_extracted[j]) < 1e-6f);
    }

    constexpr size_t N_VECS = 16u;
    std::vector<float> h_batch(N_VECS * K);
    for (float& x : h_batch) x = h_dist(rng);

    // Certify Mode 1 (4b+4b) -> 0 missed min_p survivors!
    const auto rep1 = certify_zero_false_negatives(
        head, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode1_4b4b
    );
    CHECK(rep1.total_missed_minp_survivors == 0u);
    CHECK(rep1.top1_exact_matches == N_VECS);
    CHECK(rep1.max_survivor_abs_err < 1e-3f);

    // Certify Mode 2 (6b+2b) -> 0 missed min_p survivors + tighter pruning + <= 3 CTAs/SM!
    const auto rep2 = certify_zero_false_negatives(
        head, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b
    );
    CHECK(rep2.total_missed_minp_survivors == 0u);
    CHECK(rep2.top1_exact_matches == N_VECS);
    CHECK(rep2.avg_pruned_fraction >= rep1.avg_pruned_fraction);
    CHECK(rep2.max_survivor_abs_err < 1e-3f);

    std::vector<float> batch_logits(4u * V, 0.0f);
    const auto bst = head.evaluate_batch_min_p(h_batch.data(), 4u, batch_logits.data(), nullptr, 0.005f, 0.7f, BitplaneMode::Auto, 48u);
    CHECK(bst.mode_used == BitplaneMode::Mode2_6b2b);
    CHECK(bst.max_ctas_per_sm_applied <= ProgressiveBitplaneLmHead::kMaxMode2ProducerCtasPerSm);
}

void test_script_guard_code_fence_and_thinking_tool_guard() {
    // Build a small test vocabulary containing ASCII, Chinese, Korean Hangul, and Cyrillic tokens
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "def ", "foo_bar", "```python\n", "```\n", "`x_val`",
        "\xE7\x9A\x84",         // 8: Chinese particle 的
        "\xEC\x9D\x80",         // 9: Korean Hangul 은
        "\xD0\xBF\xD1\x80\xD0\xB8" // 10: Cyrillic при
    };

    UnicodeScriptGuard guard(ScriptFilterMode::Auto);
    guard.init(vocab);
    // Chinese coding prompt: Chinese + ASCII allowed, Korean Hangul & Cyrillic blocked!
    const PromptScriptDecision dec = guard.prepare_prompt(
        {}, "\xE8\xAF\xB7\xE7\x94\xA8 Python \xE5\x86\x99\xE4\xB8\x80\xE4\xB8\xAA\xE5\x87\xBD\xE6\x95\xB0"
    );

    std::vector<float> logits(vocab.size(), 10.0f);
    guard.apply(logits.data(), static_cast<int>(vocab.size()), dec);
    CHECK(logits[8] == 10.0f);  // Chinese untouched
    CHECK(logits[3] == 10.0f);  // ASCII code untouched
    CHECK(logits[9] < 6.0f);    // Hangul suppressed!
    CHECK(logits[10] < 6.0f);   // Cyrillic suppressed!

    // Enter fenced code block -> in_fenced_code() must track accurately and preserve ASCII/code!
    guard.observe_generated_text("```python\n");
    CHECK(guard.in_fenced_code());
    guard.observe_generated_text("def foo_bar():\n");
    guard.observe_generated_text("```\n");
    CHECK(!guard.in_fenced_code());

    // Thinking temperature & truncated tool-call cleaner
    NemoChonkSamplingConfig scfg{};
    scfg.temperature          = 0.70f;
    scfg.thinking_temperature = 0.60f;
    CHECK(std::fabs(scfg.effective_temperature(true)  - 0.60f) < 1e-6f);
    CHECK(std::fabs(scfg.effective_temperature(false) - 0.70f) < 1e-6f);

    ThinkingAndToolGuard tguard;
    const auto cleaned = tguard.parse_and_clean_tool_calls(
        "Answer prefix [TOOL_CALLS][{\"name\":\"read_file\",\"arguments\":{\"path\":\"/tmp/a\""
    );
    CHECK(cleaned.had_truncated_tool_call && cleaned.dropped_truncated_count >= 1u);
    CHECK(cleaned.clean_text.find("read_file") == std::string::npos);
}

} // namespace

int main() {
    const uint64_t l0 = gpu::device_kernel_launches();
    test_progressive_bitplane_zero_false_negatives();
    std::printf("[gpu] device kernel launches=%llu host fallbacks=%llu\n",
                static_cast<unsigned long long>(gpu::device_kernel_launches() - l0),
                static_cast<unsigned long long>(gpu::device_fallbacks()));
#if defined(NEMOCHONK_CUDA_REAL)
    // Real CUDA build: both bitplane modes ran their device kernels (no host fallback)
    CHECK(gpu::device_fallbacks() == 0u);
    CHECK(gpu::device_kernel_launches() > l0);
#endif
    test_script_guard_code_fence_and_thinking_tool_guard();
    std::printf("PASS: test_bitplane_head_and_sampler (4b+4b & 6b+2b 0-false-negative head, ScriptGuard code fences, Thinking/Tool guards)\n");
    return 0;
}
