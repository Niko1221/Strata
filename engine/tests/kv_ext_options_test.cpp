#include "strata/core/kv_ext_runtime.hpp"
#include "strata/hy4flash_gguf/engine.hpp"
#include "strata/program/kv_options.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::string_view hy4(std::vector<std::string> args) {
    constexpr std::string_view values[] = {"--tokens-file", "--draft-model"};
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    const char* bad = strata::hy4_flash::unsupported_kv_option(static_cast<int>(argv.size()), argv.data(), values);
    return bad ? bad : "";
}
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (false)

int main() {
    using namespace strata::kernels;
    using strata::program::extended_kv_option;
    for (const std::string name : {"--k", "--v", "--kv-tail", "--kv-tail-tokens", "--kv-kvarn-iters", "--dump-follow-logits"}) {
        CHECK(extended_kv_option(name) == name);
        CHECK(hy4({"strata", "--serve", name, "128"}) == name);
        CHECK(hy4({"strata", name + "=128"}) == name);
        CHECK(hy4({"strata", "--model", name, "--tokens-file", name}).empty());
    }
    CHECK(!extended_kv_option("--kv"));
    CHECK(!extended_kv_option("--kv-resident"));
    CHECK(hy4({"strata", "--kv", "kvarn4"}) == "--kv");
    CHECK(hy4({"strata", "--kv=kvarn8"}) == "--kv");
    CHECK(hy4({"strata", "--kv", "fp16", "--draft-model", "--kv=kvarn4"}).empty());
    CHECK(hy4({"strata", "--kv", "--kv-tail"}) == "--kv");

    strata::core::KvExtOptions parsed;
    CHECK(parsed.parse("--kv-tail", "0") && parsed.tail == 0);
    CHECK(parsed.parse("--kv-tail-tokens", "128") && parsed.tail_alias == 128);
    CHECK(parsed.parse("--kv-kvarn-iters", "16") && parsed.iterations == 16);
    for (const auto* bad : {"", "-1", "128k", "4294967296", " 128", "12.8"})
        CHECK(!parsed.parse("--kv-tail", bad) && parsed.tail == 0);
    CHECK(!parsed.parse("--kv-unknown", "128"));

    KvExtPolicy raw{}, policy{};
    using strata::core::KvExtOptions;
    using strata::core::kv_ext_traits;
    CHECK(parsed.resolve("kvarn4", 32768, raw));  // conflicting aliases
    CHECK(parsed.parse("--kv-tail-tokens", "0") && !parsed.resolve("kvarn4", 32768, raw));
    CHECK(raw.has_tail && !raw.tail_tokens && raw.has_iterations && raw.iterations == 16);
    CHECK(!parsed.parse("--k", "") && !parsed.parse("--v", "--kv-tail"));
    CHECK(!parsed.resolve("q4", 32768, raw) && raw.format == KvExtFormat::Q4_0);
    CHECK(parsed.resolve("unknown", 32768, raw));

    KvExtOptions sides;
    CHECK(sides.parse("--v", "q4") && !sides.resolve("int8", 32768, raw));
    CHECK(raw.format == KvExtFormat::K8V4 && kv_ext_traits(raw.format)->draft_format == KvExtFormat::Int8);
    CHECK(sides.parse("--v", "int8") && !sides.resolve("k8v4", 32768, raw) && raw.format == KvExtFormat::Int8);
    sides = {};
    CHECK(sides.parse("--k", "q4_0") && !sides.resolve("k8v4", 32768, raw) && raw.format == KvExtFormat::Q4_0);
    CHECK(sides.resolve("int8", 32768, raw));
    CHECK(sides.parse("--k", "k8v4") && sides.resolve("int8", 32768, raw));
    CHECK(sides.parse("--k", "kvarn6") && sides.resolve("int8", 32768, raw));
    CHECK(!sides.resolve("kvarn4", 32768, raw) && raw.format == kv_ext_kvarn_format_for_pair(6, 4));
    sides = {};
    CHECK(sides.parse("--v", "kvarn5") && !sides.resolve("kvarn7", 32768, raw));
    CHECK(raw.format == kv_ext_kvarn_format_for_pair(7, 5));
    CHECK(sides.parse("--v", "kvarn9") && sides.resolve("kvarn7", 32768, raw));

    unsigned pairs = 0;
    for (unsigned k = 2; k <= 8; ++k) {
        for (unsigned v = 2; v <= 8; ++v) {
            CHECK(sides.parse("--k", "kvarn" + std::to_string(k)));
            CHECK(sides.parse("--v", "kvarn" + std::to_string(v)));
            const char* why = sides.resolve("fp16", 32768, raw);
            CHECK((why == nullptr) == kv_ext_kvarn_pair_compiled(k, v));
            if (why) continue;
            ++pairs;
            CHECK(raw.format == kv_ext_kvarn_format_for_pair(k, v));
            const auto* traits = kv_ext_traits(raw.format);
            CHECK(traits && traits->k_bits == k && traits->v_bits == v);
            CHECK(traits->draft_format == (k <= 4 ? KvExtFormat::Q4_0 : KvExtFormat::Int8));
            if (k == v) CHECK(raw.format == kv_ext_kvarn_format_for_bits(k));
            raw.cuda_sm = 75;
            CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
            CHECK(policy.tail_tokens == 128 && policy.iterations == 16);
        }
    }
#if defined(STRATA_KVARN_ALL_PAIRS)
    CHECK(pairs == 49);
#elif defined(STRATA_KVARN_K_GE_V)
    CHECK(pairs == 28);
#else
    CHECK(pairs == 17);
#endif
    raw = {};
    raw.format = KvExtFormat::Kvarn4;
    raw.max_context = 32768;
    raw.cuda_sm = 75;
    CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
    CHECK(policy.tail_tokens == 128 && policy.rewind_horizon == 128 && policy.iterations == 16);
    raw.has_tail = true;
    raw.tail_tokens = raw.max_context;
    CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
    CHECK(kv_ext_ring_capacity(policy.tail_tokens, policy.rewind_horizon, kKvExtGroupTokens, policy.max_context) == 32768);
    raw.tail_tokens = 129;
    CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::Tail);
    raw.tail_tokens = 128;
    raw.format = KvExtFormat::Fp16;
    CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::Format);
    raw.format = KvExtFormat::K8V4;
    raw.streaming = true;
    CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::Streaming);
    std::puts("Extended K/V options and policy passed");
}
