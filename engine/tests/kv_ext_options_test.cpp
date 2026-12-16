#include "strata/core/kv_ext_runtime.hpp"
#include "strata/kernels/kv_kvarn_stream.hpp"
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

static int kvarn_policy_and_layout() {
    using namespace strata::kernels;
    for (uint32_t bits = 2; bits <= 8; ++bits) {
        KvExtPolicy raw{}, policy{};
        raw.format = kv_ext_kvarn_format_for_bits(bits);
        raw.max_context = 524288;
        raw.cuda_sm = 74;
        CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::Architecture);
        raw.cuda_sm = 75;
        raw.streaming = true;
        CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
        CHECK(policy.streaming && policy.format == raw.format);
        raw.streaming = false;
        CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
        const auto* traits = strata::core::kv_ext_traits(policy.format);
        CHECK(traits && traits->bits == bits && traits->is_kvarn);
        CHECK(traits->draft_format == (bits <= 4 ? KvExtFormat::Q4_0 : KvExtFormat::Int8));

        // Logical backing includes every sealable group, even with a smaller device pool.
        KvExtLayout layout{};
        CHECK(kv_ext_layout(policy.max_context, policy.tail_tokens, policy.rewind_horizon,
                            traits->group_tokens, 2, 256, layout, bits));
        CHECK(layout.groups == 4095);
        CHECK(layout.record_plane_bytes == 4095ull * 4 * (2048 * bits + 768));
        CHECK(layout.ring_capacity == 512 && layout.ring_bytes == 1048576);
        CHECK(kvarn_stage_bytes(256, layout.group_plane_bytes) == 4 * layout.group_plane_bytes);
        CHECK(kvarn_prompt_bytes(256, kv_ext_kvarn_record_bytes(bits)) ==
              4 * layout.group_plane_bytes + 8192 * (512 * bits + 4) + 16);
        for (uint32_t rows : {1u, 127u, 128u, 129u, 255u, 256u, 257u, 2048u}) {
            for (uint32_t pos = 2048; pos < 2048 + 128; ++pos) {
                const uint32_t first = kv_ext_sealed_until(pos, policy.tail_tokens, 128);
                const uint32_t end = kv_ext_sealed_until(pos + rows, policy.tail_tokens, 128);
                CHECK(2 * ((end - first) / 128) * layout.group_plane_bytes <=
                      kvarn_stage_bytes(rows, layout.group_plane_bytes));
            }
        }
    }
    return 0;
}

static int kvarn_rewind_sources() {
    using namespace strata::kernels;
    KvExtDesc desc{};
    desc.format = static_cast<uint32_t>(KvExtFormat::Kvarn4);
    desc.max_context = 524288;
    desc.tail_tokens = desc.rewind_horizon = 128;
    desc.ring_mask = 511;
    // A speculative window crosses a seal at the residency boundary. The first
    // query still needs the exact row even if the next query has sealed it.
    constexpr uint32_t start = 196607, row = 196352;
    const auto retained = kv_ext_retained_lower_bound(start + 2, 128, 128, 128);
    CHECK(retained == row);
    const auto pending = kv_ext_sealed_until(start + 2, 128, 128);
    const auto before = kv_ext_classify(desc, start, row, start, 2, retained, pending);
    CHECK(before.kind == KvExtSourceKind::Ring && before.index == 256);
    const auto after = kv_ext_classify(desc, start + 1, row, start, 2, retained, pending);
    CHECK(after.kind == KvExtSourceKind::Sealed && after.index == 1534);

    // Rejection restores the committed frontier. A stale sealed copy cannot
    // satisfy a query until the next window prepares the group again.
    const auto committed = kv_ext_sealed_until(start, 128, 128);
    CHECK(kv_ext_classify(desc, start + 1, row, start, 2, retained, committed).kind ==
          KvExtSourceKind::ErrorMissing);
    CHECK(kv_ext_classify(desc, start, row, start, 1, retained, committed).kind == KvExtSourceKind::Ring);
    CHECK(kv_ext_classify(desc, start, start + 1, start, 2, retained, pending).kind ==
          KvExtSourceKind::ErrorMissing);
    return 0;
}

int main() {
    using namespace strata::kernels;
    using strata::program::extended_kv_option;
    CHECK(kvarn_policy_and_layout() == 0);
    CHECK(kvarn_rewind_sources() == 0);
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
