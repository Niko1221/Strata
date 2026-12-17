#include "strata/core/kv_ext_runtime.hpp"
#include "strata/kernels/kv_kvarn_stream.hpp"
#include "strata/hy4flash_gguf/engine.hpp"
#include "strata/program/kv_options.hpp"
#include "strata/spec/ubtree.hpp"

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
    for (uint32_t bits = 2; bits <= 8; ++bits) for (uint32_t v = 2; v <= 8; ++v) {
        if (!kv_ext_kvarn_pair_compiled(bits, v)) continue;
        KvExtPolicy raw{}, policy{};
        raw.format = kv_ext_kvarn_format_for_pair(bits, v);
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
        CHECK(traits && traits->k_bits == bits && traits->v_bits == v && traits->is_kvarn);
        CHECK(traits->draft_format == (bits <= 4 ? KvExtFormat::Q4_0 : KvExtFormat::Int8));

        // Logical backing includes every sealable group, even with a smaller device pool.
        KvExtLayout layout{};
        CHECK(kv_ext_layout(policy.max_context, policy.tail_tokens, policy.rewind_horizon,
                            traits->group_tokens, 2, 256, layout, bits, v));
        CHECK(layout.groups == 4095);
        CHECK(layout.k_plane_bytes == 4095ull * 4 * (2048 * bits + 768));
        CHECK(layout.v_plane_bytes == 4095ull * 4 * (2048 * v + 768));
        CHECK(layout.ring_capacity == 512 && layout.ring_bytes == 1048576);
        const auto group = layout.k_group_bytes + layout.v_group_bytes;
        CHECK(kvarn_stage_bytes(256, layout.k_group_bytes, layout.v_group_bytes) == 2 * group);
        CHECK(kvarn_prompt_bytes(256, kv_ext_kvarn_record_bytes(bits), kv_ext_kvarn_record_bytes(v)) ==
              2 * group + 8192 * (256 * (bits + v) + 4) + 16);
        for (uint32_t rows : {1u, 127u, 128u, 129u, 255u, 256u, 257u, 2048u}) {
            for (uint32_t pos = 2048; pos < 2048 + 128; ++pos) {
                const uint32_t first = kv_ext_sealed_until(pos, policy.tail_tokens, 128);
                const uint32_t end = kv_ext_sealed_until(pos + rows, policy.tail_tokens, 128);
                CHECK(((end - first) / 128) * group <=
                      kvarn_stage_bytes(rows, layout.k_group_bytes, layout.v_group_bytes));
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

static int tree_bounds() {
    using namespace strata::kernels;
    using strata::spec::TreePlan;
    // Positive tail overlays also use extended storage. They must keep the
    // ordinary DFlash2 adaptive histogram and PCIe admissions.
    for (auto fmt : {KvExtFormat::Int8, KvExtFormat::Q4_0, KvExtFormat::K8V4}) {
        KvExtPolicy raw{}, policy{};
        raw.format = fmt;
        raw.max_context = 16384;
        raw.cuda_sm = 86;
        raw.has_tail = true;
        raw.tail_tokens = 128;
        CHECK(kv_ext_validate_policy(raw, policy) == KvExtPolicyError::None);
        const bool kvarn = kv_ext_is_kvarn(static_cast<uint32_t>(policy.format));
        CHECK(policy.tail_tokens == 128 && !kvarn);
        CHECK(!strata::spec::CommittedRoutes::fetch_exclusion(kvarn, 1));
    }
    // Every legal tail for the 512K baseline, including exact-only and
    // zero-tail. Every legal tree start precedes the exact-QSA limit.
    for (int tail = 0; tail <= 524288; tail += 128) {
        for (int base = 0; base < 2051; ++base) {
            const int cap = kv_ext_tree_cap(base, TreePlan::kMaxT, tail);
            CHECK(cap >= 1 && cap <= TreePlan::kMaxT);
            const auto before = kv_ext_sealed_until(base, tail, 128);
            CHECK(kv_ext_sealed_until(base + cap - 1, tail, 128) == before);
            if (cap < TreePlan::kMaxT) {
                CHECK(kv_ext_sealed_until(base + cap, tail, 128) == before + 128);
                CHECK(kv_ext_tree_cap(base + cap, TreePlan::kMaxT, tail) == TreePlan::kMaxT);
            }
        }
    }
    TreePlan tree{};
    tree.T = 5;
    tree.parent[0] = -1;
    tree.parent[3] = 1;
    tree.parent[4] = 2;
    for (int i = 1; i < tree.T; ++i) {
        const int p = tree.parent[i];
        tree.depth[i] = tree.depth[p] + 1;
        tree.anc_mask[i] = tree.anc_mask[p] | (1u << p);
    }
    CHECK(tree.valid_ancestry(5));
    const int32_t accepted[]{0, 2, 4}, sibling[]{0, 1, 4}, repeated[]{0, 2, 2};
    CHECK(TreePlan::valid_path(tree.parent, 5, accepted, 3));
    CHECK(!TreePlan::valid_path(tree.parent, 4, accepted, 3));
    CHECK(!TreePlan::valid_path(tree.parent, 5, sibling, 3));
    CHECK(!TreePlan::valid_path(tree.parent, 5, repeated, 3));
    strata::spec::CommittedRoutes routes(2);
    std::vector<float> counts(10);
    const int32_t ids[]{1, 2, 4, 3, 1, 2, 4, 3, 2, 0};
    routes.append(1, ids, 4);
    CHECK(!routes.credit(counts, 5, 2, 5, accepted, 3));
    routes.append(1, ids + 4, 6);
    CHECK(!routes.credit(counts, 5, 2, 5, repeated, 3));
    CHECK(routes.credit(counts, 5, 2, 5, accepted, 3));
    CHECK(counts == std::vector<float>({0,0,0,0,0, 1,2,3,0,0}));
    // Siblings 1 and 3 both route experts 3 and 4. Counting even one
    // speculative visit could evict a cold expert at the default threshold.
    for (int mode : {1, 2}) {
        CHECK(routes.fetch_exclusion(true, mode) != nullptr);
        CHECK(routes.fetch_exclusion(false, mode) == nullptr);
        CHECK(counts[8] == 0 && counts[9] == 0);
    }
    CHECK(routes.fetch_exclusion(true, 0) == nullptr);
    routes.reset();
    routes.append(0, ids, 4);
    CHECK(routes.credit(counts, 5, 2, 2, nullptr, 1));
    CHECK(counts == std::vector<float>({0,1,1,0,0, 1,2,3,0,0}));
    tree.anc_mask[4] |= 1u << 1;
    CHECK(!tree.valid_ancestry(5) && tree.valid_ancestry(4));
    return 0;
}

int main() {
    using namespace strata::kernels;
    using strata::program::extended_kv_option;
    CHECK(kvarn_policy_and_layout() == 0);
    CHECK(tree_bounds() == 0);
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
