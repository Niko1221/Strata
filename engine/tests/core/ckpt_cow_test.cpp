// tests/core/ckpt_cow_test.cpp - standalone CPU unit tests for STRATA_CKPT_COW=1 (header-only, no GPU).
#include "strata/core/ckpt_cow.hpp"
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

using strata::core::ConversationCheckpoint;
using strata::core::ckpt_block_pos;
using strata::core::ckpt_cow_parse;
using strata::core::ckpt_dead;
using strata::core::ckpt_freeze_shared;
using strata::core::ckpt_gdn;
using strata::core::ckpt_is_shared;
using strata::core::ckpt_ple;
using strata::core::ckpt_reset_shared;
using strata::core::ckpt_tails;

static ConversationCheckpoint make_ckpt(uint8_t seed, size_t n_gdn = 4096) {
    ConversationCheckpoint c;
    c.ids = {10, 20, 30, 40};
    c.used = 7;
    c.pinned = true;
    c.dev_tag = 42;
    c.gdn.resize(n_gdn);
    for (size_t i = 0; i < n_gdn; ++i) c.gdn[i] = (uint8_t) ((seed + i) & 0xFFu);
    c.ple = {seed, (uint8_t) (seed + 1)};
    c.tails = {(uint8_t) (seed + 2), (uint8_t) (seed + 3), (uint8_t) (seed + 4)};
    c.dead = {(uint8_t) (seed + 5)};
    c.block_pos = {(uint8_t) (seed + 6), (uint8_t) (seed + 7), 0, 0};
    return c;
}

static void test_strict_env_parser() {
    CHECK(!ckpt_cow_parse(nullptr));
    CHECK(!ckpt_cow_parse(""));
    CHECK(!ckpt_cow_parse("0"));
    CHECK(!ckpt_cow_parse("2"));
    CHECK(!ckpt_cow_parse("true"));
    CHECK(!ckpt_cow_parse("10"));
    CHECK(!ckpt_cow_parse(" 1"));
    CHECK(!ckpt_cow_parse("1 "));
    CHECK(ckpt_cow_parse("1"));
}

static void test_default_off_unfrozen_identity() {
    ConversationCheckpoint a = make_ckpt(0x11);
    CHECK(!ckpt_is_shared(a));
    const uint8_t* p_a = ckpt_gdn(a).data();
    ConversationCheckpoint b = a;
    CHECK(!ckpt_is_shared(b));
    CHECK(ckpt_gdn(b).data() != p_a);   // legacy deep copy when not frozen
    CHECK(ckpt_gdn(a) == ckpt_gdn(b));
    CHECK(a.bytes() == b.bytes());
}

static void test_freeze_zero_copy_and_immutability() {
    ConversationCheckpoint orig = make_ckpt(0x37, 8192);
    const uint8_t* raw_gdn = orig.gdn.data();
    const uint8_t* raw_ple = orig.ple.data();
    const size_t expected_bytes = orig.bytes();

    // Freeze moves vectors into shared_payload with zero memcpy!
    ckpt_freeze_shared(orig);
    CHECK(ckpt_is_shared(orig));
    CHECK(orig.gdn.empty() && orig.ple.empty() && orig.tails.empty() && orig.dead.empty() && orig.block_pos.empty());
    CHECK(ckpt_gdn(orig).data() == raw_gdn);
    CHECK(ckpt_ple(orig).data() == raw_ple);
    CHECK(ckpt_gdn(orig).size() == 8192);
    CHECK(orig.shared_payload.use_count() == 1);
    CHECK(orig.bytes() >= expected_bytes);

    // 32 slots copying orig share the exact same backing pointer (0 bytes copied)!
    std::vector<ConversationCheckpoint> slots;
    slots.reserve(32);
    for (int s = 0; s < 32; ++s) slots.push_back(orig);
    CHECK(orig.shared_payload.use_count() == 33);
    for (int s = 0; s < 32; ++s) {
        CHECK(ckpt_is_shared(slots[(size_t) s]));
        CHECK(ckpt_gdn(slots[(size_t) s]).data() == raw_gdn);
        CHECK(ckpt_ple(slots[(size_t) s]).data() == raw_ple);
        CHECK(ckpt_tails(slots[(size_t) s]).size() == 3);
        CHECK(ckpt_dead(slots[(size_t) s]).size() == 1);
        CHECK(ckpt_block_pos(slots[(size_t) s]).size() == 4);
        CHECK(slots[(size_t) s].dev_tag == 42);
        CHECK(slots[(size_t) s].pinned);
    }

    // Reusing one checkpoint via ckpt_reset_shared + overwrite NEVER mutates any other slot!
    ConversationCheckpoint reused = slots[0];
    CHECK(orig.shared_payload.use_count() == 34);
    ckpt_reset_shared(reused);
    CHECK(!ckpt_is_shared(reused));
    CHECK(orig.shared_payload.use_count() == 33);
    reused.gdn.assign(8192, 0xAA);
    CHECK(ckpt_gdn(reused)[0] == 0xAA);
    CHECK(ckpt_gdn(slots[1])[0] == 0x37);   // untouched!
    CHECK(ckpt_gdn(orig)[0] == 0x37);

    // Idempotent second freeze on already-shared checkpoint and empty checkpoint.
    ckpt_freeze_shared(orig);
    CHECK(ckpt_gdn(orig).data() == raw_gdn);
    ConversationCheckpoint empty;
    ckpt_freeze_shared(empty);
    CHECK(!ckpt_is_shared(empty));
}

static void test_recursive_stage_parts() {
    ConversationCheckpoint root = make_ckpt(0x55, 1024);
    root.stage_parts.push_back(make_ckpt(0x66, 512));
    root.stage_parts.push_back(make_ckpt(0x77, 256));
    const uint8_t* p0 = root.stage_parts[0].gdn.data();
    const uint8_t* p1 = root.stage_parts[1].gdn.data();

    ckpt_freeze_shared(root);
    CHECK(ckpt_is_shared(root));
    CHECK(ckpt_is_shared(root.stage_parts[0]));
    CHECK(ckpt_is_shared(root.stage_parts[1]));
    CHECK(ckpt_gdn(root.stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(root.stage_parts[1]).data() == p1);

    ConversationCheckpoint copy = root;
    CHECK(copy.stage_parts.size() == 2);
    CHECK(ckpt_gdn(copy.stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(copy.stage_parts[1]).data() == p1);
    CHECK(root.stage_parts[0].shared_payload.use_count() == 2);

    ckpt_reset_shared(copy);
    CHECK(!ckpt_is_shared(copy));
    CHECK(!ckpt_is_shared(copy.stage_parts[0]));
    CHECK(root.stage_parts[0].shared_payload.use_count() == 1);

    // Multi-GPU layer-split round trip (conversation_checkpoints_split -> conversation_checkpoints_merge)
    // MUST preserve frozen stage_parts shared_payload without dropping or copying bytes!
    std::vector<ConversationCheckpoint> checks;
    checks.push_back(root);
    auto split = strata::core::conversation_checkpoints_split(std::move(checks), 2);
    CHECK(split.stage0.size() == 1);
    CHECK(split.parts.size() == 2 && split.parts[0].size() == 1 && split.parts[1].size() == 1);
    CHECK(ckpt_is_shared(split.stage0[0]));
    CHECK(ckpt_is_shared(split.parts[0][0]));
    CHECK(ckpt_is_shared(split.parts[1][0]));
    CHECK(ckpt_gdn(split.parts[0][0]).data() == p0);
    CHECK(ckpt_gdn(split.parts[1][0]).data() == p1);

    std::vector<ConversationCheckpoint> merged;
    CHECK(strata::core::conversation_checkpoints_merge(std::move(split), merged));
    CHECK(merged.size() == 1 && merged[0].stage_parts.size() == 2);
    CHECK(ckpt_gdn(merged[0].stage_parts[0]).data() == p0);
    CHECK(ckpt_gdn(merged[0].stage_parts[1]).data() == p1);
    CHECK(ckpt_gdn(merged[0].stage_parts[0])[0] == 0x66);
    CHECK(ckpt_gdn(merged[0].stage_parts[1])[0] == 0x77);
}

int main() {
    test_strict_env_parser();
    test_default_off_unfrozen_identity();
    test_freeze_zero_copy_and_immutability();
    test_recursive_stage_parts();
    std::printf("ckpt_cow_test: ALL PASS\n");
    return 0;
}
