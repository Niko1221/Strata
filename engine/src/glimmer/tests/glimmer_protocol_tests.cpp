// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Pure host unit tests for Muse-Glimmer wire protocol, BYIELD handling, multimodal prefix cache
// planning/clamping, and SWA/DFlash rollback prefix reuse (#11186, #10996).

#include "glimmer_protocol.hpp"
#include "glimmer_slot_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(c, m) check((c), (m), __LINE__)

void test_byield_command() {
    CHECK(is_byield_command("BYIELD"), "bare BYIELD recognized");
    CHECK(is_byield_command("BYIELD 0"), "BYIELD 0 recognized");
    CHECK(is_byield_command("BYIELD 7"), "BYIELD 7 recognized");
    CHECK(!is_byield_command("BYIELDX 0"), "BYIELDX rejected");
    CHECK(!is_byield_command("GEN 8 1,2,3"), "GEN not BYIELD");
    CHECK(!is_byield_command("STOP"), "STOP not BYIELD");
    std::printf("[PASS] test_byield_command\n");
}

void test_image_hash_and_bf16() {
    const uint8_t a[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x02};
    const uint8_t b[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x03};
    const uint64_t ha = hash_image_bytes(a, sizeof(a));
    const uint64_t hb = hash_image_bytes(b, sizeof(b));
    CHECK(ha != hb, "distinct bytes must hash differently");
    const uint64_t ca1 = mix_vision_config_hash(ha, 896, 14, 2, 6656);
    const uint64_t ca2 = mix_vision_config_hash(ha, 448, 14, 2, 6656);
    CHECK(ca1 != ca2, "vision geometry must affect mixed hash");

    constexpr int32_t kVocab = 200000;
    const int32_t id0 = make_vision_prefix_id(ca1, 0, kVocab);
    const int32_t id1 = make_vision_prefix_id(ca1, 1, kVocab);
    const int32_t idb0 = make_vision_prefix_id(mix_vision_config_hash(hb, 896, 14, 2, 6656), 0, kVocab);
    CHECK(id0 >= kVocab && id1 >= kVocab && idb0 >= kVocab, "vision prefix IDs must be >= vocab_size");
    CHECK(id0 != id1, "distinct token indices must yield distinct vision IDs");
    CHECK(id0 != idb0, "distinct image hashes must yield distinct vision IDs");

    const std::vector<float> src = {0.0f, 1.0f, -2.5f, 3.1415926f, 1e-4f};
    const auto bf16 = pack_f32_to_bf16_rne(src);
    const auto dst = unpack_bf16_to_f32(bf16);
    CHECK(dst.size() == src.size(), "bf16 roundtrip size");
    CHECK(dst[0] == 0.0f && dst[1] == 1.0f && dst[2] == -2.5f, "exact bf16 values");
    CHECK(std::fabs(dst[3] - src[3]) < 0.02f, "pi bf16 tolerance");
    std::printf("[PASS] test_image_hash_and_bf16\n");
}

void test_multimodal_plan_and_prefix_reuse() {
    constexpr int32_t kVocab = 201088;
    constexpr int kMaxCtx = 131072;
    const uint64_t hashA = mix_vision_config_hash(0x1111222233334444ULL, 896, 14, 2, 6656);
    const uint64_t hashB = mix_vision_config_hash(0x5555666677778888ULL, 896, 14, 2, 6656);

    // Turn 1: [10, 11, <|image_start|>, <patch>, <|image_end|>, 20, 21, 22] with image A (4 tokens)
    std::vector<int32_t> t1_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22};
    std::vector<std::string> t1_imgs = {"imgA.png"};
    PatchPlan pp1;
    std::string err;
    CHECK(plan_patch_segments(t1_ids, t1_imgs, pp1, err), "plan_patch_segments turn 1");
    MultimodalPlan mp1;
    CHECK(build_multimodal_plan(pp1, {{hashA, 4}}, kVocab, kMaxCtx, mp1, err), "build_multimodal_plan turn 1");
    CHECK(mp1.total_tokens == 11, "turn 1 expanded length = 3 + 4 + 4 = 11");
    CHECK(mp1.tail_is_text, "turn 1 tail is text");

    // Simulate Turn 1 cached_prompt = mp1.expanded_ids + [100, 101] (generated)
    std::vector<int32_t> cached = mp1.expanded_ids;
    cached.push_back(100);
    cached.push_back(101);

    // Turn 2: append-only follow-up with same image A -> must reuse ALL 13 tokens (3+4+4+2)!
    std::vector<int32_t> t2_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, 200, 201};
    PatchPlan pp2;
    CHECK(plan_patch_segments(t2_ids, t1_imgs, pp2, err), "plan_patch_segments turn 2");
    MultimodalPlan mp2;
    CHECK(build_multimodal_plan(pp2, {{hashA, 4}}, kVocab, kMaxCtx, mp2, err), "build_multimodal_plan turn 2");
    const int reuse2 = match_target_prefix_ids(
        cached, mp2.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp2, m); },
        2048, 4096, 0);
    CHECK(reuse2 == 13, "append-only turn 2 must reuse all 13 tokens including unchanged image A");

    // Turn 3: image replaced with B -> must clamp to 3 (text + <|image_start|> before image), never reuse image A!
    MultimodalPlan mp3;
    CHECK(build_multimodal_plan(pp2, {{hashB, 4}}, kVocab, kMaxCtx, mp3, err), "build_multimodal_plan turn 3");
    const int reuse3 = match_target_prefix_ids(
        cached, mp3.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp3, m); },
        2048, 4096, 0);
    CHECK(reuse3 == 3, "swapped image B must reuse only 3 text tokens before image");

    // Turn 4: image A unchanged + 2nd image B appended -> must reuse all 13 tokens before new text/image B!
    std::vector<int32_t> t4_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 300};
    std::vector<std::string> t4_imgs = {"imgA.png", "imgB.png"};
    PatchPlan pp4;
    CHECK(plan_patch_segments(t4_ids, t4_imgs, pp4, err), "plan_patch_segments turn 4");
    MultimodalPlan mp4;
    CHECK(build_multimodal_plan(pp4, {{hashA, 4}, {hashB, 4}}, kVocab, kMaxCtx, mp4, err), "build_multimodal_plan turn 4");
    const int reuse4 = match_target_prefix_ids(
        cached, mp4.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp4, m); },
        2048, 4096, 0);
    CHECK(reuse4 == 13, "adding 2nd image must still reuse all 13 prior tokens including image A");

    // Boundary clamp: if cached somehow matched 5 (middle of image A [3..7)), clamp down to 3.
    CHECK(clamp_multimodal_prefix_reuse(mp2, 5) == 3, "mid-image match must clamp down to image start");
    CHECK(clamp_multimodal_prefix_reuse(mp2, mp2.total_tokens) == mp2.total_tokens - 1,
          "full match must leave at least 1 tail token");

    std::printf("[PASS] test_multimodal_plan_and_prefix_reuse\n");
}

void test_dflash_rollback_and_swa_ring_policy() {
    // Reproduces Aidevthings's #11186 sequence: 18,000-token shared prefix, swa_ring=6144, draft_ring=2080.
    constexpr int kPrefix = 18000;
    constexpr int kTargetSw = 2048;
    constexpr int kTargetRing = 6144;
    constexpr int kDraftRing = 2080;

    auto make_prompt = [&](int tail_len, int32_t tail_seed) {
        std::vector<int32_t> p(static_cast<size_t>(kPrefix + tail_len));
        for (int i = 0; i < kPrefix; ++i) p[static_cast<size_t>(i)] = (i % 1000) + 1;
        for (int i = 0; i < tail_len; ++i) p[static_cast<size_t>(kPrefix + i)] = tail_seed + (i % 500);
        return p;
    };

    std::vector<int32_t> cached;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    auto run_turn = [&](int tail_len, int32_t seed, int gen_len, int expect_cached) {
        auto p = make_prompt(tail_len, seed);
        const int c = match_target_prefix_ids(cached, p, true, nullptr, kTargetSw, kTargetRing, target_swa_oldest);
        CHECK(c == expect_cached, "expected exact target prefix cache hit");
        if (c == 0) {
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
        } else {
            const int64_t df_resume = compute_draft_resume_floor(c, draft_kv_oldest, draft_kv_valid_from);
            CHECK(df_resume <= c, "draft resume floor must never exceed cached prefix");
            draft_kv_oldest = df_resume;
            draft_kv_valid_from = df_resume;
        }
        const int64_t end_pos = static_cast<int64_t>(p.size()) + gen_len;
        const int64_t t_evict = end_pos - kTargetRing;
        if (t_evict > target_swa_oldest) target_swa_oldest = t_evict;
        const int64_t d_evict = end_pos - kDraftRing;
        if (d_evict > draft_kv_oldest) draft_kv_oldest = d_evict;
        cached = p;
        for (int g = 0; g < gen_len - 1; ++g) cached.push_back(9000 + g);
    };

    // Exact 8-turn sequence from #11186 + an extreme 3,500-token rollback still within target SWA slack!
    run_turn(500,  2000, 8, 0);       // cold
    run_turn(500,  3000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(1000, 4000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(200,  5000, 8, kPrefix); // 1000 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1200, 6000, 8, kPrefix); // hit
    run_turn(200,  7000, 8, kPrefix); // 1200 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1500, 8000, 8, kPrefix); // hit
    run_turn(200,  8500, 8, kPrefix); // 1500 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(3500, 8600, 8, kPrefix); // ends at 21,508 -> target_swa_oldest=15,364 <= 15,953, draft_kv_oldest=19,428 > 18,000
    run_turn(200,  8700, 8, kPrefix); // 3500 tok rollback (df_floor > cached) -> STILL HIT 18,000!

    // Target SWA actually evicted (rollback > 4096): must safely fall back to 0!
    run_turn(5000, 8800, 8, kPrefix); // ends at 23,008 -> target_swa_oldest=16,864 > earliest_target(18,000)=15,953
    run_turn(200,  8900, 8, 0);       // target SWA truly evicted -> safe miss 0

    // #11615 3-task A -> B -> C rollback with 4096 SWA ring and 2-slot host-RAM SWA checkpoint:
    {
        constexpr int kRing4k = 4096;
        SwaCheckpointRange ckpt0{18500, 18500 - (kTargetSw + 1024)}; // [15428..18500)
        const int64_t ring_oldest = 24300 - kRing4k;
        auto pA = make_prompt(6300, 1000);
        auto pB = make_prompt(500, 2000);
        auto pC = make_prompt(500, 3000);
        CHECK(match_target_prefix_ids(pA, pB, true, nullptr, kTargetSw, kRing4k, ring_oldest) == 0,
              "live 4K ring alone must reject 6300-token rollback");
        const int rawB = match_target_prefix_raw(pA, pB, true, nullptr);
        CHECK(rawB == kPrefix && ckpt0.covers(rawB, kTargetSw),
              "Task B must hit 18,000 via host SWA checkpoint");
        const int rawC = match_target_prefix_raw(pA, pC, true, nullptr);
        CHECK(rawC == kPrefix && ckpt0.covers(rawC, kTargetSw),
              "Task C must still hit 18,000 via retained base SWA checkpoint");
    }

    // Stale rollback invalidation & seam trimming (no dead-branch SWA rows may ever be restored):
    {
        SwaCheckpointRange ck{16398, 16398 - (kTargetSw + 1024)}; // [13326..16398)
        // Seam rollback inside slack: trim anchor_pos to 15800 so [15800..16398) is invalidated
        // while untouched [13326..15800) still covers 15800.
        CHECK(ck.trim_to(15800, kTargetSw), "seam trim inside slack stays valid");
        CHECK(ck.anchor_pos == 15800 && ck.covers(15800, kTargetSw), "trimmed anchor still covers 15800");
        CHECK(!ck.covers(16000, kTargetSw), "overwritten tail > 15800 must not be covered");
        // Deeper rollback below window: must invalidate completely so dead-branch rows cannot restore.
        CHECK(!ck.trim_to(14502, kTargetSw) && !ck.valid(),
              "rollback past slack must invalidate stale checkpoint");
        CHECK(!ck.covers(14502, kTargetSw), "invalidated checkpoint must not cover anything");
    }

    // Growing-depth promotion (16k -> 24k -> 24k+5.5k wrap -> 24k) and short-warmup slot0 fill:
    {
        SwaCheckpointRange slot0{}, slot1{};
        // Short warmup (< target_sw_win) saves nothing; first long turn fills slot0 (not slot1).
        CHECK(pick_swa_checkpoint_save_slot(slot0, 500, kTargetSw) == SwaCheckpointSaveSlot::None,
              "short warmup < sw_win saves nothing");
        CHECK(pick_swa_checkpoint_save_slot(slot0, 16000, kTargetSw) == SwaCheckpointSaveSlot::Slot0,
              "first >= sw_win turn must fill empty slot0 even with cached > 0");
        slot0 = SwaCheckpointRange{16000, 16000 - (kTargetSw + 1024)};

        // Extend 16k -> 24k: slot0 covers 16k, save 24k into slot1.
        CHECK(!should_promote_swa_checkpoint(slot0, slot1, 16000, kTargetSw), "no promotion at 16k");
        CHECK(pick_swa_checkpoint_save_slot(slot0, 24000, kTargetSw) == SwaCheckpointSaveSlot::Slot1,
              "24k saves into slot1");
        slot1 = SwaCheckpointRange{24000, 24000 - (kTargetSw + 1024)};

        // Sibling 1 branches from 24k -> 29.5k: must promote slot1 (24k) -> slot0 before saving 29.5k to slot1.
        CHECK(should_promote_swa_checkpoint(slot0, slot1, 24000, kTargetSw),
              "branching from 24k must promote slot1 -> slot0");
        slot0 = slot1;
        slot1 = {};
        CHECK(pick_swa_checkpoint_save_slot(slot0, 29500, kTargetSw) == SwaCheckpointSaveSlot::Slot1,
              "sibling 1 end saves into slot1");
        slot1 = SwaCheckpointRange{29500, 29500 - (kTargetSw + 1024)};

        // Sibling 2 returns to 24k after 5.5k wrap: slot0 still covers 24k; trim(24000) clears slot1.
        CHECK(slot0.covers(24000, kTargetSw), "sibling 2 must hit promoted 24k anchor in slot0");
        CHECK(!slot1.trim_to(24000, kTargetSw) && !slot1.valid(),
              "trim(24000) must clear overwritten 29.5k slot1");

        // Sibling 2 sharing a few extra header tokens past slot0's anchor (raw = 24006 > anchor = 24000)
        // must clamp to 24000 via best_match instead of wiping cache_n to 0.
        CHECK(!slot0.covers(24006, kTargetSw), "exact covers() stays strict for raw > anchor_pos");
        CHECK(slot0.best_match(24006, kTargetSw) == 24000,
              "best_match must clamp raw > anchor_pos to anchor_pos (24000)");
        // After seam trim to 23500, best_match(24006) must clamp to 23500 (never restore overwritten tail).
        SwaCheckpointRange trimmed = slot0;
        CHECK(trimmed.trim_to(23500, kTargetSw) && trimmed.best_match(24006, kTargetSw) == 23500,
              "trimmed checkpoint best_match must stop at trimmed anchor_pos");
    }

    // Continuation validation checks
    CHECK(validate_explicit_continuation(100, 120, 1000, true, 100, 2048, 4096, 0) != nullptr,
          "corrupted KV must reject pos0 > 0");
    CHECK(validate_explicit_continuation(101, 120, 1000, false, 100, 2048, 4096, 0) != nullptr,
          "pos0 > kv_valid_end must reject");
    CHECK(validate_explicit_continuation(100, 120, 1000, false, 100, 2048, 4096, 0) == nullptr,
          "valid continuation must pass");

    std::printf("[PASS] test_dflash_rollback_and_swa_ring_policy\n");
}

void test_host_slot_cache() {
    auto make_entry = [](std::vector<int32_t> toks, int swa_old, size_t payload_bytes, uint8_t tag, bool hm = false) {
        ParkedSlotEntry e{};
        e.tokens = std::move(toks);
        e.key = ParkedSlotKey{0, 0, 2048, hm, false, 13, 39, 32768, 2};
        e.kv_len = static_cast<int>(e.tokens.size());
        e.swa_oldest = swa_old;
        e.swa_rows = e.kv_len - swa_old;
        e.global_row_bytes = 512;
        e.swa_row_bytes = 512;
        const size_t q = payload_bytes / 4u;
        e.global_k.assign(q, tag);
        e.global_v.assign(q, static_cast<uint8_t>(tag ^ 0x5Au));
        e.swa_k.assign(q, static_cast<uint8_t>(tag + 1u));
        e.swa_v.assign(payload_bytes - 3u * q, static_cast<uint8_t>(tag + 2u));
        return e;
    };

    // 1. Disabled cache (budget 0) ignores park & returns miss.
    {
        HostSlotCache sc(0);
        CHECK(!sc.enabled(), "budget 0 must disable slot cache");
        CHECK(!sc.park(make_entry({1, 2, 3, 4}, 0, 1024, 0x11)), "disabled cache rejects park");
        int m = 0;
        ParkedSlotKey k{0, 0, 2048, false, false, 13, 39, 32768, 2};
        CHECK(sc.find_best_match({1, 2, 3, 4, 5}, k, 2048, &m) == nullptr && m == 0, "disabled cache returns miss");
    }

    // 2. Multi-chat A/B parking, bit-exact restore lookup, LRU eviction, prefix upgrade dedup, and SWA guard.
    {
        HostSlotCache sc(10000); // 10,000 bytes budget
        CHECK(sc.enabled(), "positive budget enables slot cache");
        const ParkedSlotKey k{0, 0, 2048, false, false, 13, 39, 32768, 2};

        std::vector<int32_t> chatA = {10, 20, 30, 40, 50};
        std::vector<int32_t> chatB = {99, 98, 97, 96, 95};
        std::vector<int32_t> chatC = {77, 78, 79, 80, 81};

        CHECK(sc.park(make_entry(chatA, 0, 4000, 0xAA)), "park Chat A");
        CHECK(sc.park(make_entry(chatB, 0, 4000, 0xBB)), "park Chat B");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == 8000, "2 entries using 8000 B");

        // Touch Chat A via find_best_match -> Chat A becomes MRU, Chat B becomes LRU!
        int matched = 0;
        std::vector<int32_t> chatA_turn2 = {10, 20, 30, 40, 50, 60, 70};
        const auto* hitA = sc.find_best_match(chatA_turn2, k, 2048, &matched);
        CHECK(hitA != nullptr && matched == 5 && hitA->global_k[0] == 0xAA, "Chat A hit exact 5 tokens + payload");

        // Park Chat C (4000 B) -> must evict LRU (Chat B), NOT Chat A!
        CHECK(sc.park(make_entry(chatC, 0, 4000, 0xCC)), "park Chat C triggers LRU eviction");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == 8000 && sc.stats().evictions == 1, "evicted 1 LRU entry");
        CHECK(sc.find_best_match({99, 98, 97, 96, 95, 94}, k, 2048, &matched) == nullptr, "Chat B was evicted");
        CHECK(sc.find_best_match(chatA_turn2, k, 2048, &matched) != nullptr && matched == 5, "Chat A survived LRU eviction");

        // Prefix-upgrade dedup: parking Chat A Turn 2 replaces Chat A Turn 1 in place (no duplicate bytes!).
        CHECK(sc.park(make_entry(chatA_turn2, 0, 4400, 0xAD)), "park Chat A Turn 2 replaces Turn 1");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == 8400, "prefix upgrade deduped Turn 1");
        const auto* hitA2 = sc.find_best_match({10, 20, 30, 40, 50, 60, 70, 80}, k, 2048, &matched);
        CHECK(hitA2 != nullptr && matched == 7 && hitA2->global_k[0] == 0xAD, "Chat A Turn 2 restored with 7 tokens");

        // SWA coverage guard: entry whose swa_oldest > max(0, matched + 1 - sw_win) must be rejected!
        std::vector<int32_t> long_toks(5000, 1);
        HostSlotCache sc2(20000);
        CHECK(sc2.park(make_entry(long_toks, 4000, 4000, 0xEE)), "park entry with swa_oldest=4000");
        std::vector<int32_t> probe_short(3000, 1);
        probe_short.push_back(2); // diverges at 3000 -> earliest needed = 3000+1-2048 = 953 < 4000 -> MUST REJECT!
        CHECK(sc2.find_best_match(probe_short, k, 2048, &matched) == nullptr && matched == 0,
              "SWA coverage guard rejects uncovered rollback");
        std::vector<int32_t> probe_ok(4999, 1);
        probe_ok.push_back(2); // diverges at 4999 -> earliest needed = 2952 < 4000 -> wait 4000 > 2952 still rejects!
        CHECK(sc2.find_best_match(probe_ok, k, 2048, &matched) == nullptr, "swa_oldest=4000 cannot cover 4999-2048");
        HostSlotCache sc3(20000);
        CHECK(sc3.park(make_entry(long_toks, 2900, 4000, 0xEF)), "park entry with swa_oldest=2900");
        CHECK(sc3.find_best_match(probe_ok, k, 2048, &matched) != nullptr && matched == 4999,
              "swa_oldest=2900 covers matched=4999 with sw_win=2048");

        // Key mismatch guard (head-major vs token-major must not cross-hit).
        const ParkedSlotKey k_hm{0, 0, 2048, true, false, 13, 39, 32768, 2};
        CHECK(sc3.find_best_match(probe_ok, k_hm, 2048, &matched) == nullptr,
              "key mismatch rejects incompatible KV layout");
    }
    std::printf("[PASS] test_host_slot_cache\n");
}

} // namespace

int main() {
    test_byield_command();
    test_image_hash_and_bf16();
    test_multimodal_plan_and_prefix_reuse();
    test_dflash_rollback_and_swa_ring_policy();
    test_host_slot_cache();
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_protocol_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_protocol_tests PASSED\n");
    return 0;
}
