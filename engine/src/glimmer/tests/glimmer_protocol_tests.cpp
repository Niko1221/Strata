// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Pure host unit tests for Muse-Glimmer wire protocol, BYIELD handling, multimodal prefix cache
// planning/clamping, and SWA/DFlash rollback prefix reuse (#11186, #10996).

#include "glimmer_execution.hpp"
#include "glimmer_kv_pool.hpp"
#include "glimmer_lines.hpp"
#include "glimmer_lanes.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_slot_cache.hpp"
#include "glimmer_suffix.hpp"

#include <cmath>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include <thread>
#include <chrono>
#include <atomic>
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
        CHECK(ck.trim_to(15800, kTargetSw), "seam trim inside slack stays valid");
        CHECK(ck.anchor_pos == 15800 && ck.covers(15800, kTargetSw), "trimmed anchor still covers 15800");
        CHECK(!ck.covers(16000, kTargetSw), "overwritten tail > 15800 must not be covered");
        CHECK(!ck.trim_to(14502, kTargetSw) && !ck.valid(),
              "rollback past slack must invalidate stale checkpoint");
        CHECK(!ck.covers(14502, kTargetSw), "invalidated checkpoint must not cover anything");
    }

    // Growing-depth promotion (16k -> 24k -> 24k+5.5k wrap -> 24k) and short-warmup slot0 fill:
    {
        SwaCheckpointRange slot0{}, slot1{};
        CHECK(pick_swa_checkpoint_save_slot(slot0, 500, kTargetSw) == SwaCheckpointSaveSlot::None,
              "short warmup < sw_win saves nothing");
        CHECK(pick_swa_checkpoint_save_slot(slot0, 16000, kTargetSw) == SwaCheckpointSaveSlot::Slot0,
              "first >= sw_win turn must fill empty slot0 even with cached > 0");
        slot0 = SwaCheckpointRange{16000, 16000 - (kTargetSw + 1024)};

        CHECK(!should_promote_swa_checkpoint(slot0, slot1, 16000, kTargetSw), "no promotion at 16k");
        CHECK(pick_swa_checkpoint_save_slot(slot0, 24000, kTargetSw) == SwaCheckpointSaveSlot::Slot1,
              "24k saves into slot1");
        slot1 = SwaCheckpointRange{24000, 24000 - (kTargetSw + 1024)};

        CHECK(should_promote_swa_checkpoint(slot0, slot1, 24000, kTargetSw),
              "branching from 24k must promote slot1 -> slot0");
        slot0 = slot1;
        slot1 = {};
        CHECK(pick_swa_checkpoint_save_slot(slot0, 29500, kTargetSw) == SwaCheckpointSaveSlot::Slot1,
              "sibling 1 end saves into slot1");
        slot1 = SwaCheckpointRange{29500, 29500 - (kTargetSw + 1024)};

        CHECK(slot0.covers(24000, kTargetSw), "sibling 2 must hit promoted 24k anchor in slot0");
        CHECK(!slot1.trim_to(24000, kTargetSw) && !slot1.valid(),
              "trim(24000) must clear overwritten 29.5k slot1");

        CHECK(!slot0.covers(24006, kTargetSw), "exact covers() stays strict for raw > anchor_pos");
        CHECK(slot0.best_match(24006, kTargetSw) == 24000,
              "best_match must clamp raw > anchor_pos to anchor_pos (24000)");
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
    const ParkedSlotKey k{0, 0, 2048, false, false, 13, 39, 32768, 2};
    auto park = [&](HostSlotCache& sc, const std::vector<int32_t>& toks, int swa_old, size_t payload_bytes,
                    uint8_t tag, const ParkedSlotEntry* restoring = nullptr) {
        const size_t q = payload_bytes / 4u;
        return sc.park(k, toks, q, q, restoring, [&](ParkedSlotEntry& e) {
            CHECK(sc.used_bytes() + e.bytes() <= sc.budget_bytes(), "Evict before taking the snapshot");
            e.swa_oldest = swa_old;
            e.swa_rows = e.kv_len - swa_old;
            e.global_row_bytes = 512;
            e.swa_row_bytes = 512;
            std::fill(e.global_k.begin(), e.global_k.end(), tag);
            std::fill(e.global_v.begin(), e.global_v.end(), static_cast<uint8_t>(tag ^ 0x5Au));
            std::fill(e.swa_k.begin(), e.swa_k.end(), static_cast<uint8_t>(tag + 1u));
            std::fill(e.swa_v.begin(), e.swa_v.end(), static_cast<uint8_t>(tag + 2u));
        });
    };

    // 1. Disabled cache (budget 0) ignores park & returns miss.
    {
        HostSlotCache sc(0);
        CHECK(!sc.enabled(), "budget 0 must disable slot cache");
        CHECK(!park(sc, {1, 2, 3, 4}, 0, 1024, 0x11), "disabled cache rejects park");
        int m = 0;
        CHECK(sc.find_best_match({1, 2, 3, 4, 5}, k, 2048, &m) == nullptr && m == 0, "disabled cache returns miss");
    }

    // 2. Multi-chat A/B parking, bit-exact restore lookup, LRU eviction, prefix upgrade dedup, and SWA guard.
    {
        HostSlotCache sc(10000); // 10,000 bytes budget
        CHECK(sc.enabled(), "positive budget enables slot cache");
        std::vector<int32_t> chatA = {10, 20, 30, 40, 50};
        std::vector<int32_t> chatB = {99, 98, 97, 96, 95};
        std::vector<int32_t> chatC = {77, 78, 79, 80, 81};

        const size_t pair_bytes = 8000 + 2 * (sizeof(ParkedSlotEntry) + 5 * sizeof(int32_t));
        CHECK(park(sc, chatA, 0, 4000, 0xAA), "park Chat A");
        CHECK(park(sc, chatB, 0, 4000, 0xBB), "park Chat B");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == pair_bytes, "Charge KV, token IDs and entries");

        // Touch Chat A via find_best_match -> Chat A becomes MRU, Chat B becomes LRU!
        int matched = 0;
        std::vector<int32_t> chatA_turn2 = {10, 20, 30, 40, 50, 60, 70};
        const auto* hitA = sc.find_best_match(chatA_turn2, k, 2048, &matched);
        CHECK(hitA != nullptr && matched == 5 && hitA->global_k[0] == 0xAA, "Chat A hit exact 5 tokens + payload");

        // Park Chat C (4000 B) -> must evict LRU (Chat B), NOT Chat A!
        CHECK(park(sc, chatC, 0, 4000, 0xCC, hitA), "park Chat C triggers LRU eviction");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == pair_bytes && sc.stats().evictions == 1, "evicted 1 LRU entry");
        CHECK(hitA && hitA->global_k[0] == 0xAA, "Pending restore survives LRU eviction");
        CHECK(sc.find_best_match({99, 98, 97, 96, 95, 94}, k, 2048, &matched) == nullptr, "Chat B was evicted");
        CHECK(sc.find_best_match(chatA_turn2, k, 2048, &matched) != nullptr && matched == 5, "Chat A survived LRU eviction");

        // Prefix-upgrade dedup: parking Chat A Turn 2 replaces Chat A Turn 1 in place (no duplicate bytes!).
        CHECK(park(sc, chatA_turn2, 0, 4400, 0xAD), "park Chat A Turn 2 replaces Turn 1");
        CHECK(sc.entry_count() == 2 && sc.used_bytes() == pair_bytes + 400 + 2 * sizeof(int32_t),
              "prefix upgrade deduped Turn 1");
        const auto* hitA2 = sc.find_best_match({10, 20, 30, 40, 50, 60, 70, 80}, k, 2048, &matched);
        CHECK(hitA2 != nullptr && matched == 7 && hitA2->global_k[0] == 0xAD, "Chat A Turn 2 restored with 7 tokens");

        // SWA coverage guard: entry whose swa_oldest > max(0, matched + 1 - sw_win) must be rejected!
        std::vector<int32_t> long_toks(5000, 1);
        const size_t long_bytes = sizeof(ParkedSlotEntry) + long_toks.size() * sizeof(int32_t) + 4000;
        HostSlotCache sc2(long_bytes);
        CHECK(park(sc2, long_toks, 4000, 4000, 0xEE), "park entry with swa_oldest=4000");
        std::vector<int32_t> probe_short(3000, 1);
        probe_short.push_back(2); // diverges at 3000 -> earliest needed = 3000+1-2048 = 953 < 4000 -> MUST REJECT!
        CHECK(sc2.find_best_match(probe_short, k, 2048, &matched) == nullptr && matched == 0,
              "SWA coverage guard rejects uncovered rollback");
        std::vector<int32_t> probe_ok(4999, 1);
        probe_ok.push_back(2); // diverges at 4999 -> earliest needed = 2952 < 4000 -> wait 4000 > 2952 still rejects!
        CHECK(sc2.find_best_match(probe_ok, k, 2048, &matched) == nullptr, "swa_oldest=4000 cannot cover 4999-2048");
        HostSlotCache sc3(long_bytes);
        CHECK(park(sc3, long_toks, 2900, 4000, 0xEF), "park entry with swa_oldest=2900");
        CHECK(sc3.find_best_match(probe_ok, k, 2048, &matched) != nullptr && matched == 4999,
              "swa_oldest=2900 covers matched=4999 with sw_win=2048");

        // Key mismatch guard (head-major vs token-major must not cross-hit).
        const ParkedSlotKey k_hm{0, 0, 2048, true, false, 13, 39, 32768, 2};
        CHECK(sc3.find_best_match(probe_ok, k_hm, 2048, &matched) == nullptr,
              "key mismatch rejects incompatible KV layout");
    }

    // A prefix upgrade must not erase a pending restore.
    {
        const std::vector<int32_t> a{1, 2, 3}, b{1, 2, 3, 4};
        const size_t a_bytes = sizeof(ParkedSlotEntry) + a.size() * sizeof(int32_t) + 4000;
        const size_t b_bytes = sizeof(ParkedSlotEntry) + b.size() * sizeof(int32_t) + 4000;
        HostSlotCache sc(a_bytes + b_bytes - 1);
        CHECK(park(sc, a, 0, 4000, 0xAA), "A fits by itself");
        const auto* restoring = sc.find_best_match(b, k, 2048);
        bool copied = false;
        CHECK(!sc.park(k, b, 1000, 1000, restoring, [&](ParkedSlotEntry&) { copied = true; }),
              "Reject outgoing B when one byte short");
        CHECK(!copied && sc.used_bytes() == a_bytes && sc.entry_count() == 1, "Skip B before copying anything");
        CHECK(restoring && restoring->global_k[0] == 0xAA, "Rejected park preserves A");

        sc.set_budget_bytes(a_bytes + b_bytes);
        CHECK(park(sc, a, 0, 4000, 0xAA), "Repark A");
        restoring = sc.find_best_match(b, k, 2048);
        CHECK(park(sc, b, 0, 4000, 0xBB, restoring), "Exact fit permits both snapshots");
        CHECK(sc.used_bytes() == sc.budget_bytes() && restoring && restoring->global_k[0] == 0xAA,
              "Prefix deduplication must preserve the restore source");

        // Tensor parallelism stores both ranks. A failed save must not evict
        // the sole pending restore or leave a phantom charge.
        auto tp = k;
        tp.tp_active = true;
        sc.set_budget_bytes(a_bytes + b_bytes);
        CHECK(park(sc, a, 0, 4000, 0xAA), "A fits before failed save");
        restoring = sc.find_best_match(b, k, 2048);
        CHECK(!sc.park(tp, b, 500, 501, restoring, [](ParkedSlotEntry&) {}),
              "Both ranks count against the budget");
        CHECK(!sc.park(tp, b, 500, 500, restoring, [](ParkedSlotEntry&) { throw std::bad_alloc(); }),
              "Allocation failure skips the save");
        CHECK(sc.used_bytes() == a_bytes && restoring && restoring->global_k[0] == 0xAA,
              "Allocation failure preserves incoming snapshot");
        CHECK(sc.park(tp, b, 500, 500, restoring, [](ParkedSlotEntry& e) {
            CHECK(e.tp1_global_k.size() == 500 && e.tp1_swa_v.size() == 500, "Allocate rank 1 buffers");
        }), "Both ranks fit exactly");
    }

    // #12314: Multimodal clamp_fn support in HostSlotCache::find_best_match prevents splitting image spans.
    {
        HostSlotCache sc(32768);
        // Simulate expanded multimodal IDs: [10, 11, -100, -100, -100, 20, 21]
        std::vector<int32_t> mm_t1 = {10, 11, -100, -100, -100, 20, 21};
        std::vector<int32_t> mm_t2 = {10, 11, -100, -100, -100, 20, 21, 22, 23};
        CHECK(park(sc, mm_t1, 0, 4000, 0x77), "#12314 park multimodal conversation");
        int matched = 0;
        const auto* hit = sc.find_best_match(mm_t2, k, 2048, &matched, [](int m) {
            // Clamp if inside image span [2..5)
            return (m > 2 && m < 5) ? 2 : m;
        });
        CHECK(hit != nullptr && matched == 7 && hit->global_k[0] == 0x77,
              "#12314 multimodal full prefix hit through slot_cache");
        std::vector<int32_t> mm_diff_img = {10, 11, -100, -200, -200, 20, 21};
        const auto* hit2 = sc.find_best_match(mm_diff_img, k, 2048, &matched, [](int m) {
            return (m > 2 && m < 5) ? 2 : m;
        });
        CHECK(hit2 != nullptr && matched == 2, "#12314 clamp_fn stops cleanly before diverged image span");
    }
    std::printf("[PASS] test_host_slot_cache\n");
}

void test_e12_tier2_ssd_kv_spill() {
    // Tight-RAM PC (16 GiB RAM) auto-enables Tier-2 SSD spill dir with 0 user flags.
    const std::string tight_dir = resolve_default_kv_spill_dir("", 16ull << 30, 0, 0);
    CHECK(!tight_dir.empty(), "E12: 16 GiB RAM host must auto-enable default KV spill dir");
    // Plentiful RAM (64 GiB) with 0 Tier-2 overflow keeps SSD spill off by default.
    const std::string big_dir = resolve_default_kv_spill_dir("", 64ull << 30, 0, 0);
    CHECK(big_dir.empty(), "E12: 64 GiB RAM host with 0 overflow leaves SSD spill off");
    // Explicit "off" disables even on tight RAM.
    CHECK(resolve_default_kv_spill_dir("off", 16ull << 30, 1ull << 30, 0).empty(),
          "E12: explicit --kv-spill-dir off disables SSD spill");

    // Round-trip 16 KiB-aligned slab spill + atomic manifest + CRC32 verification.
    std::error_code ec;
    const auto dir = std::filesystem::temp_directory_path(ec) / "glimmer_e12_test";
    std::filesystem::create_directories(dir, ec);
    const std::string manifest = (dir / "glimmer_kv_manifest.bin").string();
    TieredKvTracker tr;
    tr.configure(0, 0, 1ull << 20, manifest);
    CHECK(tr.ssd_spill_active(), "E12: TieredKvTracker reports active when configured with manifest");
    std::vector<uint8_t> payload(20000);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
    KvPageHashKey key{0x123456789ABCDEF0ull, 0x0FEDCBA987654321ull};
    KvSsdSlabRecord rec{};
    CHECK(tr.spill_slab_to_disk(key, 0, 4096, payload.data(), payload.size(), 1, rec),
          "E12: spill_slab_to_disk succeeds");
    CHECK(rec.aligned_bytes == 32768, "E12: 20000 B payload aligns up to 32768 B (16 KiB multiples)");

    TieredKvTracker tr2;
    tr2.configure(0, 0, 1ull << 20, manifest);
    CHECK(tr2.load_manifest(), "E12: load_manifest reloads persisted slabs");
    const auto* found = tr2.find_ssd_slab(key);
    CHECK(found != nullptr && found->crc32 == rec.crc32, "E12: find_ssd_slab locates spilled slab");
    std::vector<uint8_t> loaded;
    CHECK(tr2.load_slab_from_disk(*found, loaded) && loaded == payload,
          "E12: load_slab_from_disk returns exact payload with valid CRC32");
    KvSsdSlabRecord bad = *found;
    bad.crc32 ^= 1u;
    CHECK(!tr2.load_slab_from_disk(bad, loaded), "E12: load_slab_from_disk rejects CRC32 mismatch");
    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] test_e12_tier2_ssd_kv_spill\n");
}

void test_e9_wide24_wide32_suffix_burst() {
    SuffixDrafter sd;
    // Prompt containing a 20-token structured JSON pattern repeated.
    std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 99, 100};
    sd.reset(prompt, 1);
    std::vector<int32_t> prefix = {2, 3, 4, 5};
    sd.commit(static_cast<int>(prefix.size()), prefix.data(), -1);
    const auto sp32 = sd.peek_result(5, 32);
    CHECK(sp32.has_draft() && sp32.can_wide24() && sp32.can_wide32() && sp32.width == 32,
          "E9: 20+ token copy match recommends Wide-32 verify burst");
    const auto sp24 = sd.peek_result(5, 24);
    CHECK(sp24.has_draft() && sp24.can_wide24() && sp24.width == 24,
          "E9: max_width=24 recommends Wide-24 verify burst");
    // 16-token copy match -> Wide-24 (not clamped to 16!)
    std::vector<int32_t> prompt16 = {50, 51, 52, 53, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74};
    sd.reset(prompt16, 50);
    std::vector<int32_t> p16 = {51, 52, 53};
    sd.commit(static_cast<int>(p16.size()), p16.data(), -1);
    const auto sp16 = sd.peek_result(53, 32);
    CHECK(sp16.has_draft() && sp16.can_wide24() && !sp16.can_wide32() && sp16.width == 24,
          "E9: 15-token copy match triggers Wide-24 instead of clamping to W=16");
    std::printf("[PASS] test_e9_wide24_wide32_suffix_burst\n");
}

static void test_stop_targets() {
    const auto send = [](Lines& in, const std::string& line) {
        in.take(line);
        std::string got;
        uint64_t seq = 0;
        bool eof = false;
        CHECK(in.try_next(got, seq, eof) && got == line, "a request is queued");
        return seq;
    };
    {
        Lines in;
        const auto first = send(in, "BGEN 0 64 1,2,3");
        in.over(send(in, "BGEN 0 64 4,5,6"));
        in.take("BSTOP 0");
        CHECK(in.ended(first), "BSTOP reaches the running request after a refusal");
    }
    {
        Lines in;
        const auto first = send(in, "BGEN 0 64 1,2,3");
        const auto second = send(in, "BGEN 0 64 4,5,6"), third = send(in, "BGEN 0 64 7,8,9");
        in.over(second);
        in.over(third);
        in.take("BSTOP 0");
        CHECK(in.ended(first), "BSTOP reaches the running request after two refusals");
        CHECK(!in.ended(second) && !in.ended(third), "a refused request is not told to stop");
    }
    {
        Lines in;
        const auto first = send(in, "BGEN 0 64 1,2,3"), second = send(in, "BGEN 0 64 4,5,6");
        in.take("BSTOP 0");
        CHECK(in.ended(second) && !in.ended(first), "a stop acts on the latest request of the slot");
        in.over(second);
        CHECK(!in.ended(first), "and not on the one before it when that is refused");
    }
    {
        Lines in;
        const auto first = send(in, "BGEN 0 64 1,2,3"), second = send(in, "BGEN 0 64 4,5,6");
        in.over(first);
        in.over(second);
        in.take("BSTOP 0");
        const auto next = send(in, "BGEN 0 64 7,8,9");
        CHECK(!in.ended(first) && !in.ended(second) && !in.ended(next), "a late stop does not reach the next request");
    }
    for (const char* ids : {"both", "first", "second"}) {
        const bool a = std::string(ids) != "second", b = std::string(ids) != "first";
        Lines in;
        const auto first = send(in, a ? "BGEN 0 64 rid=1 1,2,3" : "BGEN 0 64 1,2,3");
        in.over(send(in, b ? "BGEN 0 64 rid=2 4,5,6" : "BGEN 0 64 4,5,6"));
        in.take("BSTOP 0");
        CHECK(!in.ended(first), "a stop for an ended or refused request does nothing to the running one with ids");
    }
    {
        Lines in;
        const auto zero = send(in, "BGEN 0 64 1,2,3"), one = send(in, "BGEN 1 64 1,2,3");
        in.over(send(in, "BGEN 0 64 4,5,6"));
        in.take("BSTOP 1");
        CHECK(in.ended(one) && !in.ended(zero), "BSTOP of another slot");
        in.take("BSTOP 0");
        CHECK(in.ended(zero), "and then of the first");
        in.take("BSTOP 2");
    }
    std::printf("[PASS] test_stop_targets\n");
}

static void test_format_lp_line() {
    std::vector<int32_t> ord;
    // Uniform 4-token logits -> exact log(1/4) = -1.386294
    const float unif[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    const std::string lu = format_lp_line(unif, 4, 1, 2, {}, ord);
    CHECK(lu.rfind("LP -1.386294 ", 0) == 0, "uniform chosen logprob must be -ln(4)");

    // Distinct logits: token 2 highest (4.0), token 0 second (2.0), token 3 third (1.0), token 1 lowest (0.0).
    const float logits[4] = {2.0f, 0.0f, 4.0f, 1.0f};
    const std::string ltop = format_lp_line(logits, 4, 2, 2, {}, ord);
    CHECK(ltop.find(" 2:") != std::string::npos && ltop.find(" 0:") != std::string::npos,
          "top-2 must include ids 2 and 0");
    CHECK(ltop.find(" 2:") < ltop.find(" 0:"), "top-K must be sorted descending");
    CHECK(ltop.find(" 3:") == std::string::npos && ltop.find(" 1:") == std::string::npos,
          "top-2 must omit lower-ranked ids");

    // allowed list: excludes chosen token (2), ignores out-of-vocab id (99), preserves requested ids (1, 3).
    const std::string lallow = format_lp_line(logits, 4, 2, 2, {2, 1, 99, 3}, ord);
    CHECK(lallow.find(" 2:") == std::string::npos, "allowed must not repeat chosen token");
    CHECK(lallow.find(" 1:") != std::string::npos && lallow.find(" 3:") != std::string::npos,
          "allowed must include valid requested ids");
    CHECK(lallow.find(" 99:") == std::string::npos, "allowed must skip out-of-vocab ids");

    // Out-of-range chosen token -> LP nan.
    CHECK(format_lp_line(logits, 4, -1, 2, {}, ord) == "LP nan", "negative token -> LP nan");
    CHECK(format_lp_line(logits, 4, 4, 2, {}, ord) == "LP nan", "oob token -> LP nan");

    // GEN logprobs & allowed parsing validation.
    GenCommand g;
    std::string err;
    CHECK(parse_gen_command("GEN 8 logprobs=5 allowed=1,42,7 10,20", g, err), "parse logprobs+allowed");
    CHECK(g.smp.logprobs_k == 5, "logprobs_k == 5");
    CHECK(g.smp.allowed_token_ids == (std::vector<int32_t>{1, 42, 7}), "allowed_token_ids == {1,42,7}");
    CHECK(parse_gen_command("GEN 4 logprobs=0 10,20", g, err) && g.smp.logprobs_k == 0, "logprobs=0 valid");
    CHECK(parse_gen_command("GEN 4 logprobs=20 10,20", g, err) && g.smp.logprobs_k == 20, "logprobs=20 valid");
    CHECK(!parse_gen_command("GEN 4 logprobs=-1 10,20", g, err), "logprobs=-1 rejected");
    CHECK(!parse_gen_command("GEN 4 logprobs=21 10,20", g, err), "logprobs=21 rejected");
    CHECK(!parse_gen_command("GEN 4 logprobs=abc 10,20", g, err), "logprobs=abc rejected");
    CHECK(!parse_gen_command("GEN 4 allowed= 10,20", g, err), "empty allowed rejected");
    CHECK(!parse_gen_command("GEN 4 allowed=1,-2 10,20", g, err), "negative allowed rejected");

    std::printf("[PASS] test_format_lp_line\n");
}

static void test_serve_schedule_validation() {
    for (auto b : {GlimmerBackend::cuda, GlimmerBackend::hip, GlimmerBackend::sycl, GlimmerBackend::metal}) {
        CHECK(serve_schedule(b, 1, 1, 2, false, false, false).decode_rows == 1, "solo split");
        CHECK(!serve_schedule(b, 2, 2, 1, false, false, false), "requires paged slots");
        CHECK(!serve_schedule(b, 2, 2, 2, true, false, false), "no multi-GPU batching");
        CHECK(!serve_schedule(b, 8, 4, 1, true, false, false), "actual capacity");
        CHECK(!serve_schedule(b, 65, 65, 1, true, false, false), "protocol limit");
        CHECK(!serve_schedule(b, 1, 1, 1, false, false, true), "requested vision unavailable");
        const auto wide = serve_schedule(b, 64, 64, 1, true, true, true);
        CHECK(wide && !wide.split() && wide.decode_rows == 64, "full width");
    }
    std::printf("[PASS] test_serve_schedule_validation\n");
}

void test_layer_split_parse() {
    std::vector<int> v;
    CHECK(glimmer_parse_layer_counts("18,18,16", v).empty() && v == std::vector<int>({18, 18, 16}), "parse: 18,18,16");
    CHECK(glimmer_parse_layer_counts("52", v).empty() && v == std::vector<int>({52}), "parse: 52");
    CHECK(glimmer_parse_layer_counts("0,0,0", v).empty(), "parse: zeros parse (rejected later by the range check)");
    for (const char* bad : {"18x,18,16", "18,18,16.5", "18,18,16,", ",18,18,16", "18,,16", "", "+18,18,16", "-1,26,27", " 18,18,16", "1000,1,1"})
        CHECK(!glimmer_parse_layer_counts(bad, v).empty(), (std::string("parse: rejects '") + bad + "'").c_str());
    std::printf("[PASS] test_layer_split_parse\n");
}

void test_ncard_layer_split_and_placement() {
    std::vector<int> dev;
    // --layer-split: positive counts, one per card, exactly kGlimmerLayers in total (checked before any allocation).
    CHECK(glimmer_layer_split_from_counts({52}, 1, dev).empty() && dev.size() == 52, "split: 52 on one card is valid");
    CHECK(!glimmer_layer_split_from_counts({1}, 1, dev).empty() && dev.empty(), "split: 1 layer on one card is rejected");
    CHECK(!glimmer_layer_split_from_counts({0, 0, 0}, 3, dev).empty(), "split: zero counts are rejected");
    CHECK(!glimmer_layer_split_from_counts({26, 26, 0}, 3, dev).empty(), "split: an empty card is rejected");
    CHECK(!glimmer_layer_split_from_counts({-1, 27, 26}, 3, dev).empty(), "split: negative counts are rejected");
    CHECK(!glimmer_layer_split_from_counts({40, 40, 40}, 3, dev).empty(), "split: a total above 52 is rejected");
    CHECK(!glimmer_layer_split_from_counts({18, 18, 15}, 3, dev).empty(), "split: a total below 52 is rejected");
    CHECK(!glimmer_layer_split_from_counts({26, 26}, 3, dev).empty(), "split: count must match the cards");
    CHECK(glimmer_layer_split_from_counts({18, 18, 16}, 3, dev).empty() && dev.size() == 52 && dev[17] == 0 &&
              dev[18] == 1 && dev[35] == 1 && dev[36] == 2 && dev.back() == 2,
          "split: 18,18,16 maps contiguous layers");

    auto req_for = [](std::initializer_list<int> gib) {
        GlimmerPlacementRequest r;
        r.n_gpus = static_cast<int>(gib.size());
        int d = 0;
        for (int g : gib) r.vram_bytes[d++] = static_cast<uint64_t>(g) * kGiB;
        r.sm_major = 8; r.sm_minor = 6; r.sm_count = 28;
        r.host_ram_available_bytes = 64ull * kGiB;
        r.requested_ctx = 131072;
        r.kv_override = GlimmerKvFormat::Fp16;
        r.draft_policy = GlimmerDraftPolicy::On;
        r.total_active_bytes = 185ull * kGiB / 10ull;
        return r;
    };
    auto ordered = [](const GlimmerPlacementPlan& pl, int n) {
        int prev = 0;
        for (int l = 0; l < kGlimmerLayers; ++l) {
            const int c = pl.layer_dev[static_cast<size_t>(l)];
            if (c < prev || c > prev + 1 || c >= n) return false;
            prev = c;
        }
        return pl.layer_dev[0] == 0 && pl.layer_dev[kGlimmerLayers - 1] == n - 1;
    };
    // Equal 12 GB cards: a valid, ordered placement with every card used.
    const auto eq = plan_glimmer_placement(req_for({12, 12, 12}));
    CHECK(eq.placement_error.empty() && ordered(eq, 3), "placement: 3x12 GiB is ordered and fits");
    // A 4 GiB tail cannot hold even one layer plus the head and drafter (review counterexample): reject, do not load.
    const auto small_tail = plan_glimmer_placement(req_for({24, 24, 4}));
    CHECK(!small_tail.placement_error.empty(), "placement: 24/24/4 GiB with the tail overfilled is rejected");
    // The small card first: layers move to the big cards, no error.
    const auto small_first = plan_glimmer_placement(req_for({4, 24, 24}));
    CHECK(small_first.placement_error.empty() && ordered(small_first, 3), "placement: 4/24/24 GiB fits");
    std::printf("[PASS] test_ncard_layer_split_and_placement\n");
}

void test_staggered_prefill_gate() {
    // No drafter: the drafter card (default 0) must not block the staggered path on 2, 3 or 8 cards.
    for (int n : {2, 3, 8})
        CHECK(glimmer_staggered_prefill_ok(n, false, false, false, /*use_dflash=*/false, /*draft_device=*/0, false, true),
              "staggered: runs without a drafter");
    CHECK(glimmer_staggered_prefill_ok(3, false, false, false, true, 2, false, true), "staggered: drafter on the tail");
    CHECK(!glimmer_staggered_prefill_ok(3, false, false, false, true, 0, false, true), "staggered: drafter off the tail");
    CHECK(!glimmer_staggered_prefill_ok(1, false, false, false, false, 0, false, true), "staggered: one card");
    CHECK(!glimmer_staggered_prefill_ok(2, true, false, false, false, 0, false, true), "staggered: tensor parallel");
    CHECK(!glimmer_staggered_prefill_ok(3, false, false, false, false, 0, true, true), "staggered: CPU FFN");
    CHECK(!glimmer_staggered_prefill_ok(3, false, false, false, false, 0, false, false), "staggered: no GPU embedding");
    std::printf("[PASS] test_staggered_prefill_gate\n");
}

#ifndef _WIN32
void test_sm86_pool_choice() {
    const uint64_t M = 1024ull * 1024ull, large = 256 * M;
    // 3+ cards: the budget decides; 3 GiB free alone no longer promotes the pool (review table: 3071/3072/3073 MiB).
    for (uint64_t f : {3071ull, 3072ull, 3073ull})
        CHECK(glimmer_sm86_pool_bytes(3, f * M, 4000 * M, 32 * M, large) == 64 * M, "pool: 3 cards, budget short -> 64 MiB");
    CHECK(glimmer_sm86_pool_bytes(3, 5000 * M, 4000 * M, 32 * M, large) == large, "pool: 3 cards, budget fits -> 256 MiB");
    CHECK(glimmer_sm86_pool_bytes(8, 900 * M, 4000 * M, 32 * M, large) == 32 * M, "pool: little free -> unchanged");
    // 1-2 cards keep the 3 GiB rule.
    CHECK(glimmer_sm86_pool_bytes(2, 3072 * M, ~0ull, 32 * M, large) == large, "pool: 2 cards, 3 GiB -> 256 MiB");
    CHECK(glimmer_sm86_pool_bytes(2, 3071 * M, 0, 32 * M, large) == 64 * M, "pool: 2 cards, under 3 GiB -> 64 MiB");
    // Work estimate counts only the layers placed on the card.
    GlimmerPlacementPlan pl;
    pl.kv_resident_layers = 13;
    pl.global_kv_vram_bytes = 13 * 100 * M;
    pl.swa_kv_bytes = static_cast<uint64_t>(kGlimmerSwaLayers) * 10 * M;
    const uint64_t a = glimmer_card_work_bytes(pl, 4, 12, 1024, false), b = glimmer_card_work_bytes(pl, 3, 13, 1024, false);
    CHECK(a - b == 90 * M, "work: one global layer more, one SWA layer less = +90 MiB");
    CHECK(glimmer_card_work_bytes(pl, 4, 12, 1024, true) - a == 256 * M, "work: the last card adds the drafter buffers");
    // Review case: 4 global + 14 SWA layers; the planner budgets 3 MiB per SWA layer (3,072 positions), the engine allocates
    // 4 MiB (4,096 with rollback slack). At the boundary the planner estimate picks the large pool, the allocated size does not.
    {
        GlimmerPlacementPlan p2 = pl;
        p2.swa_kv_bytes = static_cast<uint64_t>(kGlimmerSwaLayers) * 3 * M;
        const uint64_t est = glimmer_card_work_bytes(p2, 4, 14, 1024, false);
        const uint64_t alloc = glimmer_card_work_bytes(p2, 4, 14, 1024, false, 4 * M);
        CHECK(alloc - est == 14 * M, "work: allocated SWA ring adds 14 MiB over the estimate");
        const uint64_t reserve = 512 * M, free_b = est + large + reserve + 5 * M;
        CHECK(glimmer_sm86_pool_bytes(3, free_b, est + large + reserve, 32 * M, large) == large, "pool: estimate alone would pick 256 MiB");
        CHECK(glimmer_sm86_pool_bytes(3, free_b, alloc + large + reserve, 32 * M, large) == 64 * M, "pool: allocated SWA picks 64 MiB");
    }
    // 1-2 cards: the user work reserve still raises the bar (reserve + pool + 512 MiB when above 3 GiB), as on main.
    CHECK(glimmer_sm86_pool_bytes(2, 3500 * M, 0, 32 * M, large, 3072 * M) == 64 * M, "pool: 2 cards, user reserve 3 GiB -> 64 MiB");
    CHECK(glimmer_sm86_pool_bytes(2, 3840 * M, 0, 32 * M, large, 3072 * M) == large, "pool: 2 cards, reserve + pool + 512 MiB -> 256 MiB");
    std::printf("[PASS] test_sm86_pool_choice\n");
}

// ---- Request lanes: same-slot reuse right after a lane frees its slot (host stub engine) ----
struct LaneStubStats { int cached_tokens = 0; double pp_s = 0.0; int drafts_accepted = 0; int drafts_offered = 0; };
struct LaneStubFatal : std::runtime_error { using std::runtime_error::runtime_error; };
struct LaneStubOpts { WireSampleOptions operator()(const WireSampleOptions& w) const { return w; } };
struct LaneStubEngine {
    std::function<void()> after_first;
    template <class Opt, class OnDelta, class OnPrefill, class X>
    void generate(const std::vector<int32_t>&, int max_new, const Opt&, bool, LaneStubStats&, OnDelta&& on_delta, int,
                  OnPrefill&&, X) {
        for (int i = 0; i < max_new; ++i) {
            if (!on_delta(std::vector<int32_t>{100 + i})) break;
            if (i == 0 && after_first) after_first();
        }
    }
    void invalidate_cache() {}
};
using StubPool = LanePoolT<LaneStubEngine, LaneStubStats, LaneStubFatal, LaneStubOpts>;

BgenCommand lane_job(int n_ids, int max_new) {
    BgenCommand b;
    b.slot = 0;
    b.req.max_new = max_new;
    b.req.ignore_eos = true;
    b.req.ids.assign(static_cast<size_t>(n_ids), 7);
    return b;
}

// Runs fn with stdout (and stderr too with both=true) sent to a temp file and returns what was written.
template <class Fn> std::string capture_stdout(Fn&& fn, bool both = false) {
    std::fflush(stdout);
    std::fflush(stderr);
    char path[] = "/tmp/glimmer_lanes_XXXXXX";
    const int fd = mkstemp(path);
    const int saved = fd >= 0 ? dup(1) : -1;
    const int saved2 = both && fd >= 0 ? dup(2) : -1;
    if (fd < 0 || saved < 0 || dup2(fd, 1) < 0 || (both && (saved2 < 0 || dup2(fd, 2) < 0))) {
        if (saved >= 0) { dup2(saved, 1); close(saved); }
        if (saved2 >= 0) { dup2(saved2, 2); close(saved2); }
        if (fd >= 0) { close(fd); unlink(path); }
        return "SKIP";
    }
    fn();
    std::fflush(stdout);
    std::fflush(stderr);
    if (saved2 >= 0) { dup2(saved2, 2); close(saved2); }
    dup2(saved, 1);
    close(saved);
    std::string out;
    lseek(fd, 0, SEEK_SET);
    char buf[4096];
    for (ssize_t n; (n = read(fd, buf, sizeof buf)) > 0;) out.append(buf, static_cast<size_t>(n));
    close(fd);
    unlink(path);
    return out;
}

void test_lane_same_slot_reuse() {
    // 1. One-token path: the slot is reused the moment it is freed; each DONE must report its own prompt (7, then 41).
    {
        LaneStubEngine eng;
        std::vector<LaneStubEngine*> engines{&eng};
        std::string out = capture_stdout([&] {
            StubPool pool(engines, -1, -1);
            std::atomic<int> released{0};
            pool.on_release = [&](int) { if (released++ == 0) pool.submit(lane_job(41, 1)); };
            pool.submit(lane_job(7, 1));
            for (int i = 0; i < 400 && (released < 2 || pool.busy(0)); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        });
        if (out == "SKIP") { std::printf("[SKIP] test_lane_same_slot_reuse (no temp file)\n"); return; }
        const size_t a = out.find("DONE 1 7 "), b = out.find("DONE 1 41 ");
        CHECK(a != std::string::npos && b != std::string::npos && a < b, "lanes: same-slot reuse keeps each request's prompt");
    }
    // 2. A cancelled lane ends with BDONE ... cancel even if the slot is reused (and its cancel flag reset) at once.
    {
        LaneStubEngine eng;
        std::vector<LaneStubEngine*> engines{&eng};
        std::string out = capture_stdout([&] {
            StubPool pool(engines, -1, -1);
            std::atomic<int> released{0};
            eng.after_first = [&] { pool.stop(0); };
            pool.on_release = [&](int) { if (released++ == 0) { eng.after_first = nullptr; pool.submit(lane_job(41, 1)); } };
            pool.submit(lane_job(7, 8));
            for (int i = 0; i < 400 && (released < 2 || pool.busy(0)); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }, true);
        if (out == "SKIP") { std::printf("[SKIP] test_lane_same_slot_reuse case 2 (no temp file)\n"); return; }
        CHECK(out.find("BDONE 0 1 cancel") != std::string::npos, "lanes: BDONE says cancel after a same-slot submit");
        // The finished request's log line is written after the slot is freed: it must still report its own prompt.
        CHECK(out.find("lane 0: prompt 7 ") != std::string::npos, "lanes: a cancelled request keeps its prompt after a same-slot submit");
        CHECK(out.find("DONE 1 41 ") != std::string::npos, "lanes: the next request on the slot still runs");
    }
    // 3. Sequence tracking from main: a BSTOP read by Lines ends the running request (BDONE ... cancel), and the next
    //    request on the same slot, with its own sequence number, is not stopped by it.
    {
        LaneStubEngine eng;
        std::vector<LaneStubEngine*> engines{&eng};
        Lines in;
        auto take = [&](const std::string& line) {
            in.take(line);
            std::string got;
            uint64_t seq = 0;
            bool eof = false;
            in.try_next(got, seq, eof);
            return seq;
        };
        std::string out = capture_stdout([&] {
            StubPool pool(engines, -1, -1);
            std::atomic<int> released{0};
            eng.after_first = [&] { in.take("BSTOP 0"); };
            pool.on_release = [&](int) {
                if (released++ == 0) { eng.after_first = nullptr; pool.submit(lane_job(41, 3), take("BGEN 0 3 4,5,6"), &in); }
            };
            pool.submit(lane_job(7, 8), take("BGEN 0 8 1,2,3"), &in);
            for (int i = 0; i < 400 && (released < 2 || pool.busy(0)); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        });
        CHECK(out.find("BDONE 0 1 cancel") != std::string::npos, "lanes: a BSTOP through Lines ends the running request");
        CHECK(out.find("BDONE 0 3 length") != std::string::npos, "lanes: the next request on the slot is not stopped by it");
    }
    std::printf("[PASS] test_lane_same_slot_reuse\n");
}

#endif  // !_WIN32
} // namespace

int main() {
    test_byield_command();
    test_stop_targets();
    test_image_hash_and_bf16();
    test_multimodal_plan_and_prefix_reuse();
    test_dflash_rollback_and_swa_ring_policy();
    test_host_slot_cache();
    test_e12_tier2_ssd_kv_spill();
    test_e9_wide24_wide32_suffix_burst();
    test_format_lp_line();
    test_serve_schedule_validation();
    test_layer_split_parse();
    test_ncard_layer_split_and_placement();
    test_staggered_prefill_gate();
#ifndef _WIN32
    test_lane_same_slot_reuse();
    test_sm86_pool_choice();
#endif
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_protocol_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_protocol_tests PASSED\n");
    return 0;
}
