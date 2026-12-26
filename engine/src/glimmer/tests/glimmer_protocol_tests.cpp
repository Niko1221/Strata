// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Pure host unit tests for Muse-Glimmer wire protocol, BYIELD handling, multimodal prefix cache
// planning/clamping, and SWA/DFlash rollback prefix reuse (#11186, #10996).

#include "glimmer_protocol.hpp"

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

    // Continuation validation checks
    CHECK(validate_explicit_continuation(100, 120, 1000, true, 100, 2048, 4096, 0) != nullptr,
          "corrupted KV must reject pos0 > 0");
    CHECK(validate_explicit_continuation(101, 120, 1000, false, 100, 2048, 4096, 0) != nullptr,
          "pos0 > kv_valid_end must reject");
    CHECK(validate_explicit_continuation(100, 120, 1000, false, 100, 2048, 4096, 0) == nullptr,
          "valid continuation must pass");

    std::printf("[PASS] test_dflash_rollback_and_swa_ring_policy\n");
}

void test_swa_checkpoint_bounds_and_seam_trim() {
    constexpr int kSw = 2048;
    constexpr int kSlack = 128;
    constexpr int kPrefix = 16065;
    std::vector<int32_t> ckpt_toks(static_cast<size_t>(kPrefix));
    for (int i = 0; i < kPrefix; ++i) ckpt_toks[static_cast<size_t>(i)] = (i % 997) + 1;

    const int64_t swa_start = kPrefix - (kSw + kSlack); // 13889
    std::vector<int32_t> sibling = ckpt_toks;
    sibling.push_back(7777);

    // Exact match recovers full prefix.
    CHECK(match_swa_checkpoint_prefix(true, false, kPrefix, swa_start, kPrefix + 5000,
                                      ckpt_toks, sibling, kSw) == kPrefix,
          "exact sibling prompt must match full checkpoint prefix");

    // Corrupted KV or invalid checkpoint must return 0.
    CHECK(match_swa_checkpoint_prefix(true, true, kPrefix, swa_start, kPrefix + 5000,
                                      ckpt_toks, sibling, kSw) == 0,
          "corrupted KV must disable checkpoint reuse");
    CHECK(match_swa_checkpoint_prefix(false, false, kPrefix, swa_start, kPrefix + 5000,
                                      ckpt_toks, sibling, kSw) == 0,
          "invalid checkpoint must return 0");

    // Minor token-seam shift (-3 tokens inside 128-token slack) still has full 2048-token SWA coverage.
    std::vector<int32_t> seam = ckpt_toks;
    seam[kPrefix - 3] = 99999;
    seam.push_back(8888);
    CHECK(match_swa_checkpoint_prefix(true, false, kPrefix, swa_start, kPrefix + 5000,
                                      ckpt_toks, seam, kSw) == kPrefix - 3,
          "3-token seam shift within slack must match at kPrefix - 3");

    // Divergence deeper than slack (earliest < swa_start) must safely return 0.
    std::vector<int32_t> deep_div = ckpt_toks;
    deep_div[kPrefix - 200] = 99999;
    CHECK(match_swa_checkpoint_prefix(true, false, kPrefix, swa_start, kPrefix + 5000,
                                      ckpt_toks, deep_div, kSw) == 0,
          "divergence past slack must reject checkpoint");

    // Trimming bounds on write_pos:
    int pos = kPrefix;
    CHECK(trim_swa_checkpoint_bounds(pos, swa_start, kPrefix + 100, kSw) && pos == kPrefix,
          "write past ckpt_pos leaves checkpoint untouched");
    CHECK(trim_swa_checkpoint_bounds(pos, swa_start, kPrefix - 3, kSw) && pos == kPrefix - 3,
          "write at seam within slack trims ckpt_pos safely");
    CHECK(!trim_swa_checkpoint_bounds(pos, swa_start, kPrefix - 200, kSw),
          "write before slack invalidates checkpoint");

    // ckpt_pos > kv_valid_end must be rejected.
    CHECK(match_swa_checkpoint_prefix(true, false, kPrefix, swa_start, kPrefix - 1,
                                      ckpt_toks, sibling, kSw) == 0,
          "ckpt_pos past kv_valid_end must return 0");

    // Modulo-ring wrap spans: non-wrap, wrap, full-ring, and invalid inputs.
    int s0 = 0, n1 = 0, n2 = 0;
    CHECK(compute_ring_wrap_spans(100, 500, 4096, s0, n1, n2) && s0 == 100 && n1 == 500 && n2 == 0,
          "non-wrapping ring slice");
    CHECK(compute_ring_wrap_spans(3900, 500, 4096, s0, n1, n2) && s0 == 3900 && n1 == 196 && n2 == 304,
          "wrapping ring slice");
    CHECK(compute_ring_wrap_spans(4096, 4096, 4096, s0, n1, n2) && s0 == 0 && n1 == 4096 && n2 == 0,
          "full-ring slice");
    CHECK(!compute_ring_wrap_spans(0, 0, 4096, s0, n1, n2), "zero-length slice rejected");
    CHECK(!compute_ring_wrap_spans(0, 4097, 4096, s0, n1, n2), "oversized slice rejected");
    CHECK(!compute_ring_wrap_spans(-1, 10, 4096, s0, n1, n2), "negative start rejected");

    // Restore bounds validation: exact row count (lcp - swa_start), ring_cap ceiling, and host buffer size.
    int rn = 0;
    CHECK(validate_ring_restore_bounds(swa_start, kPrefix - 3, 4096, 1024,
                                       static_cast<size_t>(kPrefix - 3 - swa_start) * 1024, rn) &&
          rn == (kPrefix - 3 - swa_start),
          "restore must copy exactly lcp - swa_start rows");
    CHECK(!validate_ring_restore_bounds(1000, 1000 + 4097, 4096, 1024, 5000ull * 1024ull, rn),
          "restore_n > ring_cap must be rejected");
    CHECK(!validate_ring_restore_bounds(swa_start, kPrefix, 4096, 1024,
                                        static_cast<size_t>(kPrefix - swa_start) * 1024 - 1, rn),
          "restore_n * row_bytes > host_buf.size() must be rejected");

    // 2-slot promotion policy: exact match moves (1), seam match copies+trims without losing latest (2).
    CHECK(plan_swa_checkpoint_promotion(false, 0, kPrefix, 0, kPrefix) == 1,
          "exact match promotes by move");
    CHECK(plan_swa_checkpoint_promotion(false, 0, kPrefix, 0, kPrefix - 3) == 2,
          "seam match promotes by copy+trim so longer latest stays intact");
    CHECK(plan_swa_checkpoint_promotion(true, kPrefix, kPrefix + 100, kPrefix, kPrefix) == 0,
          "when shared already matches equally deep, do not overwrite");

    std::printf("[PASS] test_swa_checkpoint_bounds_and_seam_trim\n");
}

} // namespace

int main() {
    test_byield_command();
    test_image_hash_and_bf16();
    test_multimodal_plan_and_prefix_reuse();
    test_dflash_rollback_and_swa_ring_policy();
    test_swa_checkpoint_bounds_and_seam_trim();
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_protocol_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_protocol_tests PASSED\n");
    return 0;
}
