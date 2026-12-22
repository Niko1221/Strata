// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Host-runnable deterministic regression tests for Muse-Glimmer multimodal prefix caching.
// Covers all 15 prefix-reuse, invalidation, SWA, DFlash-2, cancellation, and longevity cases
// with zero GPU requirement.

#include "../glimmer_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::glimmer;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg);                  \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                                    \
    do {                                                                                       \
        const auto va_ = (a);                                                                  \
        const auto vb_ = (b);                                                                  \
        if (!(va_ == vb_)) {                                                                   \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg)                   \
                 << " (got " << va_ << ", expected " << vb_ << ")";                            \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

struct TurnResult {
    int total_prompt_tokens = 0;
    int reused_tokens = 0;
    int fresh_text_tokens = 0;
    int fresh_image_tokens = 0;
    int images_ingested = 0;
    bool cancelled = false;
    std::vector<int32_t> final_kv_prefix; // KV contents [0..total_prompt_tokens) after prefill
};

// Faithful state-machine model of GlimmerEngine's solo KV prefix tracker + glimmer_main.cpp's
// multimodal execution path, used to verify prefix reuse and exact KV equivalence vs uncached cold runs.
struct MockGlimmerEngine {
    static constexpr int kVocab = 201088;
    int target_sw_win = 2048;
    int target_swa_ring_cap = 3072;
    bool use_dflash = true;
    int draft_sw_win = 2048;
    int draft_ring_cap = 2080;
    int draft_block_size = 16;

    std::vector<int32_t> cached_prompt;
    std::vector<int32_t> kv_cells; // exact expanded token/vision IDs currently stored in KV slots
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;
    bool kv_corrupted = false;

    void invalidate_cache() {
        cached_prompt.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
    }

    void note_writes(int pos0, int n, bool wrote_draft_taps) {
        if (n <= 0) return;
        const int64_t end_pos = static_cast<int64_t>(pos0) + n;
        if (target_swa_ring_cap > 0 && end_pos > target_swa_ring_cap) {
            target_swa_oldest = std::max(target_swa_oldest, end_pos - target_swa_ring_cap);
        }
        if (use_dflash) {
            if (wrote_draft_taps) {
                if (draft_ring_cap > 0 && end_pos > draft_ring_cap) {
                    draft_kv_oldest = std::max(draft_kv_oldest, end_pos - draft_ring_cap);
                }
            } else {
                draft_kv_valid_from = std::max(draft_kv_valid_from, end_pos);
            }
        }
    }

    void write_kv(int pos0, const std::vector<int32_t>& vals) {
        if (pos0 == 0) {
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            kv_corrupted = false;
        }
        if (static_cast<int>(kv_cells.size()) < pos0 + static_cast<int>(vals.size())) {
            kv_cells.resize(static_cast<size_t>(pos0) + vals.size(), -1);
        }
        for (size_t i = 0; i < vals.size(); ++i) {
            kv_cells[static_cast<size_t>(pos0) + i] = vals[i];
        }
    }

    int match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                            const std::function<int(int)>& clamp_fn = nullptr) const {
        return match_prefix_ids(
            cached_prompt, expanded_ids, !kv_corrupted && reuse_prefix, clamp_fn,
            target_sw_win, target_swa_ring_cap, target_swa_oldest,
            use_dflash, draft_sw_win, draft_block_size,
            draft_kv_oldest, draft_kv_valid_from);
    }

    // Mirrors glimmer_main.cpp + GlimmerEngine::generate for text-only and multimodal requests.
    TurnResult run_turn(const std::vector<int32_t>& req_ids,
                        const std::vector<uint64_t>& img_hashes,
                        const std::vector<int>& img_counts,
                        bool cache_prompt,
                        const std::vector<int32_t>& generated_tokens = {42, 43},
                        bool cancel_during_prefill = false,
                        bool cancel_after_first_tok = false) {
        TurnResult res;
        if (img_hashes.empty()) {
            const int reused = match_cached_prefix(req_ids, cache_prompt);
            res.total_prompt_tokens = static_cast<int>(req_ids.size());
            res.reused_tokens = reused;
            if (reused == 0) {
                target_swa_oldest = 0;
                draft_kv_oldest = 0;
                draft_kv_valid_from = 0;
                kv_corrupted = false;
            }
            if (cancel_during_prefill) {
                invalidate_cache();
                res.cancelled = true;
                return res;
            }
            const int fresh = res.total_prompt_tokens - reused;
            res.fresh_text_tokens = fresh;
            std::vector<int32_t> slice(req_ids.begin() + reused, req_ids.end());
            write_kv(reused, slice);
            const int tap_start = (use_dflash && draft_sw_win > 0)
                ? std::max(0, res.total_prompt_tokens - draft_sw_win) : 0;
            if (reused < tap_start) {
                note_writes(reused, tap_start - reused, false);
                note_writes(tap_start, res.total_prompt_tokens - tap_start, true);
            } else {
                note_writes(reused, fresh, true);
            }
            res.final_kv_prefix.assign(kv_cells.begin(), kv_cells.begin() + res.total_prompt_tokens);
            cached_prompt = req_ids;
            if (!cancel_after_first_tok && generated_tokens.size() > 1) {
                std::vector<int32_t> dec(generated_tokens.begin(), generated_tokens.end() - 1);
                write_kv(res.total_prompt_tokens, dec);
                note_writes(res.total_prompt_tokens, static_cast<int>(dec.size()), true);
                cached_prompt.insert(cached_prompt.end(), dec.begin(), dec.end());
            }
            res.cancelled = cancel_after_first_tok;
            return res;
        }

        const MultimodalPlan plan = build_multimodal_plan(req_ids, img_hashes, img_counts, kVocab, 0);
        res.total_prompt_tokens = plan.total_tokens;
        const int mm_reused = match_cached_prefix(
            plan.expanded_ids, cache_prompt,
            [&](int raw) { return clamp_multimodal_prefix_reuse(plan, raw); });
        res.reused_tokens = mm_reused;

        int prior_pp_done = mm_reused;
        const size_t last_idx = plan.segments.size() - 1;
        for (size_t s_idx = 0; s_idx < last_idx; ++s_idx) {
            const auto& seg = plan.segments[s_idx];
            if (seg.end_pos <= prior_pp_done) continue;
            if (cancel_during_prefill) {
                invalidate_cache();
                res.cancelled = true;
                return res;
            }
            cached_prompt.clear(); // prefill_tokens / ingest_embeddings clear cached_prompt
            if (!seg.is_image) {
                const int skip = std::max(0, prior_pp_done - seg.start_pos);
                const int seg_n = static_cast<int>(seg.tokens.size()) - skip;
                if (seg_n > 0) {
                    std::vector<int32_t> slice(seg.tokens.begin() + skip, seg.tokens.end());
                    write_kv(seg.start_pos + skip, slice);
                    note_writes(seg.start_pos + skip, seg_n, true);
                    res.fresh_text_tokens += seg_n;
                    prior_pp_done += seg_n;
                }
            } else {
                const int n_img = seg.end_pos - seg.start_pos;
                std::vector<int32_t> img_ids(
                    plan.expanded_ids.begin() + seg.start_pos,
                    plan.expanded_ids.begin() + seg.end_pos);
                write_kv(seg.start_pos, img_ids);
                note_writes(seg.start_pos, n_img, true);
                res.fresh_image_tokens += n_img;
                res.images_ingested += 1;
                prior_pp_done += n_img;
            }
        }

        if (cancel_during_prefill) {
            invalidate_cache();
            res.cancelled = true;
            return res;
        }

        const auto& tail = plan.segments[last_idx];
        const int tail_skip = std::max(0, prior_pp_done - tail.start_pos);
        const int tail_n = static_cast<int>(tail.tokens.size()) - tail_skip;
        const int tail_pos0 = tail.start_pos + tail_skip;
        CHECK_TRUE(tail_n >= 1, "tail segment must keep >= 1 token for generate()");
        std::vector<int32_t> tail_slice(tail.tokens.begin() + tail_skip, tail.tokens.end());
        write_kv(tail_pos0, tail_slice);
        const int tap_start = (use_dflash && draft_sw_win > 0)
            ? std::max(0, plan.total_tokens - draft_sw_win) : 0;
        if (tail_pos0 < tap_start) {
            note_writes(tail_pos0, tap_start - tail_pos0, false);
            note_writes(tap_start, plan.total_tokens - tap_start, true);
        } else {
            note_writes(tail_pos0, tail_n, true);
        }
        res.fresh_text_tokens += tail_n;
        res.final_kv_prefix.assign(kv_cells.begin(), kv_cells.begin() + plan.total_tokens);

        cached_prompt = plan.expanded_ids;
        if (!cancel_after_first_tok && generated_tokens.size() > 1) {
            std::vector<int32_t> dec(generated_tokens.begin(), generated_tokens.end() - 1);
            write_kv(plan.total_tokens, dec);
            note_writes(plan.total_tokens, static_cast<int>(dec.size()), true);
            cached_prompt.insert(cached_prompt.end(), dec.begin(), dec.end());
        }
        res.cancelled = cancel_after_first_tok;
        return res;
    }
};

static std::vector<int32_t> make_tokens(int count, int32_t start_id = 100) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) out.push_back(start_id + (i % 50000));
    return out;
}

// Verify cached execution produces the exact same KV sequence as a fresh uncached reference run.
static void assert_kv_matches_uncached_ref(const TurnResult& cached_res,
                                           const std::vector<int32_t>& req_ids,
                                           const std::vector<uint64_t>& img_hashes,
                                           const std::vector<int>& img_counts,
                                           const char* label) {
    MockGlimmerEngine ref;
    const TurnResult ref_res = ref.run_turn(req_ids, img_hashes, img_counts, /*cache_prompt=*/false);
    CHECK_EQ(ref_res.reused_tokens, 0, std::string(label) + ": uncached ref must reuse 0");
    CHECK_EQ(cached_res.total_prompt_tokens, ref_res.total_prompt_tokens,
             std::string(label) + ": total prompt tokens mismatch vs uncached ref");
    CHECK_TRUE(cached_res.final_kv_prefix == ref_res.final_kv_prefix,
               std::string(label) + ": KV state diverged from deterministic uncached reference");
}

static void test_ids_and_helpers() {
    CHECK_TRUE(image_placeholder_error(0, 0) == nullptr, "0,0 ok");
    CHECK_TRUE(image_placeholder_error(0, 1) == nullptr, "0,1 head fallback ok");
    CHECK_TRUE(image_placeholder_error(1, 1) == nullptr, "1,1 ok");
    CHECK_TRUE(image_placeholder_error(2, 2) == nullptr, "2,2 ok");
    CHECK_TRUE(image_placeholder_error(0, 2) != nullptr, "0,2 fail");
    CHECK_TRUE(image_placeholder_error(1, 2) != nullptr, "1,2 fail");

    constexpr int vocab = MockGlimmerEngine::kVocab;
    const uint64_t h1 = mix_vision_config_hash(0x214ec08cf4176983ULL, 896, 14, 2, 6656);
    const uint64_t h2 = mix_vision_config_hash(0x214ec08cf4176983ULL, 448, 14, 2, 6656);
    CHECK_TRUE(h1 != h2, "vision geometry change must alter prefix hash");
    for (int j = 0; j < 256; ++j) {
        const int32_t id = glimmer_image_prefix_id(h1, j, vocab);
        CHECK_TRUE(id >= vocab && id < std::numeric_limits<int32_t>::max(),
                   "synthetic image ID must stay strictly above vocab and below INT32_MAX");
    }
    CHECK_TRUE(glimmer_image_prefix_id(h1, 0, vocab) != glimmer_image_prefix_id(h1, 1, vocab),
               "distinct patch positions must map to distinct synthetic IDs");

    const std::vector<float> f32 = {0.0f, 1.0f, -2.5f, 3.1415926f, 65.000999f};
    const auto bf16 = pack_f32_to_bf16_rne(f32);
    CHECK_EQ(bf16.size(), f32.size(), "bf16 length");
    CHECK_EQ(bf16[1], static_cast<uint16_t>(0x3F80), "1.0f -> 0x3F80");
    // M1: canonical BF16 round-trip must be idempotent across miss & cache-hit paths
    const auto unpacked1 = unpack_bf16_to_f32(bf16);
    const auto unpacked2 = unpack_bf16_to_f32(pack_f32_to_bf16_rne(unpacked1));
    CHECK_TRUE(unpacked1 == unpacked2, "canonical BF16 unpack/repack must be bit-identical");

    // H3: uniform explicit continuation checks (corruption, extent gap, SWA floor, DFlash-2 floor)
    CHECK_TRUE(validate_explicit_continuation(0, 100, true, 0, 2048, 3072, 0, true, 2048, 16, 0, 0, true) == nullptr,
               "pos0=0 always allowed");
    CHECK_TRUE(validate_explicit_continuation(10, 50, true, 100, 2048, 3072, 0, true, 2048, 16, 0, 0, true) != nullptr,
               "corrupted KV must reject pos0>0");
    CHECK_TRUE(validate_explicit_continuation(120, 150, false, 100, 2048, 3072, 0, true, 2048, 16, 0, 0, true) != nullptr,
               "pos0 beyond kv_valid_end must be rejected");
    CHECK_TRUE(validate_explicit_continuation(2500, 2600, false, 4500, 2048, 3072, 1428, false, 2048, 16, 0, 0, true) != nullptr,
               "pos0 below target SWA ring floor must be rejected");
    CHECK_TRUE(validate_explicit_continuation(3900, 3950, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 0, true) != nullptr,
               "pos0 below DFlash-2 draft ring floor must be rejected at generate()");
    CHECK_TRUE(validate_explicit_continuation(3900, 3950, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 0, false) == nullptr,
               "prefill check_draft_floor=false permits valid target SWA continuation");
    CHECK_TRUE(validate_explicit_continuation(4400, 4500, false, 4500, 2048, 3072, 1428, true, 2048, 16, 2420, 2450, true) == nullptr,
               "valid explicit continuation within both target and draft rings must pass");

    // N1 & N2: paged slot-0 handoff invalidates extent, and paged SWA ring (batch_swa_cap=2304) enforces exact floor
    {
        const int batch_swa_cap = 2304;
        const int target_sw_win = 2048;
        // Write 4096 positions through paged slot 0 -> oldest live SWA position is 4096 - 2304 = 1792.
        const int64_t paged_oldest = 4096 - batch_swa_cap;
        CHECK_EQ(paged_oldest, 1792, "paged SWA oldest floor");
        CHECK_TRUE(validate_explicit_continuation(2000, 2001, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) != nullptr,
                   "N2: paged rewind to 2000 needs keys from 0 < 1792 and must fail");
        CHECK_TRUE(validate_explicit_continuation(3838, 3839, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) != nullptr,
                   "N2: one position below exact paged oldest boundary (earliest=1791 < 1792) must fail");
        CHECK_TRUE(validate_explicit_continuation(3839, 3840, false, 4096, target_sw_win, batch_swa_cap, paged_oldest,
                                                  false, 0, 16, 0, 0, true) == nullptr,
                   "N2: exact paged oldest boundary (earliest=1792 == 1792) must pass");
        // N1: after slot-0 batch admission invalidates solo state (kv_valid_end=0, kv_corrupted=true), pos0=8 must fail
        CHECK_TRUE(validate_explicit_continuation(8, 9, true, 0, target_sw_win, batch_swa_cap, 0,
                                                  false, 0, 16, 0, 0, false) != nullptr,
                   "N1: pos0>0 after slot-0 batch handoff must fail");
        // N6: 64-bit end calculation does not wrap on large inputs
        CHECK_TRUE(validate_explicit_continuation(1, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 100,
                                                  false, 100, target_sw_win, 3072, 0,
                                                  true, 2048, 16, 0, 0, true) == nullptr,
                   "N6: 64-bit end arithmetic handles >INT32_MAX without signed overflow");
        bool threw_overflow = false;
        try {
            (void)build_multimodal_plan({1, kGlimmerPatchId, 2}, {0x1234ULL}, {16},
                                        MockGlimmerEngine::kVocab, std::numeric_limits<int>::max() - 1);
        } catch (const std::overflow_error&) {
            threw_overflow = true;
        }
        CHECK_TRUE(threw_overflow, "N6: build_multimodal_plan throws cleanly instead of signed overflow near INT_MAX");
    }

    // H1: single immutable byte snapshot helper read_file_bytes + hash_image_bytes
    {
        const std::string tmp_path = "/tmp/glimmer_proto_h1_test.bin";
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            out.write("IMG_A_BYTES_12345", 17);
        }
        std::vector<uint8_t> snap_a;
        std::string err;
        CHECK_TRUE(read_file_bytes(tmp_path, snap_a, err), "read_file_bytes A");
        const uint64_t ha = hash_image_bytes(snap_a.data(), snap_a.size());
        // Overwrite file on disk after snapshot: snapshot hash & bytes remain immutable
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            out.write("IMG_B_BYTES_99999", 17);
        }
        std::vector<uint8_t> snap_b;
        CHECK_TRUE(read_file_bytes(tmp_path, snap_b, err), "read_file_bytes B");
        const uint64_t hb = hash_image_bytes(snap_b.data(), snap_b.size());
        CHECK_TRUE(ha != hb, "distinct equal-length image files must hash distinctly");
        CHECK_EQ(hash_image_bytes(snap_a.data(), snap_a.size()), ha, "immutable snapshot A unchanged after disk swap");
        std::remove(tmp_path.c_str());
    }
    std::printf("[PASS] test_ids_and_helpers (incl. H1 snapshot, H3 continuation, M1 canonical BF16)\n");
}

static void test_matrix_15_cases() {
    const uint64_t imgA = mix_vision_config_hash(0x1111111111111111ULL, 896, 14, 2, 6656);
    const uint64_t imgB = mix_vision_config_hash(0x2222222222222222ULL, 896, 14, 2, 6656);
    const uint64_t imgA_alt_cfg = mix_vision_config_hash(0x1111111111111111ULL, 672, 14, 2, 6656);

    // Case 1: Text-only append
    {
        MockGlimmerEngine eng;
        auto t1 = make_tokens(200, 100);
        auto r1 = eng.run_turn(t1, {}, {}, true, {901, 902});
        CHECK_EQ(r1.reused_tokens, 0, "case1 cold");
        auto t2 = t1;
        t2.push_back(901);
        t2.push_back(902);
        auto extra = make_tokens(30, 5000);
        t2.insert(t2.end(), extra.begin(), extra.end());
        auto r2 = eng.run_turn(t2, {}, {}, true);
        CHECK_EQ(r2.reused_tokens, 201, "case1 text-only append reuse");
        assert_kv_matches_uncached_ref(r2, t2, {}, {}, "case1");
        std::printf("[PASS] Case 01: text-only append (reused=%d/%d)\n", r2.reused_tokens, r2.total_prompt_tokens);
    }

    // Case 2 & 3: Identical historical image + Identical image with appended text
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(120, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto tail1 = make_tokens(80, 1000);
        p1.insert(p1.end(), tail1.begin(), tail1.end());

        auto r1 = eng.run_turn(p1, {imgA}, {144}, true, {700, 701, 702});
        CHECK_EQ(r1.reused_tokens, 0, "case2 cold");
        CHECK_EQ(r1.images_ingested, 1, "case2 cold ingests image");
        CHECK_EQ(r1.total_prompt_tokens, 120 + 1 + 144 + 1 + 80, "case2 expanded total");

        // Case 2: exact repeat of identical multimodal prompt
        auto r2 = eng.run_turn(p1, {imgA}, {144}, true, {700, 701, 702});
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens - 1, "case2 identical image reuses N-1");
        CHECK_EQ(r2.images_ingested, 0, "case2 skips cached image");
        assert_kv_matches_uncached_ref(r2, p1, {imgA}, {144}, "case2");

        // Case 3: append generated reply + new user turn
        auto p3 = p1;
        p3.push_back(700);
        p3.push_back(701);
        p3.push_back(702);
        auto follow = make_tokens(40, 2000);
        p3.insert(p3.end(), follow.begin(), follow.end());
        auto r3 = eng.run_turn(p3, {imgA}, {144}, true);
        CHECK_EQ(r3.reused_tokens, r1.total_prompt_tokens + 2, "case3 reuses image + prior text + gen[:-1]");
        CHECK_EQ(r3.images_ingested, 0, "case3 skips cached image");
        CHECK_EQ(r3.fresh_text_tokens, 41, "case3 processes only fresh tail");
        assert_kv_matches_uncached_ref(r3, p3, {imgA}, {144}, "case3");
        std::printf("[PASS] Case 02/03: identical image + appended text (reused=%d/%d)\n",
                    r3.reused_tokens, r3.total_prompt_tokens);
    }

    // Case 4: Changed image (content change + vision config change)
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(100, 10);
        p.push_back(kGlimmerImgStartId);
        p.push_back(kGlimmerPatchId);
        p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(50, 1000);
        p.insert(p.end(), tail.begin(), tail.end());

        eng.run_turn(p, {imgA}, {144}, true);
        auto r_changed = eng.run_turn(p, {imgB}, {144}, true);
        CHECK_EQ(r_changed.reused_tokens, 101, "case4 invalidates at changed image start_pos (keeps text before)");
        CHECK_EQ(r_changed.images_ingested, 1, "case4 re-ingests changed image");
        assert_kv_matches_uncached_ref(r_changed, p, {imgB}, {144}, "case4-content");

        eng.run_turn(p, {imgA}, {144}, true);
        auto r_cfg = eng.run_turn(p, {imgA_alt_cfg}, {144}, true);
        CHECK_EQ(r_cfg.reused_tokens, 101, "case4 vision config change invalidates at image start_pos");
        assert_kv_matches_uncached_ref(r_cfg, p, {imgA_alt_cfg}, {144}, "case4-cfg");
        std::printf("[PASS] Case 04: changed image / vision config invalidation (reused=%d)\n",
                    r_changed.reused_tokens);
    }

    // Case 5: Added second image
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(100, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto mid = make_tokens(60, 500);
        p1.insert(p1.end(), mid.begin(), mid.end());
        auto r1 = eng.run_turn(p1, {imgA}, {144}, true, {800, 801});

        auto p2 = p1;
        p2.push_back(800);
        p2.push_back(801);
        p2.push_back(kGlimmerImgStartId);
        p2.push_back(kGlimmerPatchId);
        p2.push_back(kGlimmerImgEndId);
        auto tail2 = make_tokens(30, 900);
        p2.insert(p2.end(), tail2.begin(), tail2.end());
        auto r2 = eng.run_turn(p2, {imgA, imgB}, {144, 196}, true);
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens + 1, "case5 preserves full prefix including imgA");
        CHECK_EQ(r2.images_ingested, 1, "case5 ingests only imgB");
        CHECK_EQ(r2.fresh_image_tokens, 196, "case5 fresh image tokens == imgB");
        assert_kv_matches_uncached_ref(r2, p2, {imgA, imgB}, {144, 196}, "case5");
        std::printf("[PASS] Case 05: added second image (reused=%d/%d, ingested=%d)\n",
                    r2.reused_tokens, r2.total_prompt_tokens, r2.images_ingested);
    }

    // Case 6: Removed image (multimodal -> text-only)
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(80, 10);
        p1.push_back(kGlimmerImgStartId);
        p1.push_back(kGlimmerPatchId);
        p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        auto p_text = make_tokens(80, 10);
        p_text.insert(p_text.end(), tail.begin(), tail.end());
        auto r2 = eng.run_turn(p_text, {}, {}, true);
        CHECK_EQ(r2.reused_tokens, 80, "case6 removed image invalidates at image boundary");
        assert_kv_matches_uncached_ref(r2, p_text, {}, {}, "case6");
        std::printf("[PASS] Case 06: removed image (reused=%d/%d)\n", r2.reused_tokens, r2.total_prompt_tokens);
    }

    // Case 7: Reordered images ([imgA, imgB] -> [imgB, imgA])
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(50, 10);
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto mid = make_tokens(20, 300);
        p.insert(p.end(), mid.begin(), mid.end());
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(20, 600);
        p.insert(p.end(), tail.begin(), tail.end());

        eng.run_turn(p, {imgA, imgB}, {144, 144}, true);
        auto r2 = eng.run_turn(p, {imgB, imgA}, {144, 144}, true);
        CHECK_EQ(r2.reused_tokens, 51, "case7 reordered images invalidated at first image");
        CHECK_EQ(r2.images_ingested, 2, "case7 re-ingests both reordered images");
        assert_kv_matches_uncached_ref(r2, p, {imgB, imgA}, {144, 144}, "case7");
        std::printf("[PASS] Case 07: reordered images (reused=%d, ingested=%d)\n",
                    r2.reused_tokens, r2.images_ingested);
    }

    // Case 8: Modified earlier text before image
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(100, 10);
        p1.push_back(kGlimmerImgStartId); p1.push_back(kGlimmerPatchId); p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        auto p2 = p1;
        p2[37] = 99999; // edit before image
        auto r2 = eng.run_turn(p2, {imgA}, {144}, true);
        CHECK_EQ(r2.reused_tokens, 37, "case8 invalidates at exact edited text token");
        CHECK_EQ(r2.images_ingested, 1, "case8 re-ingests image after edited text");
        assert_kv_matches_uncached_ref(r2, p2, {imgA}, {144}, "case8");
        std::printf("[PASS] Case 08: modified earlier text (reused=%d)\n", r2.reused_tokens);
    }

    // Case 9: Independent conversations (zero cross-session contamination)
    {
        MockGlimmerEngine eng;
        auto convA = make_tokens(90, 100);
        convA.push_back(kGlimmerImgStartId); convA.push_back(kGlimmerPatchId); convA.push_back(kGlimmerImgEndId);
        auto tA = make_tokens(30, 500);
        convA.insert(convA.end(), tA.begin(), tA.end());
        eng.run_turn(convA, {imgA}, {144}, true);

        auto convB = make_tokens(70, 8000);
        convB.push_back(kGlimmerImgStartId); convB.push_back(kGlimmerPatchId); convB.push_back(kGlimmerImgEndId);
        auto tB = make_tokens(25, 9000);
        convB.insert(convB.end(), tB.begin(), tB.end());
        auto rB = eng.run_turn(convB, {imgB}, {144}, true);
        CHECK_EQ(rB.reused_tokens, 0, "case9 independent conversation reuses 0");
        assert_kv_matches_uncached_ref(rB, convB, {imgB}, {144}, "case9");
        std::printf("[PASS] Case 09: independent conversations (reused=%d)\n", rB.reused_tokens);
    }

    // Case 10: Request cancellation (mid-prefill invalidates; mid-decode preserves valid prefix)
    {
        MockGlimmerEngine eng;
        auto p1 = make_tokens(80, 10);
        p1.push_back(kGlimmerImgStartId); p1.push_back(kGlimmerPatchId); p1.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p1.insert(p1.end(), tail.begin(), tail.end());
        eng.run_turn(p1, {imgA}, {144}, true);

        // Cancel during prefill of follow-up
        auto p2 = p1;
        p2.push_back(555);
        auto rc = eng.run_turn(p2, {imgA}, {144}, true, {700}, /*cancel_during_prefill=*/true);
        CHECK_TRUE(rc.cancelled && eng.kv_corrupted, "case10 mid-prefill cancel marks kv_corrupted");

        // Subsequent request must recover cleanly with 0 reuse
        auto r_rec = eng.run_turn(p2, {imgA}, {144}, true, {700, 701});
        CHECK_EQ(r_rec.reused_tokens, 0, "case10 post-cancel request starts cold");
        CHECK_TRUE(!eng.kv_corrupted, "case10 kv_corrupted cleared after cold start");
        assert_kv_matches_uncached_ref(r_rec, p2, {imgA}, {144}, "case10-recover");

        // Cancel after first token emitted -> valid prompt prefix preserved
        auto p3 = p2;
        p3.push_back(700);
        p3.push_back(701);
        auto rc2 = eng.run_turn(p3, {imgA}, {144}, true, {800}, false, /*cancel_after_first_tok=*/true);
        CHECK_TRUE(rc2.cancelled && !eng.kv_corrupted, "case10 mid-decode cancel keeps valid KV");
        auto p4 = p3;
        p4.push_back(800);
        auto r4 = eng.run_turn(p4, {imgA}, {144}, true);
        CHECK_EQ(r4.reused_tokens, r_rec.total_prompt_tokens + 2, "case10 follow-up after mid-decode cancel reuses");
        assert_kv_matches_uncached_ref(r4, p4, {imgA}, {144}, "case10-after-decode-cancel");
        std::printf("[PASS] Case 10: request cancellation (prefill invalidate + decode preserve)\n");
    }

    // Case 11, 12, 13: SWA boundary, DFlash-2 enabled, DFlash-2 disabled
    {
        // Build a long multimodal conversation past SWA ring cap (3072) and draft ring cap (2080)
        MockGlimmerEngine eng_df;
        eng_df.use_dflash = true;
        auto p_long = make_tokens(200, 10);
        p_long.push_back(kGlimmerImgStartId); p_long.push_back(kGlimmerPatchId); p_long.push_back(kGlimmerImgEndId);
        auto body = make_tokens(4000, 1000);
        p_long.insert(p_long.end(), body.begin(), body.end());
        auto r1 = eng_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        // Total ~4346 -> target_swa_oldest = 4347 - 3072 = 1275, draft_kv_oldest = 4347 - 2080 = 2267
        CHECK_TRUE(eng_df.target_swa_oldest > 0 && eng_df.draft_kv_oldest > 0, "ring wrapped");

        // Case 12: DFlash-2 enabled + append-only follow-up past SWA ring -> full reuse!
        auto p_app = p_long;
        p_app.push_back(900);
        p_app.push_back(901);
        auto extra = make_tokens(40, 7000);
        p_app.insert(p_app.end(), extra.begin(), extra.end());
        auto r_app = eng_df.run_turn(p_app, {imgA}, {144}, true);
        CHECK_EQ(r_app.reused_tokens, r1.total_prompt_tokens + 1, "case12 DFlash-2 append reuses past SWA wrap");
        CHECK_EQ(r_app.images_ingested, 0, "case12 skips image");
        assert_kv_matches_uncached_ref(r_app, p_app, {imgA}, {144}, "case12");

        // Case 11: Deep rewind past target SWA ring floor -> rejected safely (reused == 0)
        auto p_deep_rewind = make_tokens(200, 10);
        p_deep_rewind.push_back(kGlimmerImgStartId); p_deep_rewind.push_back(kGlimmerPatchId); p_deep_rewind.push_back(kGlimmerImgEndId);
        auto body_short = make_tokens(2500, 1000); // matches ~2846 -> earliest_target = 2847-2048=799 < target_swa_oldest (~1315)
        body_short.push_back(88888);
        p_deep_rewind.insert(p_deep_rewind.end(), body_short.begin(), body_short.end());
        auto r_swa_rej = eng_df.run_turn(p_deep_rewind, {imgA}, {144}, true);
        CHECK_EQ(r_swa_rej.reused_tokens, 0, "case11 SWA ring eviction rejects stale rewind");
        assert_kv_matches_uncached_ref(r_swa_rej, p_deep_rewind, {imgA}, {144}, "case11");

        // Case 12 vs 13: Rewind that fits inside target SWA slack (1024) but falls below DFlash-2 ring slack (32)
        MockGlimmerEngine eng_with_df, eng_no_df;
        eng_with_df.use_dflash = true;
        eng_no_df.use_dflash = false;
        eng_with_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        eng_no_df.run_turn(p_long, {imgA}, {144}, true, {900, 901});
        // Diverge 400 tokens before end: target SWA slack (1024) allows it, DFlash-2 slack (32) rejects it
        auto p_mid_rewind = make_tokens(200, 10);
        p_mid_rewind.push_back(kGlimmerImgStartId); p_mid_rewind.push_back(kGlimmerPatchId); p_mid_rewind.push_back(kGlimmerImgEndId);
        auto body_3600 = make_tokens(3600, 1000);
        body_3600.push_back(77777);
        p_mid_rewind.insert(p_mid_rewind.end(), body_3600.begin(), body_3600.end());
        auto r_df_rej = eng_with_df.run_turn(p_mid_rewind, {imgA}, {144}, true);
        auto r_nodf_ok = eng_no_df.run_turn(p_mid_rewind, {imgA}, {144}, true);
        CHECK_EQ(r_df_rej.reused_tokens, 0, "case12 DFlash-2 rejects rewind below draft ring floor");
        CHECK_TRUE(r_nodf_ok.reused_tokens > 3900, "case13 DFlash-2 disabled allows rewind within target SWA slack");
        assert_kv_matches_uncached_ref(r_df_rej, p_mid_rewind, {imgA}, {144}, "case12-rewind");
        assert_kv_matches_uncached_ref(r_nodf_ok, p_mid_rewind, {imgA}, {144}, "case13-rewind");
        std::printf("[PASS] Case 11/12/13: SWA boundary + DFlash-2 enabled/disabled (df=%d, nodf=%d)\n",
                    r_df_rej.reused_tokens, r_nodf_ok.reused_tokens);
    }

    // Case 14: Cache disabled (cache_prompt=false)
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(100, 10);
        p.push_back(kGlimmerImgStartId); p.push_back(kGlimmerPatchId); p.push_back(kGlimmerImgEndId);
        auto tail = make_tokens(40, 500);
        p.insert(p.end(), tail.begin(), tail.end());
        eng.run_turn(p, {imgA}, {144}, true);
        auto r_nocache = eng.run_turn(p, {imgA}, {144}, /*cache_prompt=*/false);
        CHECK_EQ(r_nocache.reused_tokens, 0, "case14 cache_prompt=false reuses 0");
        CHECK_EQ(r_nocache.images_ingested, 1, "case14 cold re-ingests image");
        assert_kv_matches_uncached_ref(r_nocache, p, {imgA}, {144}, "case14");
        std::printf("[PASS] Case 14: cache disabled reference behavior\n");
    }

    // Case 15: Long-running session (500 turns, no progressive leak, >98% reuse on long turns)
    {
        MockGlimmerEngine eng;
        auto prompt = make_tokens(200, 10);
        prompt.push_back(kGlimmerImgStartId); prompt.push_back(kGlimmerPatchId); prompt.push_back(kGlimmerImgEndId);
        auto init_tail = make_tokens(100, 500);
        prompt.insert(prompt.end(), init_tail.begin(), init_tail.end());
        auto r0 = eng.run_turn(prompt, {imgA}, {144}, true, {600, 601});
        CHECK_EQ(r0.reused_tokens, 0, "case15 turn 0 cold");
        int last_reused = 0;
        int last_total = 0;
        for (int turn = 1; turn <= 500; ++turn) {
            prompt.push_back(600);
            prompt.push_back(601);
            for (int k = 0; k < 20; ++k) prompt.push_back(10000 + ((turn * 31 + k) % 40000));
            auto rt = eng.run_turn(prompt, {imgA}, {144}, true, {600, 601});
            CHECK_TRUE(rt.reused_tokens > 0, "case15 every follow-up turn reuses prefix");
            CHECK_EQ(rt.images_ingested, 0, "case15 image never re-ingested on append-only turns");
            CHECK_EQ(static_cast<int>(eng.cached_prompt.size()), rt.total_prompt_tokens + 1,
                     "case15 cached_prompt size bounded exactly to live KV extent");
            last_reused = rt.reused_tokens;
            last_total = rt.total_prompt_tokens;
        }
        const double reuse_pct = 100.0 * static_cast<double>(last_reused) / static_cast<double>(last_total);
        CHECK_TRUE(reuse_pct > 99.0, "case15 final reuse > 99%");
        assert_kv_matches_uncached_ref(
            eng.run_turn(prompt, {imgA}, {144}, true, {600, 601}), prompt, {imgA}, {144}, "case15-final");
        std::printf("[PASS] Case 15: 500-turn long-running session (final reuse=%d/%d = %.2f%%)\n",
                    last_reused, last_total, reuse_pct);
    }

    // Bonus: head-fallback mode (0 placeholders + 1 image) and partial-image clamp
    {
        MockGlimmerEngine eng;
        auto p = make_tokens(60, 10);
        auto r1 = eng.run_turn(p, {imgA}, {144}, true, {700, 701});
        auto p2 = p;
        p2.push_back(700); p2.push_back(701); p2.push_back(702);
        auto r2 = eng.run_turn(p2, {imgA}, {144}, true);
        CHECK_EQ(r2.reused_tokens, r1.total_prompt_tokens + 1, "head-fallback append reuse");
        CHECK_EQ(r2.images_ingested, 0, "head-fallback skips image");
        assert_kv_matches_uncached_ref(r2, p2, {imgA}, {144}, "head-fallback");

        // Verify clamp never splits inside an image span
        const MultimodalPlan plan = build_multimodal_plan(p, {imgA}, {144}, MockGlimmerEngine::kVocab, 0);
        CHECK_EQ(clamp_multimodal_prefix_reuse(plan, 50), 1, "mid-image clamp rounds down to image start_pos");
        CHECK_EQ(clamp_multimodal_prefix_reuse(plan, 145), 145, "exact image end_pos allowed");
        std::printf("[PASS] Bonus: head-fallback + mid-image boundary clamp\n");
    }
}

} // namespace

int main() {
    try {
        test_ids_and_helpers();
        test_matrix_15_cases();
        std::printf("[glimmer_protocol_tests] ALL 15+ MULTIMODAL PREFIX CACHE TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer_protocol_tests] %s\n", e.what());
        return 1;
    }
}
