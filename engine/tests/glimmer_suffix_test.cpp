// engine/tests/glimmer_suffix_test.cpp
// Self-contained host unit tests for engine/src/glimmer/glimmer_suffix.hpp
// (128K Incremental SAM + lazy JSON/Diff/Line-number shadow views + v0.2.38
// const peek/peek_result/commit/adaptive_width/hysteresis + SplitMix64 exp-race).
// Build: clang++ -std=c++17|c++20 -O1 -g -Wall -Wextra -Werror
//        -fsanitize=address,undefined -Iengine/src/glimmer
//        engine/tests/glimmer_suffix_test.cpp -o glimmer_suffix_test

#undef NDEBUG
#include <cassert>

#include "glimmer_suffix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

// Deterministic BPE-style tokenizer with multi-byte tokens so JSON escaping and
// diff line prefixes produce genuine token-boundary shifts.
struct ToyBpe {
    std::vector<std::string> vocab;
    std::vector<std::vector<int32_t>> by_first;
    int decode_calls = 0;
    int encode_calls = 0;
    bool fail_codec = false;

    ToyBpe() {
        vocab.resize(256);
        by_first.resize(256);
        for (int b = 0; b < 256; ++b) vocab[static_cast<size_t>(b)].assign(1, static_cast<char>(b));
        const std::vector<std::string> pieces = {
            "    ", "  ", "\n    ", "\n  ", "\n\n",
            "const ", "return ", "struct ", "int32_t", "size_t", "bool ", "void ",
            "if (", "for (", "while (", " = ", " == ", " != ", " -> ", " && ",
            ");\n", " {\n", "}\n", "\": \"", "\",\"", "{\" ", "{\"", "\"}",
            "\\n", "\\t", "\\\"", "\\\\", "\\n    ", "\\n  ",
            "@@ -", " +++ ", " --- ", "\n+", "\n-", "\n ", "+    ", "-    ",
            " strata", " glimmer", " suffix", " engine", " token", " buffer", " value",
            "1\t", "2\t", "3\t", "4\t", "5\t", "6\t", "7\t", "8\t", "9\t"
        };
        for (const auto& p : pieces) vocab.push_back(p);
        for (int32_t id = 256; id < static_cast<int32_t>(vocab.size()); ++id) {
            by_first[static_cast<uint8_t>(vocab[static_cast<size_t>(id)][0])].push_back(id);
        }
        for (auto& list : by_first) {
            std::sort(list.begin(), list.end(), [&](int32_t a, int32_t b) {
                return vocab[static_cast<size_t>(a)].size() > vocab[static_cast<size_t>(b)].size();
            });
        }
    }

    std::vector<int32_t> encode(const std::string& s) const {
        std::vector<int32_t> out;
        size_t i = 0;
        while (i < s.size()) {
            const uint8_t b = static_cast<uint8_t>(s[i]);
            int32_t best = static_cast<int32_t>(b);
            size_t blen = 1;
            for (int32_t id : by_first[b]) {
                const auto& p = vocab[static_cast<size_t>(id)];
                if (p.size() <= s.size() - i && s.compare(i, p.size(), p) == 0) {
                    best = id;
                    blen = p.size();
                    break;
                }
            }
            out.push_back(best);
            i += blen;
        }
        return out;
    }

    strata::glimmer::ShadowCodec codec() {
        strata::glimmer::ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** data, size_t* len) -> bool {
            auto* self = static_cast<ToyBpe*>(ctx);
            if (self->fail_codec || id < 0 || static_cast<size_t>(id) >= self->vocab.size()) return false;
            *data = self->vocab[static_cast<size_t>(id)].data();
            *len = self->vocab[static_cast<size_t>(id)].size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* self = static_cast<ToyBpe*>(ctx);
            ++self->decode_calls;
            if (self->fail_codec) return false;
            out.clear();
            for (size_t i = 0; i < n; ++i) {
                if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= self->vocab.size()) return false;
                out.append(self->vocab[static_cast<size_t>(ids[i])]);
            }
            return true;
        };
        c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
            auto* self = static_cast<ToyBpe*>(ctx);
            ++self->encode_calls;
            if (self->fail_codec) return false;
            out = self->encode(std::string(data, len));
            return true;
        };
        return c;
    }
};

void test_exp_race_helpers() {
    const double u0 = strata::glimmer::exp_race_u(42, 7, 100);
    const double u1 = strata::glimmer::exp_race_u(42, 7, 100);
    const double u2 = strata::glimmer::exp_race_u(42, 7, 101);
    const double u3 = strata::glimmer::exp_race_u(42, 8, 100);
    assert(u0 == u1);
    assert(u0 != u2);
    assert(u0 != u3);
    assert(u0 > 0.0 && u0 < 1.0);
    assert(u2 > 0.0 && u2 < 1.0);

    float out_p = -1.0f;
    assert(strata::glimmer::exp_race_draw({}, 1, 0, &out_p) == 0);
    assert(out_p == 0.0f);

    const std::vector<std::pair<int32_t, float>> dist = {{10, 0.7f}, {20, 0.2f}, {30, 0.1f}};
    int c10 = 0, c20 = 0, c30 = 0;
    constexpr int kTrials = 20000;
    for (int i = 0; i < kTrials; ++i) {
        const int32_t tok = strata::glimmer::exp_race_draw(dist, 123456789ULL, static_cast<uint64_t>(i), &out_p);
        if (tok == 10) { ++c10; assert(out_p == 0.7f); }
        else if (tok == 20) { ++c20; assert(out_p == 0.2f); }
        else if (tok == 30) { ++c30; assert(out_p == 0.1f); }
        else assert(false);
    }
    const double p10 = static_cast<double>(c10) / kTrials;
    const double p20 = static_cast<double>(c20) / kTrials;
    const double p30 = static_cast<double>(c30) / kTrials;
    assert(std::fabs(p10 - 0.7) < 0.02);
    assert(std::fabs(p20 - 0.2) < 0.02);
    assert(std::fabs(p30 - 0.1) < 0.02);
}

void test_adaptive_width_buckets() {
    using SD = strata::glimmer::SuffixDrafter;
    assert(SD::adaptive_width(0, 64) == 0);
    assert(SD::adaptive_width(-5, 64) == 0);
    assert(SD::adaptive_width(10, 0) == 0);
    assert(SD::adaptive_width(1, 64) == 1);
    assert(SD::adaptive_width(2, 64) == 2);
    assert(SD::adaptive_width(3, 64) == 2);
    assert(SD::adaptive_width(4, 64) == 4);
    assert(SD::adaptive_width(7, 64) == 4);
    assert(SD::adaptive_width(8, 64) == 8);
    assert(SD::adaptive_width(15, 64) == 8);
    assert(SD::adaptive_width(16, 64) == 16);
    assert(SD::adaptive_width(31, 64) == 16);
    assert(SD::adaptive_width(32, 64) == 32);
    assert(SD::adaptive_width(63, 64) == 32);
    assert(SD::adaptive_width(64, 64) == 64);
    assert(SD::adaptive_width(128, 64) == 64);
    assert(SD::adaptive_width(128, 128) == 64);
    assert(SD::adaptive_width(64, 24) == 16);
    assert(SD::adaptive_width(64, 48) == 32);
}

void test_const_peek_commit_and_wide_gating() {
    using strata::glimmer::SuffixDrafter;
    using strata::glimmer::SuffixPeekResult;
    using strata::glimmer::SuffixProposal;

    SuffixDrafter sd;
    // Build a prompt containing a repeated 4-gram pattern with 45 tokens of continuation.
    std::vector<int32_t> prompt = {10, 20, 30, 40};
    for (int i = 1; i <= 45; ++i) prompt.push_back(100 + i);
    prompt.insert(prompt.end(), {1, 2, 3, 4, 10, 20, 30, 40});
    sd.reset(prompt);

    const size_t hist0 = sd.history_size();
    const int cur0 = sd.cursor_pos();
    const bool locked0 = sd.cursor_locked();
    assert(hist0 == prompt.size());
    assert(!locked0);

    const SuffixDrafter& csd = sd;
    for (int W : {1, 2, 4, 8, 16, 32}) {
        const SuffixProposal p1 = csd.peek(W);
        const SuffixProposal p2 = csd.peek(W);
        assert(sd.history_size() == hist0);
        assert(sd.cursor_pos() == cur0);
        assert(sd.cursor_locked() == locked0);
        assert(p1.width == W);
        assert(static_cast<int>(p1.ids.size()) == W);
        assert(p1.ids == p2.ids);
        if (W >= 2) {
            assert(p1.has_draft());
            assert(static_cast<bool>(p1));
            assert(p1.ids[0] == 40);
            assert(p1.match_len == 4);
            assert(p1.matched_ctx_len == 4);
            assert(p1.draft_len == W - 1);
            assert(!p1.from_cursor);
            assert(!p1.from_gen);
            for (int i = 1; i < W; ++i) assert(p1.ids[static_cast<size_t>(i)] == 100 + i);
        } else {
            assert(!p1.has_draft());
            assert(!static_cast<bool>(p1));
        }
    }

    // Wide-64 gating on peek() and peek_result() with >= 40 continuation tokens.
    const SuffixProposal p64 = csd.peek(64);
    assert(p64.has_draft());
    assert(p64.cont_len >= 40);
    assert(p64.can_wide32());
    assert(p64.can_wide64());
    assert(p64.width == 32); // 1 + cont_len = 50 -> adaptive bucket 32

    const SuffixPeekResult r64 = csd.peek_result(64);
    assert(r64.has_draft());
    assert(static_cast<bool>(r64));
    assert(r64.matched_ctx_len == 4);
    assert(r64.draft_len == p64.cont_len);
    assert(r64.can_wide32());
    assert(r64.can_wide64());
    assert(r64.width == 64); // promoted via can_wide64()
    assert(r64.draft_tokens[0] == 101);
    assert(!csd.peek(999, 8).has_draft());
    assert(!csd.peek_result(999, 64).has_draft());

    // Partial accept + commit locks cursor for O(1) follow-up.
    const SuffixProposal p8 = csd.peek(8);
    assert(p8.tentative_cursor >= 0);
    const int32_t acc4[4] = {101, 102, 103, 104};
    sd.commit(4, acc4, p8.tentative_cursor + 4);
    assert(sd.cursor_locked());
    const SuffixProposal p_next = csd.peek(8);
    assert(p_next.from_cursor);
    assert(p_next.ids[0] == 104);
    assert(p_next.ids[1] == 105);

    // Rejection unlocks cursor cleanly.
    const int32_t rej[1] = {777};
    sd.commit(1, rej, -1);
    assert(!sd.cursor_locked());
    assert(sd.cursor_pos() == -1);

    // Re-lock and verify reset_cursor() preserves history while clearing lock.
    const SuffixProposal p_relock = csd.peek(8);
    (void)p_relock;
    const size_t sz_before = sd.history_size();
    sd.reset_cursor();
    assert(sd.history_size() == sz_before);
    assert(!sd.cursor_locked());

    // Non-matching tail returns no draft.
    const int32_t miss[4] = {900, 901, 902, 903};
    sd.commit(4, miss, -1);
    assert(!csd.peek(16).has_draft());
    assert(!csd.peek_result(64).has_draft());
}

void test_hysteresis_and_table_b_3gram() {
    using strata::glimmer::SuffixDrafter;
    using strata::glimmer::SuffixPeekResult;
    using strata::glimmer::SuffixProposal;

    SuffixDrafter sd;
    // Prompt has 4-gram [10,20,30,40] and 5-gram [50,60,70,80,90], each with 16 tokens continuation.
    std::vector<int32_t> prompt = {10, 20, 30, 40};
    for (int i = 0; i < 16; ++i) prompt.push_back(200 + i);
    prompt.insert(prompt.end(), {50, 60, 70, 80, 90});
    for (int i = 0; i < 16; ++i) prompt.push_back(300 + i);
    sd.reset(prompt, 999);

    // Enter miss cooldown (2 rounds).
    assert(sd.miss_cooldown() == 0);
    sd.note_suffix_outcome(0);
    assert(sd.miss_cooldown() == 2);

    // Exact 4-gram must be suppressed during cooldown.
    const int32_t g4[4] = {10, 20, 30, 40};
    sd.commit(4, g4, -1);
    assert(!sd.peek(16).has_draft());
    assert(!sd.peek_result(16).has_draft());

    // Tick down to 1: 4-gram still suppressed, >=5-gram passes.
    sd.tick_dflash_round();
    assert(sd.miss_cooldown() == 1);
    assert(!sd.peek(16).has_draft());

    const int32_t g5[5] = {50, 60, 70, 80, 90};
    sd.commit(5, g5, -1);
    const SuffixProposal p5 = sd.peek(16);
    assert(p5.has_draft());
    assert(p5.matched_ctx_len >= 5);
    assert(p5.ids[1] == 300);

    // Acceptance clears cooldown immediately.
    sd.note_suffix_outcome(3);
    assert(sd.miss_cooldown() == 0);

    // Tick floors at 0.
    sd.tick_dflash_round();
    assert(sd.miss_cooldown() == 0);

    // Table B (generated output) 3-gram fast-lock when no 4-gram matches and cooldown == 0.
    std::vector<int32_t> empty_p = {1, 2, 3, 4};
    sd.reset(empty_p, 700);
    const int32_t gen_seq[] = {
        701, 702, 703,
        801, 802, 803, 804, 805, 806, 807, 808,
        999,
        701, 702, 703
    };
    sd.commit(static_cast<int>(sizeof(gen_seq) / sizeof(gen_seq[0])), gen_seq, -1);
    const SuffixPeekResult g3_res = sd.peek_result(16);
    assert(g3_res.has_draft());
    assert(g3_res.from_gen);
    assert(g3_res.matched_ctx_len == 3);
    assert(g3_res.draft_tokens[0] == 801);

    // Cooldown suppresses Table B 3-gram fast-lock.
    sd.note_suffix_outcome(0);
    assert(!sd.peek_result(16).has_draft());
}

void test_table_b_priority_over_prompt() {
    using strata::glimmer::SuffixDrafter;
    using strata::glimmer::SuffixProposal;

    SuffixDrafter sd;
    // Same 4-gram [1,2,3,4] appears in prompt (followed by 500..) and in generated output (followed by 600..).
    std::vector<int32_t> prompt = {91, 1, 2, 3, 4};
    for (int i = 0; i < 20; ++i) prompt.push_back(500 + i);
    sd.reset(prompt, 92);

    std::vector<int32_t> gen = {93, 1, 2, 3, 4};
    for (int i = 0; i < 12; ++i) gen.push_back(600 + i);
    gen.insert(gen.end(), {94, 1, 2, 3, 4});
    sd.commit(static_cast<int>(gen.size()), gen.data(), -1);

    const SuffixProposal p = sd.peek(16);
    assert(p.has_draft());
    assert(p.from_gen);
    assert(p.ids[1] == 600);
}

void test_sam_long_blocks_and_cursor() {
    strata::glimmer::SuffixDrafter sd;
    std::vector<int32_t> prompt;
    for (int i = 0; i < 120; ++i) prompt.push_back(1000 + i);
    // Start reply matching prompt[10..13].
    sd.reset(prompt, 1013);
    std::vector<int32_t> out;
    assert(!sd.try_draft(1013, 16, out)); // only 1 token in reply context (< 4)

    // Append tokens 1010..1013 so suffix is [1010, 1011, 1012, 1013].
    const int32_t lead[4] = {1010, 1011, 1012, 1013};
    sd.append_tokens(lead, 4, false, 0);

    // W=16
    assert(sd.try_draft(1013, 16, out));
    assert(out.size() == 16);
    for (int i = 0; i < 16; ++i) assert(out[static_cast<size_t>(i)] == 1013 + i);
    assert(sd.last_source() == strata::glimmer::SuffixDrafter::kSourceRawSam);
    assert(sd.last_match() >= 4);

    // W=32
    assert(sd.try_draft(1013, 32, out));
    assert(out.size() == 32);
    for (int i = 0; i < 32; ++i) assert(out[static_cast<size_t>(i)] == 1013 + i);

    // W=64
    assert(sd.try_draft(1013, 64, out));
    assert(out.size() == 64);
    for (int i = 0; i < 64; ++i) assert(out[static_cast<size_t>(i)] == 1013 + i);

    // Verify cursor lock continuation on next block.
    std::vector<int32_t> step;
    for (int i = 1; i <= 32; ++i) step.push_back(1013 + i); // 31 accepted + 1 bonus
    sd.append_tokens(step.data(), static_cast<int>(step.size()), true, 31);
    assert(sd.try_draft(1045, 32, out));
    assert(out.size() == 32);
    for (int i = 0; i < 32; ++i) assert(out[static_cast<size_t>(i)] == 1045 + i);
    assert(sd.last_source() == strata::glimmer::SuffixDrafter::kSourceCursor);
}

void test_long_span_code_edit_sam() {
    ToyBpe bpe;
    strata::glimmer::SuffixDrafter sd;
    // Build a >2000-token code prompt where an early function is copied verbatim at the end.
    std::string target_fn =
        "struct RingState {\n"
        "    size_t head = 0;\n"
        "    size_t tail = 0;\n"
        "    bool push(int32_t value) {\n"
        "        const size_t next = head + 1;\n"
        "        if (next == tail) return false;\n"
        "        head = next;\n"
        "        return value != 0;\n"
        "    }\n"
        "};\n";
    std::string filler;
    for (int i = 0; i < 60; ++i) {
        filler += "const int32_t item_" + std::to_string(i) + " = " + std::to_string(i * 3) + ";\n";
    }
    const auto prompt = bpe.encode(target_fn + filler);
    const auto reply = bpe.encode(target_fn);
    assert(prompt.size() > 1000);
    assert(reply.size() > 40);

    sd.reset(prompt, reply[0]);
    sd.commit(4, reply.data() + 1, -1);

    const auto pr = sd.peek_result(64);
    assert(pr.has_draft());
    assert(pr.matched_ctx_len >= 5);
    assert(pr.draft_len >= 20);
    assert(pr.can_wide32());
    for (int i = 0; i < pr.draft_len && 5 + i < static_cast<int>(reply.size()); ++i) {
        assert(pr.draft_tokens[static_cast<size_t>(i)] == reply[static_cast<size_t>(5 + i)]);
    }
}

void test_boilerplate_no_eviction() {
    strata::glimmer::SuffixDrafter sd;
    std::vector<int32_t> prompt;
    // Unique target block starting with common 4-gram [1, 2, 3, 4].
    prompt.push_back(9999);
    for (int t : {1, 2, 3, 4}) prompt.push_back(t);
    for (int i = 0; i < 40; ++i) prompt.push_back(5000 + i);
    // Repeat the exact same 4-gram [1, 2, 3, 4] 20 more times after it (would evict bounded hash buckets).
    for (int r = 0; r < 20; ++r) {
        for (int t : {1, 2, 3, 4}) prompt.push_back(t);
        prompt.push_back(2000 + r);
        prompt.push_back(3000 + r);
    }
    sd.reset(prompt, 9999);
    const int32_t lead[4] = {1, 2, 3, 4};
    sd.append_tokens(lead, 4, false, 0);

    std::vector<int32_t> out;
    assert(sd.try_draft(4, 32, out));
    assert(out.size() == 32);
    assert(out[0] == 4);
    for (int i = 1; i < 32; ++i) assert(out[static_cast<size_t>(i)] == 5000 + (i - 1));
    assert(sd.last_match() >= 5);

    const auto pr = sd.peek_result(32);
    assert(pr.has_draft());
    assert(pr.matched_ctx_len >= 5);
    assert(pr.draft_tokens[0] == 5000);
}

void test_prose_zero_shadow_overhead() {
    ToyBpe bpe;
    strata::glimmer::SuffixDrafter sd;
    sd.set_shadow_codec(bpe.codec());
    const auto prompt = bpe.encode("Explain how speculative verification checks a candidate tree.");
    const auto reply = bpe.encode("Each node attends only to its ancestors and verifies in parallel.");
    sd.reset(prompt, reply[0]);
    std::vector<int32_t> out;
    for (size_t i = 0; i + 1 < reply.size(); ++i) {
        (void)sd.try_draft(reply[i], 16, out);
        sd.append_tokens(&reply[i + 1], 1, false, 0);
    }
    assert(bpe.decode_calls == 0);
    assert(bpe.encode_calls == 0);
}

void test_json_shadow_view() {
    ToyBpe bpe;
    strata::glimmer::SuffixDrafter sd;
    sd.set_shadow_codec(bpe.codec());
    const std::string body =
        "const int32_t alpha = 42;\n"
        "const int32_t beta = alpha + 1;\n"
        "if (beta == 43) {\n"
        "    return beta;\n"
        "}\n"
        "return 0;\n";
    const std::string prompt_txt = "Source:\n" + body + "\nEmit write_file JSON.\n";
    const std::string reply_txt =
        "{\"content\":\"" + strata::glimmer::detail::json_escape_body(body) + "\"}";

    const auto prompt = bpe.encode(prompt_txt);
    const auto reply = bpe.encode(reply_txt);
    sd.reset(prompt, reply[0]);
    std::vector<int32_t> out;
    int json_hits = 0;
    int ge_15 = 0;
    for (size_t i = 0; i + 1 < reply.size(); ++i) {
        if (sd.try_draft(reply[i], 16, out)) {
            assert(out.size() == 16);
            assert(out[0] == reply[i]);
            int acc = 0;
            while (acc < 15 && i + 1 + static_cast<size_t>(acc) < reply.size() &&
                   out[1 + static_cast<size_t>(acc)] == reply[i + 1 + static_cast<size_t>(acc)]) {
                ++acc;
            }
            if (sd.last_source() == strata::glimmer::SuffixDrafter::kSourceJsonShadow ||
                sd.last_source() == strata::glimmer::SuffixDrafter::kSourceCursor) {
                ++json_hits;
                if (acc >= 15) ++ge_15;
            }
        }
        sd.append_tokens(&reply[i + 1], 1, false, 0);
    }
    assert(json_hits > 0);
    assert(ge_15 > 0);
}

void test_diff_shadow_view() {
    ToyBpe bpe;
    strata::glimmer::SuffixDrafter sd;
    sd.set_shadow_codec(bpe.codec());
    const std::string body =
        "void helper(int32_t x) {\n"
        "    const int32_t y = x + 1;\n"
        "    const int32_t z = y + 2;\n"
        "    if (z != 0) {\n"
        "        return;\n"
        "    }\n"
        "}\n";
    const std::string prompt_txt = "File:\n" + body + "\nEmit unified diff.\n";
    const std::string reply_txt =
        "--- a/foo.cpp\n+++ b/foo.cpp\n@@ -1,7 +1,7 @@\n" +
        strata::glimmer::detail::prefix_all_lines(body, ' ');

    const auto prompt = bpe.encode(prompt_txt);
    const auto reply = bpe.encode(reply_txt);
    sd.reset(prompt, reply[0]);
    std::vector<int32_t> out;
    int diff_hits = 0;
    for (size_t i = 0; i + 1 < reply.size(); ++i) {
        if (sd.try_draft(reply[i], 16, out)) {
            assert(out.size() == 16);
            if (sd.last_source() == strata::glimmer::SuffixDrafter::kSourceDiffShadow) {
                ++diff_hits;
            }
        }
        sd.append_tokens(&reply[i + 1], 1, false, 0);
    }
    assert(diff_hits > 0);
}

void test_line_number_strip_shadow() {
    // Reject timestamps and zero-padded numbers.
    std::string stripped;
    assert(!strata::glimmer::detail::strip_line_numbers("12:34 foo\n12:35 bar\n12:36 baz\n12:37 qux\n12:38 end\n", stripped));
    assert(!strata::glimmer::detail::strip_line_numbers("01: foo\n02: bar\n03: baz\n04: qux\n05: end\n", stripped));

    ToyBpe bpe;
    strata::glimmer::SuffixDrafter sd;
    sd.set_shadow_codec(bpe.codec());
    const std::string clean_body =
        "const int32_t a = 1;\n"
        "const int32_t b = 2;\n"
        "const int32_t c = 3;\n"
        "const int32_t d = 4;\n"
        "const int32_t e = 5;\n"
        "const int32_t f = 6;\n";
    const std::string numbered =
        "1\tconst int32_t a = 1;\n"
        "2\tconst int32_t b = 2;\n"
        "3\tconst int32_t c = 3;\n"
        "4\tconst int32_t d = 4;\n"
        "5\tconst int32_t e = 5;\n"
        "6\tconst int32_t f = 6;\n";
    const auto prompt = bpe.encode(numbered);
    const auto reply = bpe.encode(clean_body);
    sd.reset(prompt, reply[0]);
    std::vector<int32_t> out;
    int line_hits = 0;
    for (size_t i = 0; i + 1 < reply.size(); ++i) {
        if (sd.try_draft(reply[i], 16, out)) {
            assert(out.size() == 16);
            if (sd.last_source() == strata::glimmer::SuffixDrafter::kSourceLineShadow) {
                ++line_hits;
            }
        }
        sd.append_tokens(&reply[i + 1], 1, false, 0);
    }
    assert(line_hits > 0);
}

void test_boundaries_and_failure_safety() {
    strata::glimmer::SuffixDrafter sd;
    std::vector<int32_t> out = {1, 2, 3};
    assert(!sd.try_draft(0, 0, out));
    assert(out.empty());
    assert(!sd.try_draft(0, -5, out));
    assert(out.empty());

    // Empty reset.
    sd.reset({});
    assert(sd.history_size() == 0);
    assert(!sd.peek(16).has_draft());
    assert(!sd.peek_result(16).has_draft());

    sd.reset({}, 7);
    assert(!sd.try_draft(7, 16, out));
    assert(!sd.try_draft(99, 16, out)); // anchor mismatch

    // Cap saturation check.
    sd.set_max_tokens(32);
    std::vector<int32_t> big(100);
    for (int i = 0; i < 100; ++i) big[static_cast<size_t>(i)] = i;
    sd.reset(big, 100);
    assert(sd.history_size() == 32);
    sd.append_tokens(big.data(), 10, false, 0);
    assert(sd.history_size() == 32);

    // Failing codec must not crash or corrupt state.
    ToyBpe bpe;
    bpe.fail_codec = true;
    sd.set_max_tokens(1024);
    sd.set_shadow_codec(bpe.codec());
    const std::string ptxt = "const int32_t x = 1;\n";
    sd.reset(bpe.encode(ptxt), '{');
    const auto r = bpe.encode("{\"a\":\"\\n\"}");
    for (int32_t t : r) {
        sd.append_tokens(&t, 1, false, 0);
        (void)sd.try_draft(t, 16, out);
    }

    // Block size 1.
    const std::vector<int32_t> p = {1, 2, 3, 4, 5};
    sd.reset(p, 6);
    assert(sd.try_draft(6, 1, out));
    assert(out.size() == 1 && out[0] == 6);
    const auto p1 = sd.peek(1);
    assert(p1.width == 1 && p1.ids.size() == 1 && p1.ids[0] == 6);
}

} // namespace

int main() {
    test_exp_race_helpers();
    test_adaptive_width_buckets();
    test_const_peek_commit_and_wide_gating();
    test_hysteresis_and_table_b_3gram();
    test_table_b_priority_over_prompt();
    test_sam_long_blocks_and_cursor();
    test_long_span_code_edit_sam();
    test_boilerplate_no_eviction();
    test_prose_zero_shadow_overhead();
    test_json_shadow_view();
    test_diff_shadow_view();
    test_line_number_strip_shadow();
    test_boundaries_and_failure_safety();
    std::printf("glimmer_suffix_test: ALL PASSED\n");
    return 0;
}
