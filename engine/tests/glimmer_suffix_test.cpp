// engine/tests/glimmer_suffix_test.cpp
// Self-contained host unit tests for engine/src/glimmer/glimmer_suffix.hpp
// (128K Incremental SAM + lazy JSON/Diff/Line-number shadow views + SplitMix64 exp-race).
// Build: clang++ -std=c++17|c++20 -Wall -Wextra -Werror -fsanitize=address,undefined
//        -I engine/src/glimmer engine/tests/glimmer_suffix_test.cpp -o glimmer_suffix_test

#include "glimmer_suffix.hpp"

#include <algorithm>
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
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
        for (int b = 0; b < 256; ++b) vocab[b].assign(1, static_cast<char>(b));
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
            by_first[static_cast<uint8_t>(vocab[id][0])].push_back(id);
        }
        for (auto& list : by_first) {
            std::sort(list.begin(), list.end(), [&](int32_t a, int32_t b) {
                return vocab[a].size() > vocab[b].size();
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
                const auto& p = vocab[id];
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
    assert(u0 == u1);
    assert(u0 != u2);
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

    // M=16
    assert(sd.try_draft(1013, 16, out));
    assert(out.size() == 16);
    for (int i = 0; i < 16; ++i) assert(out[static_cast<size_t>(i)] == 1013 + i);
    assert(sd.last_source() == strata::glimmer::SuffixDrafter::kSourceRawSam);
    assert(sd.last_match() >= 4);

    // M=32 (must NOT cap at 28!)
    assert(sd.try_draft(1013, 32, out));
    assert(out.size() == 32);
    for (int i = 0; i < 32; ++i) assert(out[static_cast<size_t>(i)] == 1013 + i);

    // M=64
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

void test_boilerplate_no_eviction() {
    strata::glimmer::SuffixDrafter sd;
    std::vector<int32_t> prompt;
    // Unique target block starting with common 4-gram [1, 2, 3, 4].
    prompt.push_back(9999);
    for (int t : {1, 2, 3, 4}) prompt.push_back(t);
    for (int i = 0; i < 40; ++i) prompt.push_back(5000 + i);
    // Repeat the exact same 4-gram [1, 2, 3, 4] 20 more times after it (would evict kMaxOcc=8 hash).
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
}

} // namespace

int main() {
    test_exp_race_helpers();
    test_sam_long_blocks_and_cursor();
    test_boilerplate_no_eviction();
    test_prose_zero_shadow_overhead();
    test_json_shadow_view();
    test_diff_shadow_view();
    test_line_number_strip_shadow();
    test_boundaries_and_failure_safety();
    std::printf("glimmer_suffix_test: ALL PASSED\n");
    return 0;
}
