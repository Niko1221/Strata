// src/spec/dflash2_vocab_band_test.cpp - pure-CPU unit tests for dynamic restricted DFlash2 vocab band
// and per-stream mid-vocab fallback state machine.
// Adapted from GPTware TensorFold (Copyright 2026 GPTware / TensorFold contributors, Apache-2.0).

#include "strata/spec/dflash2_vocab_band.hpp"

#include <cstdio>
#include <cstdint>

namespace {

int g_fail = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_fail;
    }
}

using strata::spec::Df2MidVocabState;
using strata::spec::Df2VocabBand;

void test_band_geometry_and_mapping() {
    const Df2VocabBand b = Df2VocabBand::from_env_str(248320, false, nullptr);
    check(b.active(), "default Qwen4 band is active when no static vocab file");
    check(b.prefix == 131072, "default prefix is 131072");
    check(b.tail_start == 248044, "default tail_start is 248044");
    check(b.tail_len() == 276, "special tail holds 276 tokens [248044, 248320)");
    check(b.scored_rows() == 131348, "scored_rows == 131072 + 276 == 131348");

    // Prefix mapping
    check(b.map_index(0) == 0, "map_index(0) == 0");
    check(b.map_index(131071) == 131071, "map_index(131071) == 131071");
    // Tail mapping preserves special/added tokens (<think>, tool calls, FIM, EOS)
    check(b.map_index(131072) == 248044, "map_index(131072) == 248044 (tail start)");
    check(b.map_index(131347) == 248319, "map_index(131347) == 248319 (last vocab token)");

    // Membership checks
    check(b.is_scored(0) && b.is_scored(131071), "prefix endpoints scored");
    check(!b.is_scored(131072) && !b.is_scored(248043), "mid-vocab endpoints not scored");
    check(b.is_scored(248044) && b.is_scored(248319), "special tail endpoints scored");
    check(!b.is_scored(-1) && !b.is_scored(248320), "OOB tokens not scored");

    check(!b.is_mid_vocab(131071), "131071 is not mid-vocab");
    check(b.is_mid_vocab(131072), "131072 is first mid-vocab token");
    check(b.is_mid_vocab(200000), "200000 is mid-vocab");
    check(b.is_mid_vocab(248043), "248043 is last mid-vocab token");
    check(!b.is_mid_vocab(248044), "248044 special tail is not mid-vocab");
}

void test_env_parsing_and_gates() {
    // Kill switch =0
    const Df2VocabBand off = Df2VocabBand::from_env_str(248320, false, "0");
    check(!off.active() && off.scored_rows() == 248320, "STRATA_DF2_VOCAB=0 disables band");
    check(off.map_index(200000) == 200000, "inactive band map_index is identity");
    check(!off.is_mid_vocab(200000), "inactive band never flags mid-vocab");

    // Static vocab file present -> band stays inactive
    const Df2VocabBand st = Df2VocabBand::from_env_str(248320, true, nullptr);
    check(!st.active(), "static vocab file disables dynamic band");

    // Non-Qwen4 vocab size -> band stays inactive
    const Df2VocabBand other = Df2VocabBand::from_env_str(151936, false, nullptr);
    check(!other.active() && other.scored_rows() == 151936, "non-Qwen4 vocab keeps full vocab");

    // Custom valid prefix
    const Df2VocabBand custom = Df2VocabBand::from_env_str(248320, false, " 98304 ");
    check(custom.active() && custom.prefix == 98304 && custom.tail_len() == 276 && custom.scored_rows() == 98580,
          "custom STRATA_DF2_VOCAB=98304 parsed cleanly");

    // Out-of-range / invalid strings safely fall back to default 131072
    const Df2VocabBand tiny = Df2VocabBand::from_env_str(248320, false, "100");
    check(tiny.active() && tiny.prefix == 131072, "too-small prefix falls back to 131072");
    const Df2VocabBand huge = Df2VocabBand::from_env_str(248320, false, "248044");
    check(huge.active() && huge.prefix == 131072, "prefix >= tail_start falls back to 131072");
    const Df2VocabBand junk = Df2VocabBand::from_env_str(248320, false, "abc");
    check(junk.active() && junk.prefix == 131072, "unparsable env falls back to 131072");
    const Df2VocabBand neg = Df2VocabBand::from_env_str(248320, false, "-10");
    check(neg.active() && neg.prefix == 131072, "negative env falls back to 131072");
}

void test_midvocab_fallback_state_machine() {
    const Df2VocabBand b = Df2VocabBand::from_env_str(248320, false, nullptr);
    Df2MidVocabState st{};
    check(st.midvocab == 0 && !st.use_full_vocab(b), "initial state uses restricted band");

    // Normal prefix & special-tail tokens keep midvocab at 0
    check(!st.observe_token(42, b) && st.midvocab == 0, "prefix token keeps midvocab=0");
    check(!st.observe_token(248044, b) && st.midvocab == 0, "special tail token keeps midvocab=0");

    // Mid-vocab hit bumps +2 -> full vocab active
    check(st.observe_token(150000, b) && st.midvocab == 2, "first mid-vocab hit -> midvocab=2 (full)");
    // Consecutive hits cap at 8 (+2 each: 2 -> 4 -> 6 -> 8 -> 8)
    check(st.observe_token(180000, b) && st.midvocab == 4, "second hit -> 4");
    check(st.observe_token(190000, b) && st.midvocab == 6, "third hit -> 6");
    check(st.observe_token(200000, b) && st.midvocab == 8, "fourth hit -> 8 (cap)");
    check(st.observe_token(210000, b) && st.midvocab == 8, "fifth hit stays capped at 8");

    // Clean rounds decay by 1 until reaching 0
    for (int expected = 7; expected >= 1; --expected) {
        const bool full = st.observe_token(100, b);
        check(full && st.midvocab == (uint8_t) expected, "clean round decays midvocab by 1 while staying full");
    }
    check(!st.observe_token(100, b) && st.midvocab == 0, "final clean round returns to restricted band");
    check(!st.observe_token(100, b) && st.midvocab == 0, "midvocab does not underflow below 0");

    // Span observation
    const int32_t span_hit[4] = {10, 20, 140000, 30};
    const int32_t span_clean[3] = {10, 20, 248050};
    check(st.observe_span(span_hit, 4, b) && st.midvocab == 2, "span with mid-vocab token bumps +2");
    check(st.observe_span(span_clean, 3, b) && st.midvocab == 1, "clean span decays by 1");
    check(!st.observe_span(span_clean, 3, b) && st.midvocab == 0, "second clean span returns to band");

    // Reset clears counter
    st.observe_token(160000, b);
    check(st.midvocab == 2, "hit before reset");
    st.reset();
    check(st.midvocab == 0 && !st.use_full_vocab(b), "reset clears midvocab state");

    // Inactive band always uses full vocab
    const Df2VocabBand off = Df2VocabBand::from_env_str(248320, false, "0");
    check(st.observe_token(42, off) && st.use_full_vocab(off), "inactive band always reports full vocab");
}

}  // namespace

int main() {
    std::printf("dflash2_vocab_band_test\n");
    test_band_geometry_and_mapping();
    test_env_parsing_and_gates();
    test_midvocab_fallback_state_machine();
    std::printf("%s\n", g_fail == 0 ? "dflash2_vocab_band_test: ok" : "dflash2_vocab_band_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
