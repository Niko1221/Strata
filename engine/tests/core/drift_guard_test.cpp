// tests/core/drift_guard_test.cpp - CPU unit tests for STRATA_DRIFT_GUARD:
// spec parser, GPT-2 BPE decoder, ASCII/CJK Red-Zone classifier, tool-call span guard,
// 0-probe short-circuiting, 5-gate acceptance logic, and 10,000-step L_t <= D_max invariant.
#include "strata/core/drift_guard.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_parser() {
    strata::core::DriftGuardConfig c;
    check(strata::core::DriftGuardConfig::parse_spec(nullptr, c) && !c.enabled, "null off");
    check(strata::core::DriftGuardConfig::parse_spec("off", c) && !c.enabled, "off");
    check(strata::core::DriftGuardConfig::parse_spec("0", c) && !c.enabled, "0 off");
    check(strata::core::DriftGuardConfig::parse_spec("d30", c) && c.enabled && std::fabs(c.d_max - 3.0f) < 1e-6f, "d30");
    check(strata::core::DriftGuardConfig::parse_spec("default", c) && c.enabled && std::fabs(c.d_max - 3.0f) < 1e-6f, "default");
    check(strata::core::DriftGuardConfig::parse_spec("d55", c) && c.enabled && std::fabs(c.d_max - 5.5f) < 1e-6f, "d55");
    check(strata::core::DriftGuardConfig::parse_spec("4.2", c) && c.enabled && std::fabs(c.d_max - 4.2f) < 1e-5f, "custom float");
    check(!strata::core::DriftGuardConfig::parse_spec("0.0", c), "reject 0.0");
    check(!strata::core::DriftGuardConfig::parse_spec("17.0", c), "reject > 16");
    check(!strata::core::DriftGuardConfig::parse_spec("bogus", c), "reject bogus");
}

void test_red_zone_and_bpe() {
    using strata::core::is_red_zone_token;
    using strata::core::detail::decode_gpt2_bpe_token;

    check(decode_gpt2_bpe_token("\xc4\xa0hello") == " hello", "GPT-2 BPE U+0120 -> space");
    check(decode_gpt2_bpe_token("\xc4\x8a") == "\n", "GPT-2 BPE U+010A -> newline");

    check(is_red_zone_token(""), "empty is red");
    check(is_red_zone_token("  "), "2-space indent is red");
    check(is_red_zone_token("7"), "digit is red");
    check(is_red_zone_token(" +"), "operator is red");
    check(is_red_zone_token("{"), "JSON brace is red");
    check(is_red_zone_token("\""), "JSON quote is red");
    check(is_red_zone_token(" not"), "negation keyword is red");
    check(is_red_zone_token(" return"), "control-flow keyword is red");
    check(is_red_zone_token("\xe4\xb8\x8d"), "CJK negation is red");
    check(is_red_zone_token("\xef\xbc\x95"), "fullwidth digit is red");
    check(!is_red_zone_token(" river"), "ordinary prose word is safe");
    check(!is_red_zone_token(" quickly"), "ordinary adverb is safe");
}

void test_five_gates_and_zero_probes() {
    std::vector<std::string> toks = {
        " the", " a", " quick", " fast", "7", " not", "<tool_call>", "</tool_call>", "<eos>"
    };
    std::vector<int32_t> types(toks.size(), 1);
    strata::core::DriftGuardVocab vocab;
    vocab.build(toks, types, {8});

    strata::core::DriftGuard dg;
    dg.begin(strata::core::DriftGuardConfig::preset_d30(), &vocab, true);

    // 1. Exact match + Red-Zone mismatch => ZERO probes!
    int probe_calls = 0;
    int32_t win1[4] = {0, 1, 4, 2};   // draft[0]=1 (matches y=1), draft[1]=4 ('7', red zone!) vs y=2
    int32_t out1[4] = {1, 2, 3, 0};
    int a1 = dg.accept_window(&vocab, win1, out1, 4, [&](int, int32_t, int32_t, strata::core::DriftRowProbe&) {
        ++probe_calls;
        return true;
    });
    check(a1 == 1 && probe_calls == 0 && dg.blk_redzone == 1, "Red-Zone blocks with 0 probes");

    // 2. Safe prose mismatch accepted & outv synced, capped at max_consec=2 (0 probe on 3rd!)
    probe_calls = 0;
    int32_t win2[5] = {0, 1, 3, 2, 0};   // 3 consecutive safe mismatches: (1 vs 0), (3 vs 2), (2 vs 1)
    int32_t out2[5] = {0, 2, 1, 0, 0};
    int a2 = dg.accept_window(&vocab, win2, out2, 5, [&](int, int32_t y, int32_t, strata::core::DriftRowProbe& pr) {
        ++probe_calls;
        pr.top0_id = y;
        pr.p_y = 0.55f;
        pr.p_d = 0.35f;
        pr.deficit = std::log(0.55f / 0.35f);
        pr.rank_d = 2;
        return true;
    });
    check(a2 == 2 && out2[0] == 1 && out2[1] == 3 && out2[2] == 1, "accepts 2 relaxed and syncs outv");
    check(probe_calls == 2 && dg.blk_consec == 1, "Gate 4 caps consecutive relaxed with 0 probe on 3rd");

    // 3. Tool-call span blocks all relaxation inside <tool_call>...</tool_call>
    probe_calls = 0;
    int32_t win3[3] = {0, 6, 1};
    int32_t out3[3] = {6, 2, 0};   // row 0 emits <tool_call> (exact), row 1 is inside tool call!
    int a3 = dg.accept_window(&vocab, win3, out3, 3, [&](int, int32_t, int32_t, strata::core::DriftRowProbe&) {
        ++probe_calls;
        return true;
    });
    check(a3 == 1 && probe_calls == 0 && dg.in_tool_call, "tool-call span blocks with 0 probes");
}

void test_bounded_ledger_10k() {
    std::vector<std::string> toks = {" the", " a", " big", " large"};
    std::vector<int32_t> types(4, 1);
    strata::core::DriftGuardVocab vocab;
    vocab.build(toks, types, {});

    const auto cfg = strata::core::DriftGuardConfig::preset_d30();
    strata::core::DriftGuard dg;
    dg.begin(cfg, &vocab, true);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> du(0.25f, 0.95f);

    for (int step = 0; step < 10000; ++step) {
        int32_t win[4] = {0, 1, 2, 3};
        int32_t out[4] = {2, 3, 0, 1};
        dg.accept_window(&vocab, win, out, 4, [&](int, int32_t y, int32_t, strata::core::DriftRowProbe& pr) {
            pr.top0_id = y;
            pr.p_y = 0.60f;
            pr.p_d = 0.25f;
            pr.deficit = du(rng);
            pr.rank_d = 2;
            return true;
        });
        check(dg.ledger <= cfg.d_max + 1e-5f, "ledger strictly <= D_max");
    }
    check(dg.max_ledger <= cfg.d_max + 1e-5f && dg.blk_ledger > 0, "10k adversarial bounded ledger invariant");
}

}  // namespace

int main() {
    test_parser();
    test_red_zone_and_bpe();
    test_five_gates_and_zero_probes();
    test_bounded_ledger_10k();
    std::printf("drift_guard_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
