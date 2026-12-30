// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        int pa_match = 0, pa_src = 0;
        const int k = d.propose_after(drafts, 2, 3, out, &pa_match, &pa_src);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(pa_match >= 4 && pa_src == 1, "propose_after match_out counts the drafts and reports source");
        check(d.last_match() == 0 && d.last_source() == 0, "propose_after preserves committed last_match/last_source");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // randomized soundness (run under ASan/UBSan in CI-like builds): small vocabularies repeat a lot, tiny tables fill up,
        // propose_after is interleaved; every proposal must be a real earlier continuation of the matched suffix
        // 134: randomized soundness under BOTH v3=false and v3=true
        for (int v3_mode = 0; v3_mode < 2; ++v3_mode) {
            uint64_t rng = 0x243F6A8885A308D3ull ^ (uint64_t) v3_mode * 0x9E3779B97F4A7C15ull;
            auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
            long proposals = 0, bad = 0;
            for (int round = 0; round < 200; ++round) {
                const int vocab = 2 + (int) (next() % 6), min_m = 3 + (int) (next() % 3);
                const size_t cap = 8 + (size_t) (next() % 200);   // often far below the history: the table fills
                SuffixDrafter d(min_m, 4 + (int) (next() % 40), cap);
                d.set_v3(v3_mode != 0);
                std::vector<int32_t> hist;
                for (int step = 0; step < 300; ++step) {
                    if (step == 150 && (next() % 4) == 0) {
                        d.reset();
                        hist.clear();
                    }
                    const int burst = 1 + (int) (next() % 3);
                    for (int b = 0; b < burst; ++b) {
                        const int32_t t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                                               : (int32_t) (next() % (uint64_t) vocab);
                        hist.push_back(t);
                        d.append(t);
                    }
                    const int max_k = 1 + (int) (next() % 8);
                    int32_t out[16] = {};
                    int32_t extra[3] = {};
                    const int n_extra = (int) (next() % 4);
                    for (int e = 0; e < n_extra; ++e) extra[e] = (int32_t) (next() % (uint64_t) vocab);
                    const bool do_after = n_extra > 0 && (next() % 2);
                    const int prev_lm = d.last_match(), prev_ls = d.last_source();
                    int pa_m = 0;
                    const int k = do_after ? d.propose_after(extra, n_extra, max_k, out, &pa_m) : d.propose(max_k, out);
                    if (do_after && (d.last_match() != prev_lm || d.last_source() != prev_ls)) { ++bad; continue; }
                    if (k < 0 || k > max_k) { ++bad; continue; }
                    if (d.size() != hist.size()) { ++bad; continue; }
                    if (k == 0) continue;
                    ++proposals;
                    const int m = do_after ? pa_m : d.last_match();
                    if (m < min_m) { ++bad; continue; }
                    bool oob = false;
                    for (int t = 0; t < k; ++t) if (out[t] < 0 || out[t] >= vocab) oob = true;
                    if (oob) { ++bad; continue; }
                    if (!do_after) d.observe(k, (int) (next() % (uint64_t) (k + 1)));
                    // the same query through propose() on the history (no extra tokens) must agree with the invariant too
                    bool found = false;
                    for (size_t p = 0; p + 1 < hist.size() + (size_t) n_extra && !found; ++p) {
                        bool match = true;
                        for (int t = 0; t < k && match; ++t) {
                            const size_t at = p + 1 + (size_t) t;
                            const int32_t v = at < hist.size() ? hist[at] : (at - hist.size() < (size_t) n_extra ? extra[at - hist.size()] : -1);
                            match = v == out[t];
                        }
                        found = match;
                    }
                    if (!found) ++bad;
                }
            }
            check(bad == 0, v3_mode ? "randomized v3 proposals are real continuations within bounds"
                                    : "randomized proposals are real continuations within bounds");
            check(proposals > 1000, v3_mode ? "randomized v3 test exercised proposals"
                                            : "randomized test exercised proposals");
        }
    }
    {   // 10. shadow_json_escape exactness
        const std::string raw = std::string("a\"b\\c\nd\re\tf") + std::string(1, '\x01') + std::string(1, '\x1f');
        const std::string esc = strata::spec::shadow_json_escape(raw);
        check(esc == "a\\\"b\\\\c\\nd\\re\\tf\\u0001\\u001f", "shadow_json_escape handles quotes, backslashes, controls");
    }
    {   // 11. Lazy zero-decode / zero-encode on prose & bare Markdown ---, split-backslash & speculative propose_after,
        //     JSON/diff shadow BPE recovery, EOF/sentinel suffix-link fallback, silence tracker, and raw tie precedence.
        // Build a deterministic byte/word toy codec whose pieces simulate real BPE boundary shifts on \n and prefixes.
        struct ToyCodec {
            std::vector<std::string> vocab;
            int decode_calls = 0;
            int encode_calls = 0;
            int32_t intern(const std::string& s) {
                for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return (int32_t) i;
                vocab.push_back(s);
                return (int32_t) vocab.size() - 1;
            }
            // Tokenizer: splits on whitespace/punctuation and merges "\n " / "\n-" / "\\n" / "\\\"" differently
            // so raw code vs JSON-escaped vs diff-prefixed produce shifted token boundaries!
            void encode_str(const std::string& s, std::vector<int32_t>& out) {
                out.clear();
                size_t i = 0;
                while (i < s.size()) {
                    if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == '"' || s[i + 1] == '\\')) {
                        out.push_back(intern(s.substr(i, 2)));
                        i += 2;
                    } else if (s[i] == '\n' && i + 1 < s.size() && (s[i + 1] == ' ' || s[i + 1] == '-' || s[i + 1] == '+')) {
                        out.push_back(intern(s.substr(i, 2)));
                        i += 2;
                    } else if ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || s[i] == '_') {
                        size_t j = i + 1;
                        while (j < s.size() && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') ||
                                                (s[j] >= '0' && s[j] <= '9') || s[j] == '_')) ++j;
                        out.push_back(intern(s.substr(i, j - i)));
                        i = j;
                    } else {
                        out.push_back(intern(s.substr(i, 1)));
                        ++i;
                    }
                }
            }
            strata::spec::ShadowCodec api() {
                strata::spec::ShadowCodec c;
                c.ctx = this;
                c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
                    auto* tc = static_cast<ToyCodec*>(ctx);
                    if (id < 0 || (size_t) id >= tc->vocab.size()) return false;
                    *d = tc->vocab[(size_t) id].data();
                    *l = tc->vocab[(size_t) id].size();
                    return true;
                };
                c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
                    auto* tc = static_cast<ToyCodec*>(ctx);
                    ++tc->decode_calls;
                    out.clear();
                    for (size_t i = 0; i < n; ++i) {
                        if (ids[i] >= 0 && (size_t) ids[i] < tc->vocab.size()) out.append(tc->vocab[(size_t) ids[i]]);
                    }
                    return true;
                };
                c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
                    auto* tc = static_cast<ToyCodec*>(ctx);
                    ++tc->encode_calls;
                    tc->encode_str(std::string(data, len), out);
                    return true;
                };
                return c;
            }
        };

        // 11a. Zero decode/encode on plain prose & bare Markdown ---\n
        {
            ToyCodec tc;
            std::vector<int32_t> prompt, reply;
            tc.encode_str("int alpha = 1;\nint beta = 2;\n", prompt);
            tc.encode_str("Here is a prose summary.\n---\nNo diff or json here.\n", reply);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            int32_t out[16];
            for (int32_t tok : reply) {
                d.append(tok);
                (void) d.propose(8, out);
            }
            check(tc.decode_calls == 0 && tc.encode_calls == 0,
                  "lazy invariant: 0 decode/encode calls on plain prose and bare Markdown ---");
        }

        // 11b. Split-backslash across adjacent tokens + speculative propose_after does NOT mutate cue state
        {
            ToyCodec tc;
            std::vector<int32_t> prompt;
            tc.encode_str("fn foo() {\n  return bar;\n}\n", prompt);
            const int32_t t_bs = tc.intern("\\");
            const int32_t t_n = tc.intern("n");
            const int32_t t_word = tc.intern("hello");
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            std::vector<int32_t> json_open;
            tc.encode_str("{\"content\": \"", json_open);
            d.append(json_open.data(), json_open.size());
            d.append(t_word);
            int32_t out[16];
            // Speculative extra ends with '\' (not committed!): must NOT leave prev_backslash=true
            const int32_t spec_bs[1] = {t_bs};
            (void) d.propose_after(spec_bs, 1, 8, out);
            check(tc.decode_calls == 0 && tc.encode_calls == 0, "propose_after('\\') alone does not trigger");
            // Next committed token is 'n': if speculative '\' leaked, this would falsely trigger!
            d.append(t_n);
            (void) d.propose(8, out);
            check(tc.decode_calls == 0 && tc.encode_calls == 0,
                  "rejected speculative '\\' in propose_after did not leak into committed prev_backslash");
            // Now commit split '\' followed by 'n' across adjacent tokens inside JSON -> MUST trigger!
            d.append(t_bs);
            d.append(t_n);
            (void) d.propose(8, out);
            check(tc.decode_calls == 1 && tc.encode_calls == 1,
                  "split '\\' + 'n' across adjacent committed tokens triggers JsonShadow once");
        }

        // 11c. JSON shadow recovery across BPE boundary shift + EOF suffix-link fallback + silence tracker
        {
            ToyCodec tc;
            const std::string code = "int compute_val(int x) {\n  int y = x + 1;\n  return y;\n}\n";
            std::vector<int32_t> prompt, esc_toks;
            tc.encode_str(code, prompt);
            tc.encode_str("{\"content\": \"" + strata::spec::shadow_json_escape(code), esc_toks);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            // Append prefix up through first "\\n" so JsonShadow triggers and matches across shifted newline token
            size_t split = 0;
            for (size_t i = 0; i < esc_toks.size(); ++i) {
                d.append(esc_toks[i]);
                if (tc.vocab[(size_t) esc_toks[i]] == "\\n") { split = i + 1; break; }
            }
            check(split >= 4 && split + 4 < esc_toks.size(), "json test split valid");
            int32_t out[16];
            const int k = d.propose(8, out);
            check(k >= 4 && d.last_source() == 3, "JsonShadow proposes continuation across escaped newline boundary");
            bool exact = (k >= 4);
            for (int i = 0; i < k && split + (size_t) i < esc_toks.size(); ++i) {
                if (out[i] != esc_toks[split + (size_t) i]) exact = false;
            }
            check(exact, "JsonShadow continuation is 100% token-exact");

            // Silence tracker: 8 consecutive 0-accept observations silence JsonShadow for 16 queries, then recover
            for (int r = 0; r < 8; ++r) {
                const int kr = d.propose(4, out);
                check(kr > 0 && d.last_source() == 3, "JsonShadow active before silence threshold");
                d.observe(kr, 0);
            }
            int silenced = 0;
            for (int r = 0; r < 16; ++r) {
                (void) d.propose(4, out);
                if (d.last_source() != 3) ++silenced;
            }
            check(silenced == 16, "silence tracker suppresses JsonShadow for exactly 16 rounds");
            const int k_rec = d.propose(4, out);
            check(k_rec > 0 && d.last_source() == 3, "JsonShadow recovers cleanly after silence window");
        }

        // 11d. Unified-diff shadow recovery (' ' and '-' prefixes + GPT-2 Ċ/Ġ cues + sentinel non-crossing)
        {
            ToyCodec tc;
            const std::string src_code = "alpha_one();\nbeta_two();\ngamma_three();\n";
            std::vector<int32_t> prompt, diff_reply;
            tc.encode_str(src_code, prompt);
            // Unified diff hunk with @@ cue, context line (' ') and deleted line ('-')
            const std::string diff_hdr = "@@ -1,3 +1,2 @@\n alpha_one();";
            std::vector<int32_t> hdr_toks, expected_del;
            tc.encode_str(diff_hdr, hdr_toks);
            tc.encode_str(" beta_two();\n", expected_del);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            d.append(hdr_toks.data(), hdr_toks.size());
            int32_t out[16];
            const int k = d.propose(8, out);
            check(k >= 3 && d.last_source() == 4, "DiffShadow triggers on @@ and proposes context-prefixed continuation");
            // Ensure no sentinel token is ever emitted
            bool no_sentinel = true;
            for (int i = 0; i < k; ++i) if (out[i] == std::numeric_limits<int32_t>::max()) no_sentinel = false;
            check(no_sentinel, "DiffShadow never crosses or emits kShadowSentinel");

            // Test GPT-2 byte-level cues (Ċ = \xC4\x8A, Ġ = \xC4\xA0) for "--- " + "+++ "
            ToyCodec tc2;
            std::vector<int32_t> p2;
            tc2.encode_str("line_a();\nline_b();\n", p2);
            SuffixDrafter d2(3, 32, 1024);
            d2.set_shadow_codec(tc2.api());
            d2.append(p2.data(), p2.size());
            d2.set_prompt_len(p2.size());
            d2.append(tc2.intern("---\xC4\xA0"));
            d2.append(tc2.intern("a.cpp\xC4\x8A"));
            d2.append(tc2.intern("+++\xC4\xA0"));
            d2.append(tc2.intern("b.cpp\xC4\x8A"));
            (void) d2.propose(4, out);
            check(tc2.decode_calls == 1 && tc2.encode_calls >= 1, "DiffShadow triggers on GPT-2 byte-level ---Ġ / +++Ġ headers");
        }

        // 11e. Raw tie precedence: when raw_match == shadow_match, raw (source 1) wins!
        {
            ToyCodec tc;
            std::vector<int32_t> prompt;
            tc.encode_str("foo bar baz qux\nfoo bar baz end\n", prompt);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            std::vector<int32_t> rep;
            tc.encode_str("\\nX foo bar baz", rep);
            d.append(rep.data(), rep.size());
            int32_t out[16];
            const int k = d.propose(4, out);
            check(k > 0 && d.last_source() == 1, "raw suffix match wins ties against shadow match");
        }

        // 11f. ShadowSam EOF suffix-link fallback: pattern occurs both mid-file (shorter suffix) and at EOF (longer suffix)
        {
            ToyCodec tc;
            // "dup_mid x y z\n" occurs earlier, and "unique_pfx dup_mid" occurs at very end of prompt (EOF!)
            const std::string src_eof = "dup_mid_a dup_mid_b dup_mid_c cont_tok\nunique_pfx dup_mid_a dup_mid_b dup_mid_c";
            std::vector<int32_t> prompt, rep;
            tc.encode_str(src_eof, prompt);
            tc.encode_str("{\"s\": \"\\nunique_pfx dup_mid_a dup_mid_b dup_mid_c", rep);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            d.append(rep.data(), rep.size());
            int32_t out[16];
            const int k = d.propose(4, out);
            // Must fall back along suffix links from EOF state (len 4, no continuation) to mid-file state (len 3 -> " cont_tok")
            check(k > 0 && d.last_match() >= 3, "ShadowSam falls back along suffix links when longest match ends at EOF");
        }

        // 11g. LaTeX math prose (\nabla, \neq, \nu, \not, \norm, \\ line breaks, H\"older, prose ": $...", stray @@,
        //      far-apart Markdown -/+ bullets) MUST NEVER trigger JsonShadow or DiffShadow (0 decode / 0 encode calls!),
        //      while a JSON completion prompt ending with '"content": "' triggers immediately on first '\n'.
        {
            ToyCodec tc;
            std::vector<int32_t> prompt, math_reply;
            tc.encode_str("Explain Legendre transforms and Fenchel duality.\nGive a Banach space counterexample.\n", prompt);
            std::string filler(320, 'x');
            tc.encode_str(
                "For convex $f$, we say \"strong duality\": $\\nabla f(x) \\neq 0$ and $\\nu \\in X^*$\\\\\n"
                "with $\\norm{x} \\not\\leq 0$, \\newline, \\\\no, and H\\\"older inequality. Mention @@ here.\n"
                "- first bullet point\n" + filler + "\n+ positive term later\n",
                math_reply);
            SuffixDrafter d(3, 32, 2048);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            int32_t out[16];
            for (int32_t tok : math_reply) {
                d.append(tok);
                (void) d.propose(8, out);
            }
            check(tc.decode_calls == 0 && tc.encode_calls == 0,
                  "LaTeX math (\\nabla, \\neq, \\nu, \\\\, H\\\"older, stray @@, spaced bullets) triggers 0 shadow builds");

            // Prompt ending with JSON string opener '"content": "' triggers JsonShadow on first '\n' even before next token.
            ToyCodec tc2;
            std::vector<int32_t> p2, r2;
            tc2.encode_str("int alpha = 1;\nint beta = 2;\nComplete JSON: {\"content\": \"", p2);
            tc2.encode_str("int alpha = 1;\\n", r2);
            SuffixDrafter d2(3, 32, 1024);
            d2.set_shadow_codec(tc2.api());
            d2.append(p2.data(), p2.size());
            d2.set_prompt_len(p2.size());
            d2.append(r2.data(), r2.size());
            (void) d2.propose(8, out);
            check(tc2.decode_calls == 1 && tc2.encode_calls == 1,
                  "JSON continuation prompt ending with '\"content\": \"' triggers JsonShadow immediately on first \\n");
        }

        // 11h. B4: Multi-turn set_prompt_len() invalidates cached prompt/shadow state, and propose_after()
        //      does NOT clobber last_source_/last_match_ or tick SilenceTracker.
        {
            ToyCodec tc;
            const std::string turn1_p = "int alpha_one = 10;\nint alpha_two = 20;\n";
            const std::string turn1_r = "{\"content\": \"int alpha_one = 10;\\nint alpha_two = 20;\\n\"}\n";
            const std::string turn2_p = "int beta_new_fn(int z) {\n  return z * 42;\n}\n";
            const std::string turn2_r = "{\"content\": \"int beta_new_fn(int z) {\\n";
            std::vector<int32_t> t1p, t1r, t2p, t2r;
            tc.encode_str(turn1_p, t1p);
            tc.encode_str(turn1_r, t1r);
            tc.encode_str(turn2_p, t2p);
            tc.encode_str(turn2_r, t2r);

            SuffixDrafter d(3, 32, 4096);
            d.set_shadow_codec(tc.api());
            d.append(t1p.data(), t1p.size());
            d.set_prompt_len(t1p.size());
            d.append(t1r.data(), t1r.size());
            int32_t out[64];
            (void) d.propose(8, out);
            check(tc.decode_calls == 1 && tc.encode_calls == 1, "B4 multi-turn: Turn 1 built JsonShadow once");

            // Turn 2 appends new prompt tokens onto the SAME slot drafter without reset(), then sets new prompt_len!
            d.append(t2p.data(), t2p.size());
            const size_t t2_plen = d.size();
            d.set_prompt_len(t2_plen);
            // Plain prose token in Turn 2 must NOT reuse Turn 1's triggered json_cue!
            d.append(tc.intern("plain_prose"));
            (void) d.propose(8, out);
            check(tc.decode_calls == 1 && tc.encode_calls == 1,
                  "B4 multi-turn: set_prompt_len resets Turn 1 cues (0 extra shadow builds on Turn 2 prose)");

            // Now Turn 2 enters JSON tool call referencing turn2_p -> MUST rebuild JsonShadow with turn2_p!
            d.append(t2r.data(), t2r.size());
            const int k2 = d.propose(16, out);
            check(tc.decode_calls == 2 && tc.encode_calls == 2,
                  "B4 multi-turn: set_prompt_len invalidated prompt_decoded/json_built for Turn 2");
            check(k2 >= 3 && d.last_source() == 3,
                  "B4 multi-turn: Turn 2 JsonShadow matches Turn 2 prompt content");

            // Silence JsonShadow (8 misses -> silenced for 16 rounds), then call propose_after() 10 times:
            // SilenceTracker must NOT tick during propose_after(), and last_source_/last_match_ must be preserved!
            for (int r = 0; r < 8; ++r) {
                const int kr = d.propose(4, out);
                check(kr > 0 && d.last_source() == 3, "B4 silence setup active");
                d.observe(kr, 0);
            }
            const int saved_m = d.last_match(), saved_s = d.last_source();
            const int32_t extra_tok[1] = {tc.intern("x")};
            for (int r = 0; r < 10; ++r) {
                int pm = -1, ps = -1;
                (void) d.propose_after(extra_tok, 1, 4, out, &pm, &ps);
                check(d.last_match() == saved_m && d.last_source() == saved_s,
                      "B4 propose_after preserves last_match and last_source");
            }
            int silenced = 0;
            for (int r = 0; r < 16; ++r) {
                (void) d.propose(4, out);
                if (d.last_source() != 3) ++silenced;
            }
            check(silenced == 16, "B4 propose_after did not burn SilenceTracker countdown");
            const int k_after = d.propose(4, out);
            check(k_after > 0 && d.last_source() == 3, "B4 JsonShadow recovers after exactly 16 propose() rounds");

            // observe() with explicit source_override attributes to that source even after another source proposed
            d.observe(4, 0, 3);
            check(d.last_source() == 3, "B4 observe source_override accepted cleanly");
        }

        // 11i. B5: GPT-2 byte-level \t (ĉ=\xC4\x89) and \r (č=\xC4\x8D) in JsonCueState and DiffCueState
        {
            ToyCodec tc;
            std::vector<int32_t> p;
            tc.encode_str("int a = 1;\nint b = 2;\n", p);
            SuffixDrafter d(3, 32, 1024);
            d.set_shadow_codec(tc.api());
            d.append(p.data(), p.size());
            d.set_prompt_len(p.size());
            // JSON framing with GPT-2 tab piece "\":\xC4\x89\"" followed by "\\n" (note no space after :, only GPT-2 ĉ!)
            d.append(tc.intern("\":\xC4\x89\""));
            d.append(tc.intern("\\n"));
            int32_t out[16];
            (void) d.propose(8, out);
            check(tc.decode_calls == 1 && tc.encode_calls == 1,
                  "B5 JsonCueState decodes GPT-2 tab (ĉ=\\xC4\\x89) in \":\\t\" framing");

            // DiffCueState with GPT-2 \r (č=\xC4\x8D) + \n (Ċ=\xC4\x8A) + '-' / '+'
            ToyCodec tc2;
            std::vector<int32_t> p2;
            tc2.encode_str("line_one();\nline_two();\n", p2);
            SuffixDrafter d2(3, 32, 1024);
            d2.set_shadow_codec(tc2.api());
            d2.append(p2.data(), p2.size());
            d2.set_prompt_len(p2.size());
            d2.append(tc2.intern("hdr\xC4\x8D\xC4\x8A-old_line\xC4\x8D\xC4\x8A+new_line\xC4\x8D\xC4\x8A"));
            (void) d2.propose(8, out);
            check(tc2.decode_calls == 1 && tc2.encode_calls >= 1,
                  "B5 DiffCueState decodes GPT-2 CRLF (čĊ=\\xC4\\x8D\\xC4\\x8A)");
        }

        // 11j. B5: propose_consensus uses v2 6-gram table6_ + cursor (survives 3-gram collisions and way eviction)
        {
            SuffixDrafter::set_v2_default(true);
            SuffixDrafter d(3, 32, 4096);
            d.set_consensus(12);
            // Two occurrences of a 6-token record key [100, 101, 102, 103, 104, 105] followed by shared template [200, 201, 202]
            const int32_t rec1[] = {100, 101, 102, 103, 104, 105, 200, 201, 202, 901};
            const int32_t rec2[] = {100, 101, 102, 103, 104, 105, 200, 201, 202, 902};
            d.append(rec1, 10);
            d.append(rec2, 10);
            // Flood the 3-gram [103, 104, 105] with 12 unrelated occurrences (evicting rec1/rec2 from 8-way table_!)
            for (int i = 0; i < 12; ++i) {
                const int32_t noise[] = {500 + i, 510 + i, 520 + i, 103, 104, 105, 700 + i, 710 + i};
                d.append(noise, 8);
            }
            // Now query with the 6-token prefix [100..105]: v2 table6_ MUST recover consensus [200, 201, 202]!
            const int32_t qry[] = {100, 101, 102, 103, 104, 105};
            d.append(qry, 6);
            int32_t out[16] = {};
            const int k = d.propose(8, out);
            check(k == 3 && out[0] == 200 && out[1] == 201 && out[2] == 202 && d.last_match() >= 6,
                  "B5 propose_consensus uses v2 6-gram table6_ despite 3-gram way eviction");
        }

        // 11k. B5: numeric_progression_draft lifts cap to 63 and preserves zero-padded IDs (ORD-000101)
        {
            const int D0 = 15, ORD = 500, DASH = 501, COMMA = 502, SP = 503;
            auto put_z = [&](std::vector<int32_t>& h, int v, int width) {
                std::string s = std::to_string(v);
                while ((int) s.size() < width) s.insert(s.begin(), '0');
                for (char c : s) h.push_back(D0 + (c - '0'));
            };
            std::vector<int32_t> h;
            for (int v = 97; v <= 101; ++v) {
                if (v > 97) { h.push_back(COMMA); h.push_back(SP); }
                h.push_back(ORD); h.push_back(DASH); put_z(h, v, 6);
            }
            SuffixDrafter d(3, 64, 4096);
            d.set_numeric(D0);
            d.append(h.data(), h.size());
            int32_t out[64] = {};
            const int k = d.propose(63, out);
            check(k == 63 && d.last_source() == 2, "B5 numeric_progression_draft proposes full 63 tokens (lifted from 16)");
            // Expected continuation: ", ORD-000102, ORD-000103, ..."
            std::vector<int32_t> expect;
            for (int v = 102; (int) expect.size() < 63; ++v) {
                expect.push_back(COMMA); expect.push_back(SP);
                expect.push_back(ORD); expect.push_back(DASH); put_z(expect, v, 6);
            }
            bool exact = (k == 63);
            for (int i = 0; i < 63 && exact; ++i) if (out[i] != expect[(size_t) i]) exact = false;
            check(exact, "B5 numeric_progression_draft preserves zero-padded IDs (ORD-000102..)");

            // Partial zero-padded ID mid-number: ", ORD-00010" -> predicts "2, ORD-000103..."
            h.push_back(COMMA); h.push_back(SP); h.push_back(ORD); h.push_back(DASH);
            h.push_back(D0 + 0); h.push_back(D0 + 0); h.push_back(D0 + 0); h.push_back(D0 + 1); h.push_back(D0 + 0);
            int32_t pout[16] = {};
            const int pk = strata::spec::numeric_progression_draft(h, D0, 12, pout);
            check(pk == 12 && pout[0] == D0 + 2 && pout[1] == COMMA && pout[2] == SP && pout[3] == ORD &&
                  pout[4] == DASH && pout[5] == D0 + 0 && pout[6] == D0 + 0 && pout[7] == D0 + 0 &&
                  pout[8] == D0 + 1 && pout[9] == D0 + 0 && pout[10] == D0 + 3,
                  "B5 numeric_progression_draft handles mid-number zero-padded IDs");
        }

        // 12. Stage 3A (opt-in v3) unit & adversarial tests
        {
            // 12a. Forward-cursor proximity re-lock (+16 bonus, nearest tie-break, true last_match, partial-accept retention)
            SuffixDrafter d(3, 32, 4096);
            d.set_v3(true);
            std::vector<int32_t> doc;
            // Anchor stretch [10..17], edit hunk gap [900..904], then local resume [100,101,102,103] -> [777,778,779]
            for (int i = 0; i < 8; ++i) doc.push_back(10 + i);
            for (int i = 0; i < 5; ++i) doc.push_back(900 + i);
            doc.insert(doc.end(), {100, 101, 102, 103, 777, 778, 779});
            // Padding > 600 tokens away so distant decoy sits outside [cursor, cursor+512]
            for (int i = 0; i < 650; ++i) doc.push_back(2000 + i);
            // Distant decoy with LONGER 6-token match [98,99,100,101,102,103] -> [888,889,890]
            doc.insert(doc.end(), {98, 99, 100, 101, 102, 103, 888, 889, 890});
            d.append(doc.data(), doc.size());
            // Establish confirmed cursor at [10..17] (8-token match)
            const int32_t anchor[] = {10, 11, 12, 13, 14, 15, 16, 17};
            d.append(anchor, 8);
            int32_t out[16] = {};
            const int k0 = d.propose(8, out);
            check(k0 >= 4 && out[0] == 900, "Stage 3A cursor establishes on anchor");
            d.observe(k0, 2);   // partial accept of 2 tokens (cooldown=0 retention)
            d.append(900); d.append(901);
            // Now emit new edited tokens ending with [98,99,100,101,102,103]: local resume [100..103] has len=4 (+16=20)
            // vs distant decoy len=6 -> Stage 3A MUST re-lock onto local [777,778,779] and report TRUE last_match==4!
            const int32_t edited[] = {98, 99, 100, 101, 102, 103};
            d.append(edited, 6);
            const int k1 = d.propose(3, out);
            check(k1 == 3 && out[0] == 777 && out[1] == 778 && out[2] == 779,
                  "Stage 3A proximity re-lock prefers [cursor, cursor+512] over distant longer decoy");
            check(d.last_match() == 4, "Stage 3A reports true match length (4), never inflated by +16 bonus");
        }
        {
            // 12b. Yield-based SilenceTracker closes 1-token boilerplate loophole when v3=true (unchanged when v3=false)
            auto run_loophole = [&](bool v3_on, int prop_k, int acc_k) -> bool {
                ToyCodec tc;
                const std::string code = "int compute_val(int x) {\n  int y = x + 1;\n  return y;\n}\n";
                std::vector<int32_t> prompt, esc_toks;
                tc.encode_str(code, prompt);
                tc.encode_str("{\"content\": \"" + strata::spec::shadow_json_escape(code), esc_toks);
                SuffixDrafter d(3, 32, 1024);
                d.set_v3(v3_on);
                d.set_shadow_codec(tc.api());
                d.append(prompt.data(), prompt.size());
                d.set_prompt_len(prompt.size());
                for (int32_t t : esc_toks) {
                    d.append(t);
                    if (tc.vocab[(size_t) t] == "\\n") break;
                }
                int32_t out[64];
                for (int r = 0; r < 8; ++r) {
                    const int k = d.propose(8, out);
                    if (k <= 0 || d.last_source() != 3) return false;
                    d.observe(prop_k, acc_k);
                }
                (void) d.propose(8, out);
                return d.last_source() != 3;   // true iff silenced after 8 rounds
            };
            check(!run_loophole(false, 63, 1), "v2 baseline: 1/63 accept does not silence (unchanged default)");
            check(run_loophole(true, 63, 1), "Stage 3A yield SilenceTracker silences 1/63 boilerplate loophole");
            check(!run_loophole(true, 2, 1), "Stage 3A yield SilenceTracker keeps 1/2 (50% yield >= 25%) active");
            check(!run_loophole(true, 63, 3), "Stage 3A yield SilenceTracker keeps 3/63 (mean 3.0 >= 2.0) active");
        }
        {
            // 12c. ShadowSam longest-continuation endpos vs rightmost EOF occurrence
            ToyCodec tc;
            // "alpha\nbeta\ngamma" appears early with long continuation AND near EOF with only 1 token left
            const std::string src = "hdr\nalpha\nbeta\ngamma c1 c2 c3 c4 c5 c6 c7 c8\nfiller\nalpha\nbeta\ngamma z";
            std::vector<int32_t> p, rep;
            tc.encode_str(src, p);
            tc.encode_str("{\"content\": \"X alpha\\nbeta\\ngamma", rep);
            SuffixDrafter d_v2(3, 32, 1024), d_v3(3, 32, 1024);
            d_v2.set_v3(false); d_v3.set_v3(true);
            d_v2.set_shadow_codec(tc.api()); d_v3.set_shadow_codec(tc.api());
            d_v2.append(p.data(), p.size()); d_v2.set_prompt_len(p.size()); d_v2.append(rep.data(), rep.size());
            d_v3.append(p.data(), p.size()); d_v3.set_prompt_len(p.size()); d_v3.append(rep.data(), rep.size());
            int32_t o2[32] = {}, o3[32] = {};
            const int k2 = d_v2.propose(16, o2);
            const int k3 = d_v3.propose(16, o3);
            check(k2 == 2 && k3 >= 10 && d_v3.last_source() == 3,
                  "Stage 3A ShadowSam longest-continuation endpos avoids truncated EOF occurrence");
        }
        {
            // 12d. Monotonic line-number stripping: positive formats + adversarial negative controls
            std::string stripped;
            check(strata::spec::shadow_strip_line_numbers("1: int a = 1;\n2: int b = 2;\n3: int c = 3;\n4: int d = 4;\n5: return a;\n", stripped) &&
                  stripped == "int a = 1;\nint b = 2;\nint c = 3;\nint d = 4;\nreturn a;\n",
                  "Stage 3A strips >=5 contiguous monotonic ':' line numbers");
            check(strata::spec::shadow_strip_line_numbers("   10\xE2\x86\x92  fn a()\n   11\xE2\x86\x92  fn b()\n   12\xE2\x86\x92  fn c()\n   13\xE2\x86\x92  fn d()\n   14\xE2\x86\x92  fn e()\n", stripped) &&
                  stripped == "  fn a()\n  fn b()\n  fn c()\n  fn d()\n  fn e()\n",
                  "Stage 3A strips '→' line numbers while preserving code indentation");
            check(!strata::spec::shadow_strip_line_numbers("1: a\n2: b\n3: c\n4: d\n", stripped),
                  "Stage 3A rejects <5 consecutive lines");
            check(!strata::spec::shadow_strip_line_numbers("  8080: 80\n  8081: 81\n  8082: 82\n  8083: 83\n  8084: 84\n  8085: 85\n", stripped),
                  "Stage 3A NEVER strips YAML port maps (8080: 80..8085: 85)");
            check(!strata::spec::shadow_strip_line_numbers("12:34\n13:34\n14:34\n15:34\n16:34\n", stripped),
                  "Stage 3A NEVER strips timestamps (12:34..16:34)");
            check(!strata::spec::shadow_strip_line_numbers("case 10: break;\ncase 11: break;\ncase 12: break;\ncase 13: break;\ncase 14: break;\n", stripped),
                  "Stage 3A NEVER strips C switch cases");
            check(!strata::spec::shadow_strip_line_numbers("1. first item\n2. second item\n3. third item\n4. fourth item\n5. fifth item\n", stripped),
                  "Stage 3A NEVER strips numbered Markdown lists");
        }
        {
            // 12e. <think> reply shadow recovers brand-new code drafted in <think> into JSON tool call
            ToyCodec tc;
            std::vector<int32_t> p, rep;
            tc.encode_str("Write helper_fn in Python.", p);
            const std::string body = "def helper_fn(x):\n  total = x + 10\n  return total\n";
            tc.encode_str("<think>\n" + body + "</think>\n{\"content\": \"def helper_fn(x):\\n  ", rep);
            SuffixDrafter d(3, 32, 2048);
            d.set_v3(true);
            d.set_shadow_codec(tc.api());
            d.append(p.data(), p.size());
            d.set_prompt_len(p.size());
            d.append(rep.data(), rep.size());
            int32_t out[32] = {};
            const int k = d.propose(16, out);
            check(k >= 4 && d.last_source() == 3,
                  "Stage 3A <think> reply shadow recovers brand-new code into JSON tool call");

            // Also verify code drafted AFTER </think> before a later JSON tool call is captured (std::max end)
            std::vector<int32_t> rep2;
            const std::string after_think = "def post_think_helper(v):\n  scaled = v * 42\n  return scaled\n";
            tc.encode_str("<think>\nQuick plan: write helper.\n</think>\nDraft:\n" + after_think +
                          "{\"content\": \"def post_think_helper(v):\\n  ", rep2);
            SuffixDrafter d2(3, 32, 2048);
            d2.set_v3(true);
            d2.set_shadow_codec(tc.api());
            d2.append(p.data(), p.size());
            d2.set_prompt_len(p.size());
            d2.append(rep2.data(), rep2.size());
            int32_t out2[32] = {};
            const int k2 = d2.propose(16, out2);
            check(k2 >= 4 && d2.last_source() == 3,
                  "Stage 3A reply shadow captures post-</think> code before later JSON tool call");
        }
        {
            // 12f. Full GPT-2 byte-level BPE piece decoding for '→' (âĨĴ = \xC3\xA2\xC4\xA8\xC4\xB4) in LineNumPieceScanner
            struct Gpt2ArrowCodec {
                std::vector<std::string> id_to_raw;
                std::vector<std::string> id_to_bpe;
                std::unordered_map<std::string, int32_t> raw_to_id;
                static std::string bpe_of(const std::string& raw) {
                    bool kept[256]{};
                    uint32_t cp_of[256]{};
                    for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
                    for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
                    for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
                    int extra = 0;
                    for (int b = 0; b < 256; ++b) if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
                    std::string s;
                    for (unsigned char c : raw) {
                        const uint32_t cp = cp_of[c];
                        if (cp < 0x80u) s.push_back((char) cp);
                        else {
                            s.push_back((char) (0xC0u | (cp >> 6)));
                            s.push_back((char) (0x80u | (cp & 0x3Fu)));
                        }
                    }
                    return s;
                }
                int32_t intern(const std::string& raw) {
                    auto it = raw_to_id.find(raw);
                    if (it != raw_to_id.end()) return it->second;
                    const int32_t id = (int32_t) id_to_raw.size();
                    id_to_raw.push_back(raw);
                    id_to_bpe.push_back(bpe_of(raw));
                    raw_to_id.emplace(raw, id);
                    return id;
                }
                void encode_str(const std::string& s, std::vector<int32_t>& out) {
                    out.clear();
                    for (size_t i = 0; i < s.size();) {
                        if (i + 3 <= s.size() && (uint8_t) s[i] == 0xE2u && (uint8_t) s[i + 1] == 0x86u && (uint8_t) s[i + 2] == 0x92u) {
                            // Split UTF-8 '→' across two GPT-2 tokens (\xC3\xA2 and \xC4\xA8\xC4\xB4) to test cross-token reassembly too
                            out.push_back(intern(s.substr(i, 1)));
                            out.push_back(intern(s.substr(i + 1, 2)));
                            i += 3;
                        } else {
                            out.push_back(intern(s.substr(i, 1)));
                            ++i;
                        }
                    }
                }
                strata::spec::ShadowCodec api() {
                    strata::spec::ShadowCodec c;
                    c.ctx = this;
                    c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
                        auto* g = static_cast<Gpt2ArrowCodec*>(ctx);
                        if (id < 0 || (size_t) id >= g->id_to_bpe.size()) return false;
                        *d = g->id_to_bpe[(size_t) id].data();
                        *l = g->id_to_bpe[(size_t) id].size();
                        return true;
                    };
                    c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
                        auto* g = static_cast<Gpt2ArrowCodec*>(ctx);
                        out.clear();
                        for (size_t i = 0; i < n; ++i) out.append(g->id_to_raw[(size_t) ids[i]]);
                        return true;
                    };
                    c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
                        static_cast<Gpt2ArrowCodec*>(ctx)->encode_str(std::string(data, len), out);
                        return true;
                    };
                    return c;
                }
            } gc;
            check(Gpt2ArrowCodec::bpe_of("\xE2\x86\x92") == "\xC3\xA2\xC4\xA8\xC4\xB4",
                  "GPT-2 bytes_to_unicode encodes UTF-8 arrow as exact âĨĴ sequence");
            const std::string prompt_arrow =
                "   1\xE2\x86\x92""def compute_alpha(x):\n"
                "   2\xE2\x86\x92""    val = x + 1\n"
                "   3\xE2\x86\x92""    out = val * 3\n"
                "   4\xE2\x86\x92""    res = out - 2\n"
                "   5\xE2\x86\x92""    return res\n";
            const std::string reply_prefix = "def compute_alpha(x):\n    val = x + 1\n    out = ";
            const std::string expect_cont  = "val * 3\n    res = out - 2\n    return res\n";
            std::vector<int32_t> p_ids, r_ids, e_ids;
            gc.encode_str(prompt_arrow, p_ids);
            gc.encode_str(reply_prefix, r_ids);
            gc.encode_str(expect_cont, e_ids);
            SuffixDrafter d(3, 64, 2048);
            d.set_v3(true);
            d.set_shadow_codec(gc.api());
            d.append(p_ids.data(), p_ids.size());
            d.set_prompt_len(p_ids.size());
            d.append(r_ids.data(), r_ids.size());
            int32_t out[64] = {};
            const int k = d.propose(32, out);
            bool exact = (k >= 16 && d.last_source() == 5);
            for (int i = 0; exact && i < std::min<int>(k, (int) e_ids.size()); ++i) {
                if (out[i] != e_ids[(size_t) i]) exact = false;
            }
            check(exact, "Stage 3A LineNumPieceScanner decodes GPT-2 âĨĴ arrow pieces and triggers line_sam");
        }
    }
    // Sparse vs dense reset parity: multi-round append -> propose -> reset matches a fresh drafter bit-for-bit,
    // across v2=true/false, sparse (<12.5%) vs dense (>=12.5%) fallback, duplicate-trigram churn, and SAM -> hash fallback.
    {
        const bool saved_v2 = SuffixDrafter::v2_default();
        const bool saved_sam = SuffixDrafter::sam_default();
        auto check_parity = [](SuffixDrafter& reused, const std::vector<int32_t>& seq, size_t cap, const char* label) {
            SuffixDrafter fresh(3, 32, cap);
            reused.append(seq.data(), seq.size());
            fresh.append(seq.data(), seq.size());
            int32_t out_r[32] = {}, out_f[32] = {};
            const int kr = reused.propose(16, out_r);
            const int kf = fresh.propose(16, out_f);
            bool same = (kr == kf && reused.last_match() == fresh.last_match() && reused.last_source() == fresh.last_source());
            for (int i = 0; same && i < kr; ++i) {
                if (out_r[i] != out_f[i]) same = false;
            }
            check(same, label);
        };

        for (bool v2_mode : {true, false}) {
            SuffixDrafter::set_sam_default(false);
            SuffixDrafter::set_v2_default(v2_mode);

            // (a) Sparse rounds (<12.5% load on 4096-token / 8192-slot tables) + stale-slot leak check
            SuffixDrafter sparse(3, 32, 4096);
            std::vector<std::vector<int32_t>> rounds;
            for (int r = 0; r < 4; ++r) {
                std::vector<int32_t> seq;
                const int32_t base = 1000 + r * 500;
                for (int i = 0; i < 200; ++i) seq.push_back(base + i);
                for (int i = 20; i < 28; ++i) seq.push_back(base + i);
                rounds.push_back(seq);
                check_parity(sparse, seq, 4096, v2_mode ? "sparse reset parity (v2=true)" : "sparse reset parity (v2=false)");
                sparse.reset();
                check(sparse.occupied_slots() == 0,
                      v2_mode ? "sparse reset leaves 0 occupied slots (v2=true)" : "sparse reset leaves 0 occupied slots (v2=false)");
                // Probing the previous round's suffix after reset must produce no stale hit
                std::vector<int32_t> probe(seq.begin() + 20, seq.begin() + 28);
                sparse.append(probe.data(), probe.size());
                int32_t out[16] = {};
                check(sparse.propose(16, out) == 0,
                      v2_mode ? "sparse reset leaks no stale slots (v2=true)" : "sparse reset leaks no stale slots (v2=false)");
                sparse.reset();
                check(sparse.occupied_slots() == 0,
                      v2_mode ? "post-probe sparse reset leaves 0 occupied slots (v2=true)" : "post-probe sparse reset leaves 0 occupied slots (v2=false)");
            }

            // (b) Dense fallback (>=12.5% load on 512-token / 1024-slot tables) then return to sparse
            SuffixDrafter dense(3, 32, 512);
            std::vector<int32_t> heavy;
            heavy.reserve(420);
            for (int i = 0; i < 400; ++i) heavy.push_back(5000 + i);
            for (int i = 50; i < 58; ++i) heavy.push_back(5000 + i);
            check_parity(dense, heavy, 512, v2_mode ? "dense round parity (v2=true)" : "dense round parity (v2=false)");
            dense.reset();
            check(dense.occupied_slots() == 0,
                  v2_mode ? "dense reset leaves 0 occupied slots (v2=true)" : "dense reset leaves 0 occupied slots (v2=false)");
            std::vector<int32_t> heavy_probe(heavy.begin() + 50, heavy.begin() + 58);
            dense.append(heavy_probe.data(), heavy_probe.size());
            int32_t out[16] = {};
            check(dense.propose(16, out) == 0,
                  v2_mode ? "dense reset leaks no stale slots (v2=true)" : "dense reset leaks no stale slots (v2=false)");
            dense.reset();
            check(dense.occupied_slots() == 0,
                  v2_mode ? "post-probe dense reset leaves 0 occupied slots (v2=true)" : "post-probe dense reset leaves 0 occupied slots (v2=false)");
            std::vector<int32_t> light;
            for (int i = 0; i < 60; ++i) light.push_back(9000 + i);
            for (int i = 10; i < 16; ++i) light.push_back(9000 + i);
            check_parity(dense, light, 512,
                         v2_mode ? "sparse round after dense reset parity (v2=true)" : "sparse round after dense reset parity (v2=false)");
            dense.reset();
            check(dense.occupied_slots() == 0,
                  v2_mode ? "sparse-after-dense reset leaves 0 occupied slots (v2=true)" : "sparse-after-dense reset leaves 0 occupied slots (v2=false)");

            // (c) Duplicate-trigram/6-gram churn (repeated updates to same slot must not leak after reset)
            std::vector<int32_t> churn;
            for (int rep = 0; rep < 32; ++rep) {
                for (int t = 0; t < 8; ++t) churn.push_back(7700 + t);
                churn.push_back(8800 + rep);
            }
            for (int t = 0; t < 6; ++t) churn.push_back(7700 + t);
            check_parity(sparse, churn, 4096, v2_mode ? "duplicate-key churn parity (v2=true)" : "duplicate-key churn parity (v2=false)");
            sparse.reset();
            check(sparse.occupied_slots() == 0,
                  v2_mode ? "churn reset leaves 0 occupied slots (v2=true)" : "churn reset leaves 0 occupied slots (v2=false)");
            std::vector<int32_t> churn_probe = {7700, 7701, 7702, 7703, 7704, 7705};
            sparse.append(churn_probe.data(), churn_probe.size());
            check(sparse.propose(16, out) == 0,
                  v2_mode ? "duplicate-key churn reset leaks no stale slots (v2=true)" : "duplicate-key churn reset leaks no stale slots (v2=false)");
            sparse.reset();
            check(sparse.occupied_slots() == 0,
                  v2_mode ? "post-churn-probe reset leaves 0 occupied slots (v2=true)" : "post-churn-probe reset leaves 0 occupied slots (v2=false)");

            // (d) Overlapping-history parity: round 2 has a longer history so any stale round-1 position falls strictly
            // inside round 2's length (catching stale table6_/table_ slots even via propose() alone).
            {
                SuffixDrafter ov(3, 32, 4096);
                std::vector<int32_t> r1;
                for (int i = 0; i < 40; ++i) r1.push_back(12000 + i);
                // Put 6-gram {100,101,102,103,104,105} ending at index 45 in round 1
                const int32_t g6[6] = {100, 101, 102, 103, 104, 105};
                r1.insert(r1.end(), g6, g6 + 6);
                r1.push_back(999);
                ov.append(r1.data(), r1.size());
                ov.reset();
                check(ov.occupied_slots() == 0,
                      v2_mode ? "overlapping round-1 reset leaves 0 occupied slots (v2=true)"
                              : "overlapping round-1 reset leaves 0 occupied slots (v2=false)");
                // Round 2 puts a 5-token suffix match {900,101,102,103,104,105} at the SAME index 45 (followed by 999),
                // then repeats {103,104,105} WAYS+1 times so table_ evicts index 45, then ends with g6.
                // A stale table6_[g6] entry pointing at 45 would match 5 tokens and propose 999 instead of fresh's 200.
                std::vector<int32_t> r2;
                for (int i = 0; i < 40; ++i) r2.push_back(15000 + i);
                const int32_t near_g6[6] = {900, 101, 102, 103, 104, 105};
                r2.insert(r2.end(), near_g6, near_g6 + 6);
                r2.push_back(999);
                for (int rep = 0; rep < SuffixDrafter::WAYS + 2; ++rep) {
                    r2.push_back(16000 + rep * 4);
                    r2.push_back(103);
                    r2.push_back(104);
                    r2.push_back(105);
                    r2.push_back(200);
                }
                r2.push_back(17000);
                r2.insert(r2.end(), g6, g6 + 6);
                SuffixDrafter fresh_ov(3, 32, 4096);
                ov.append(r2.data(), r2.size());
                fresh_ov.append(r2.data(), r2.size());
                int32_t out_o[16] = {}, out_f[16] = {};
                const int ko = ov.propose(16, out_o);
                const int kf = fresh_ov.propose(16, out_f);
                bool same = (ko == kf && ov.last_match() == fresh_ov.last_match() && ov.last_source() == fresh_ov.last_source());
                for (int j = 0; same && j < ko; ++j) if (out_o[j] != out_f[j]) same = false;
                check(same, v2_mode ? "overlapping-history propose parity (v2=true)" : "overlapping-history propose parity (v2=false)");
                ov.reset();
                check(ov.occupied_slots() == 0,
                      v2_mode ? "overlapping round-2 reset leaves 0 occupied slots (v2=true)"
                              : "overlapping round-2 reset leaves 0 occupied slots (v2=false)");
            }
        }

        // (e) SAM -> hash fallback transition populates touched lists so subsequent reset() clears all migrated slots
        SuffixDrafter::set_v2_default(true);
        SuffixDrafter::set_sam_default(true);
        {
            SuffixDrafter sam_to_hash(3, 32, 4096);
            std::vector<int32_t> seq;
            for (int i = 0; i < 180; ++i) seq.push_back(3000 + i);
            for (int i = 40; i < 48; ++i) seq.push_back(3000 + i);
            sam_to_hash.append(seq.data(), seq.size());
            sam_to_hash.set_sam_mode(false);
            check(sam_to_hash.occupied_slots() > 0, "set_sam_mode(false) populates hash table slots");
            int32_t out[16] = {};
            check(sam_to_hash.propose(16, out) > 0 && out[0] == 3048,
                  "set_sam_mode(false) rebuilds hash tables and proposes expected continuation");
            sam_to_hash.reset();
            check(sam_to_hash.occupied_slots() == 0,
                  "reset() after set_sam_mode(false) leaves 0 occupied hash table slots");
            // Longer round-2 prefix so stale migrated positions from round 1 fall strictly inside round 2's history
            std::vector<int32_t> probe;
            for (int i = 0; i < 220; ++i) probe.push_back(21000 + i);
            probe.insert(probe.end(), seq.begin() + 40, seq.begin() + 48);
            sam_to_hash.append(probe.data(), probe.size());
            check(sam_to_hash.propose(16, out) == 0,
                  "reset() after set_sam_mode(false) clears migrated hash table slots");
            sam_to_hash.reset();
            check(sam_to_hash.occupied_slots() == 0,
                  "post-probe SAM-fallback reset leaves 0 occupied hash table slots");
            SuffixDrafter::set_sam_default(false);
            check_parity(sam_to_hash, seq, 4096, "post-SAM-fallback reset round matches fresh drafter");
        }
        SuffixDrafter::set_v2_default(saved_v2);
        SuffixDrafter::set_sam_default(saved_sam);
    }
    // 13. Opt-in STRATA_SFX_RAW_GUARD=1 (Table A/B separation + miss_cooldown hysteresis) &
    //     STRATA_SPEC_MID_SPLICE=1 8-gram long-order index (default-off invariance, non-mutating propose_after).
    {
        // 13a. Default-off invariance
        {
            SuffixDrafter d;
            check(!d.raw_guard_enabled() && !d.long8_index_enabled() && d.raw_guard_cooldown() == 0,
                  "raw_guard and long8_index are default-off");
        }
        // 13b. Table A (prompt) bans noisy 3-grams while allowing >=4-grams with >=4 continuation tokens;
        //      Table B (generated) beats Table A on equal match length and allows 3-gram fast-lock (>=7 cont).
        {
            SuffixDrafter d(3, 32, 4096);
            d.set_raw_guard(true);
            // Prompt has 3-gram {10,11,12} -> {700..709} (only 3-gram match), AND 4-gram {20,21,22,23} -> {800..809}
            const std::vector<int32_t> prompt = {
                1, 10, 11, 12, 700, 701, 702, 703, 704, 705, 706, 707,
                2, 20, 21, 22, 23, 800, 801, 802, 803, 804, 805, 806, 807
            };
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            // Query prompt 3-gram {99, 10, 11, 12} -> MUST BE REJECTED under raw_guard (no prompt 3-grams)!
            const int32_t q3[] = {99, 10, 11, 12};
            d.append(q3, 4);
            int32_t out[16] = {};
            check(d.propose(8, out) == 0, "raw_guard blocks noisy prompt-only 3-gram matches");

            // Query prompt 4-gram {98, 20, 21, 22, 23} -> MUST HIT Table A (prompt 4-gram with >=4 cont)!
            const int32_t q4[] = {98, 20, 21, 22, 23};
            d.append(q4, 5);
            const int k4 = d.propose(6, out);
            check(k4 == 6 && out[0] == 800 && d.last_source() == 1 && d.last_match() == 4,
                  "raw_guard accepts prompt 4-gram match with >=4 continuation tokens");

            // Now add same 4-gram {20,21,22,23} inside Table B (generated output) -> {900..907};
            // Table B MUST beat Table A on equal match length!
            const int32_t gen_b[] = {97, 20, 21, 22, 23, 900, 901, 902, 903, 904, 905, 906, 907, 96, 20, 21, 22, 23};
            d.append(gen_b, sizeof(gen_b) / sizeof(gen_b[0]));
            const int kb = d.propose(6, out);
            check(kb == 6 && out[0] == 900 && d.last_source() == 1 && d.last_match() == 4,
                  "raw_guard Table B (generated) beats Table A (prompt) on equal match length");

            // Table B 3-gram fast-lock (>=7 continuation tokens, gen_len >= 8, miss_cooldown == 0)
            const int32_t gen3[] = {31, 32, 33, 601, 602, 603, 604, 605, 606, 607, 608, 95, 31, 32, 33};
            d.append(gen3, sizeof(gen3) / sizeof(gen3[0]));
            const int k3b = d.propose(6, out);
            check(k3b == 6 && out[0] == 601 && d.last_match() == 3,
                  "raw_guard Table B 3-gram fast-lock fires when cooldown==0 and cont>=7");

            // Miss cooldown hysteresis: 0-accept miss sets miss_cooldown=2 -> blocks 3-gram & 4-gram,
            // allows >=5-gram, and 2 tick_raw_guard_round() calls restore cooldown==0!
            d.observe(k3b, 0, 1);
            check(d.raw_guard_cooldown() == 2, "raw_guard sets miss_cooldown=2 on 0-accept raw miss");
            check(d.propose(6, out) == 0, "raw_guard suppresses Table B 3-gram during miss_cooldown");

            // propose_after() MUST NOT mutate miss_cooldown or committed last_source/last_match!
            const int32_t ext_miss[] = {94, 20, 21, 22, 23};
            int pm = -1, ps = -1;
            const int kpa = d.propose_after(ext_miss, 5, 6, out, &pm, &ps);
            check(kpa == 0 && d.raw_guard_cooldown() == 2,
                  "raw_guard suppresses 4-gram during cooldown and propose_after preserves cooldown");

            // Strong >=5-gram still passes during cooldown!
            const int32_t ext_5[] = {97, 20, 21, 22, 23};
            const int kpa5 = d.propose_after(ext_5, 5, 6, out, &pm, &ps);
            check(kpa5 == 6 && out[0] == 900 && pm == 5 && d.raw_guard_cooldown() == 2,
                  "raw_guard allows strong >=5-gram during cooldown without mutating state");

            d.tick_raw_guard_round();
            check(d.raw_guard_cooldown() == 1, "first tick_raw_guard_round decrements cooldown 2->1");
            d.tick_raw_guard_round();
            check(d.raw_guard_cooldown() == 0, "second tick_raw_guard_round restores cooldown 1->0");
            const int k_rec = d.propose(6, out);
            check(k_rec == 6 && out[0] == 601, "raw_guard Table B 3-gram recovers after cooldown expires");

            // Positive accept immediately clears cooldown
            d.observe(k_rec, 0, 1);
            check(d.raw_guard_cooldown() == 2, "cooldown re-arms on miss");
            d.observe(k_rec, 2, 1);
            check(d.raw_guard_cooldown() == 0, "raw_guard clears cooldown immediately on accept >= 1");
        }
        // 13c. Batch order (set_prompt_len BEFORE append) matches CLI order (append BEFORE set_prompt_len)
        {
            const std::vector<int32_t> p = {5, 6, 7, 8, 9, 400, 401, 402, 403, 404, 405};
            const std::vector<int32_t> r = {99, 6, 7, 8, 9};
            SuffixDrafter d_cli(3, 32, 1024), d_bat(3, 32, 1024);
            d_cli.set_raw_guard(true);
            d_bat.set_raw_guard(true);
            d_cli.append(p.data(), p.size()); d_cli.set_prompt_len(p.size()); d_cli.append(r.data(), r.size());
            d_bat.set_prompt_len(p.size()); d_bat.append(p.data(), p.size()); d_bat.append(r.data(), r.size());
            int32_t o1[8] = {}, o2[8] = {};
            const int k1 = d_cli.propose(6, o1), k2 = d_bat.propose(6, o2);
            check(k1 == 6 && k2 == 6 && o1[0] == 400 && o2[0] == 400 && d_cli.last_match() == d_bat.last_match(),
                  "raw_guard batch order matches CLI order bit-for-bit");
        }
        // 13d. 8-gram long-order index recovers 8-gram match even after flooding 3-gram and 6-gram buckets
        {
            SuffixDrafter d8(3, 32, 4096);
            d8.set_long8_index(true);
            // Put unique 8-gram {10,11,12,13,14,15,16,17} -> {501,502,503,504}
            const int32_t g8[] = {10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503, 504};
            d8.append(g8, 12);
            // Flood trailing 6-gram {12,13,14,15,16,17} WAYS+2 times so table6_ and table_ evict g8!
            for (int i = 0; i < SuffixDrafter::WAYS + 2; ++i) {
                const int32_t decoy[] = {900 + i, 910 + i, 12, 13, 14, 15, 16, 17, 700 + i, 710 + i, 720 + i, 730 + i};
                d8.append(decoy, 12);
            }
            const int32_t pfx[] = {999, 10, 11, 12, 13};
            d8.append(pfx, 5);
            const int32_t extra[] = {14, 15, 16, 17};
            int32_t out[8] = {};
            int pm = 0, ps = 0;
            const int k8 = d8.propose_after(extra, 4, 4, out, &pm, &ps);
            check(k8 == 4 && out[0] == 501 && out[3] == 504 && pm == 8 && ps == 1,
                  "long8_index recovers 8-gram propose_after match despite 3-gram & 6-gram eviction");
            check(d8.last_match() == 0 && d8.last_source() == 0,
                  "long8_index propose_after does not mutate committed state");
        }
    }
    {   // 14: PackBpeCodec::load_from_memory + inkling2 pre-tokenizer + token_type filtering + ShadowCodec
        auto gbyte = [](uint8_t b) {
            uint32_t cp = b;
            const bool kept = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
            if (!kept) {
                uint32_t ex = 0;
                for (int x = 0; x < b; ++x) {
                    const bool k = (x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE);
                    if (!k) ++ex;
                }
                cp = 256u + ex;
            }
            std::string s;
            if (cp < 0x80u) s.push_back((char) cp);
            else { s.push_back((char) (0xC0u | (cp >> 6))); s.push_back((char) (0x80u | (cp & 0x3Fu))); }
            return s;
        };
        std::vector<std::string> toks(256);
        std::vector<int32_t> types(256, 1);
        for (int b = 0; b < 256; ++b) toks[(size_t) b] = gbyte((uint8_t) b);
        const int32_t id_ctrl = (int32_t) toks.size();
        toks.push_back("<|endoftext|>"); types.push_back(3);
        const int32_t id_html = (int32_t) toks.size();
        toks.push_back("HTMLParser"); types.push_back(1);
        const int32_t id_123 = (int32_t) toks.size();
        toks.push_back("123"); types.push_back(1);
        const int32_t id_456 = (int32_t) toks.size();
        toks.push_back("456"); types.push_back(1);
        const int32_t id_user_s = (int32_t) toks.size();
        toks.push_back("user's"); types.push_back(1);
        const int32_t id_we_re = (int32_t) toks.size();
        toks.push_back("\xC4\xA0WE'RE"); types.push_back(1);
        const int32_t id_punct_nl = (int32_t) toks.size();
        toks.push_back(";//\xC4\x8A/"); types.push_back(1);

        strata::spec::PackBpeCodec c;
        std::string err;
        check(c.load_from_memory(toks, {}, "inkling2", /*ignore_merges=*/true, &types, &err), "load_from_memory inkling2");
        check(c.vocab_size() == toks.size(), "vocab_size matches in-memory tokens");

        std::vector<int32_t> ids;
        check(c.encode("HTMLParser", 10, ids) && ids.size() == 1 && ids[0] == id_html, "inkling2 HTMLParser stays single piece");
        check(c.encode("1234567", 7, ids) && ids.size() == 3 && ids[0] == id_123 && ids[1] == id_456 && ids[2] == '7',
              "inkling2 \\p{N}{1,3} splits 1234567 -> 123|456|7");
        check(c.encode("user's WE'RE", 12, ids) && ids.size() == 2 && ids[0] == id_user_s && ids[1] == id_we_re,
              "inkling2 contractions match with prefix space");
        check(c.encode(";//\n/a", 6, ids) && ids.size() == 2 && ids[0] == id_punct_nl, "inkling2 punct+CRLF/slash rule");
        check(c.encode("<|endoftext|>", 13, ids) && ids.size() > 1 && ids[0] != id_ctrl,
              "token_type != 1 excludes control token from normal encode()");
        // Verify decode returns exact UTF-8 and control literal
        std::string dec;
        const int32_t ctrl_seq[] = {id_ctrl};
        check(c.decode(ctrl_seq, 1, dec) && dec == "<|endoftext|>", "control token decodes verbatim");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}

// Deterministic GPT-2 byte-level BPE-style codec for CPU-only CI Tier A replay when no pack tokenizer is supplied.
// Preserves consecutive digit token IDs (15..24 for '0'..'9', matching Qwen4) and realistic GPT-2 piece merges
// (Ġ, Ċ, ĉ, č, ĊĠĠ, Ċ-, Ċ+, \\n, \\", Ġword) that reproduce real BPE boundary shifts.
struct EvalBpeCodec {
    std::vector<std::string> id_to_bpe;
    std::vector<std::string> id_to_raw;
    std::unordered_map<std::string, int32_t> raw_to_id;
    int64_t decode_calls = 0;
    int64_t encode_calls = 0;

    static std::string to_gpt2_piece(const std::string& raw) {
        static uint32_t cp_of[256]{};
        static bool init = false;
        if (!init) {
            bool kept[256]{};
            for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            int extra = 0;
            for (int b = 0; b < 256; ++b) {
                if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
            }
            init = true;
        }
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) {
            const uint32_t cp = cp_of[c];
            if (cp < 0x80u) {
                out.push_back((char) cp);
            } else {
                out.push_back((char) (0xC0u | (cp >> 6)));
                out.push_back((char) (0x80u | (cp & 0x3Fu)));
            }
        }
        return out;
    }

    int32_t intern(const std::string& raw) {
        auto it = raw_to_id.find(raw);
        if (it != raw_to_id.end()) return it->second;
        const int32_t id = (int32_t) id_to_raw.size();
        id_to_raw.push_back(raw);
        id_to_bpe.push_back(to_gpt2_piece(raw));
        raw_to_id.emplace(raw, id);
        return id;
    }

    EvalBpeCodec() {
        // Reserve 0..14 so digits '0'..'9' sit at 15..24 (matching Qwen4 --digit0 15).
        for (int i = 0; i < 15; ++i) intern(std::string(1, (char) ('!' + i)));
        for (char d = '0'; d <= '9'; ++d) intern(std::string(1, d));
        // Pre-intern common special tags so they are atomic tokens.
        for (const char* sp : {"<think>", "</think>", "<tool_call>", "</tool_call>"}) intern(sp);
    }

    void encode_str(const char* data, size_t len, std::vector<int32_t>& out) {
        out.clear();
        auto is_alnum = [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        auto is_alpha = [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        };
        size_t i = 0;
        while (i < len) {
            // Atomic special tags
            if (data[i] == '<') {
                static const char* kTags[] = {"<think>", "</think>", "<tool_call>", "</tool_call>"};
                bool matched = false;
                for (const char* tag : kTags) {
                    const size_t tl = std::strlen(tag);
                    if (i + tl <= len && std::memcmp(data + i, tag, tl) == 0) {
                        out.push_back(intern(std::string(tag, tl)));
                        i += tl;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            // Individual digits (matching Qwen/Llama single-digit tokenization)
            if (data[i] >= '0' && data[i] <= '9') {
                out.push_back(intern(std::string(1, data[i])));
                ++i;
                continue;
            }
            // CRLF / newline + indent / newline + diff prefix merges
            if (data[i] == '\r' && i + 1 < len && data[i + 1] == '\n') {
                out.push_back(intern("\r\n"));
                i += 2;
                continue;
            }
            if (data[i] == '\n') {
                if (i + 5 <= len && std::memcmp(data + i, "\n    ", 5) == 0) { out.push_back(intern("\n    ")); i += 5; continue; }
                if (i + 3 <= len && std::memcmp(data + i, "\n  ", 3) == 0) { out.push_back(intern("\n  ")); i += 3; continue; }
                if (i + 2 <= len && (data[i + 1] == ' ' || data[i + 1] == '-' || data[i + 1] == '+' || data[i + 1] == '\t')) {
                    out.push_back(intern(std::string(data + i, 2)));
                    i += 2;
                    continue;
                }
                out.push_back(intern("\n"));
                ++i;
                continue;
            }
            // JSON escape merges (\n, \", \\, \t, \r)
            if (data[i] == '\\' && i + 1 < len &&
                (data[i + 1] == 'n' || data[i + 1] == '"' || data[i + 1] == '\\' || data[i + 1] == 't' || data[i + 1] == 'r')) {
                out.push_back(intern(std::string(data + i, 2)));
                i += 2;
                continue;
            }
            // JSON structural punctuation merges
            if (data[i] == '"' && i + 3 <= len && data[i + 1] == ':' && (data[i + 2] == ' ' || data[i + 2] == '\t')) {
                out.push_back(intern(std::string(data + i, 3)));
                i += 3;
                continue;
            }
            // Multi-space indentation merges
            if (data[i] == ' ') {
                if (i + 4 <= len && std::memcmp(data + i, "    ", 4) == 0) { out.push_back(intern("    ")); i += 4; continue; }
                if (i + 2 <= len && data[i + 1] == ' ') { out.push_back(intern("  ")); i += 2; continue; }
                if (i + 1 < len && is_alpha((unsigned char) data[i + 1])) {
                    size_t j = i + 2;
                    while (j < len && j - i < 16 && is_alnum((unsigned char) data[j])) ++j;
                    out.push_back(intern(std::string(data + i, j - i)));
                    i = j;
                    continue;
                }
                out.push_back(intern(" "));
                ++i;
                continue;
            }
            // Identifiers / words
            if (is_alpha((unsigned char) data[i])) {
                size_t j = i + 1;
                while (j < len && j - i < 16 && is_alnum((unsigned char) data[j])) ++j;
                out.push_back(intern(std::string(data + i, j - i)));
                i = j;
                continue;
            }
            // UTF-8 multi-byte codepoint (e.g. '→' \xE2\x86\x92)
            const uint8_t b0 = (uint8_t) data[i];
            size_t clen = 1;
            if ((b0 & 0xE0u) == 0xC0u && i + 2 <= len) clen = 2;
            else if ((b0 & 0xF0u) == 0xE0u && i + 3 <= len) clen = 3;
            else if ((b0 & 0xF8u) == 0xF0u && i + 4 <= len) clen = 4;
            out.push_back(intern(std::string(data + i, clen)));
            i += clen;
        }
    }

    strata::spec::ShadowCodec api() {
        strata::spec::ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
            auto* ec = static_cast<EvalBpeCodec*>(ctx);
            if (id < 0 || (size_t) id >= ec->id_to_bpe.size()) return false;
            *d = ec->id_to_bpe[(size_t) id].data();
            *l = ec->id_to_bpe[(size_t) id].size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* ec = static_cast<EvalBpeCodec*>(ctx);
            ++ec->decode_calls;
            out.clear();
            for (size_t i = 0; i < n; ++i) {
                if (ids[i] >= 0 && (size_t) ids[i] < ec->id_to_raw.size()) out.append(ec->id_to_raw[(size_t) ids[i]]);
            }
            return true;
        };
        c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
            auto* ec = static_cast<EvalBpeCodec*>(ctx);
            ++ec->encode_calls;
            ec->encode_str(data, len, out);
            return true;
        };
        return c;
    }
};

struct CountingPackShim {
    const strata::spec::PackBpeCodec* codec = nullptr;
    int64_t decode_calls = 0;
    int64_t encode_calls = 0;
    strata::spec::ShadowCodec api() {
        strata::spec::ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
            return static_cast<CountingPackShim*>(ctx)->codec->piece(id, d, l);
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* sh = static_cast<CountingPackShim*>(ctx);
            ++sh->decode_calls;
            return sh->codec->decode(ids, n, out);
        };
        c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
            auto* sh = static_cast<CountingPackShim*>(ctx);
            ++sh->encode_calls;
            return sh->codec->encode(data, len, out);
        };
        return c;
    }
};

static int run_replay_suite(int argc, char** argv) {
    std::string suite_path;
    std::string tok_dir;
    std::string json_out;
    int K = 63;
    int digit0 = -1;
    int cons = 0;
    bool shadow_on = true;
    bool use_policy = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--suite" && i + 1 < argc) suite_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_dir = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--k" && i + 1 < argc) K = std::clamp(std::atoi(argv[++i]), 1, 63);
        else if (a == "--digit0" && i + 1 < argc) digit0 = std::atoi(argv[++i]);
        else if (a == "--cons" && i + 1 < argc) cons = std::atoi(argv[++i]);
        else if (a == "--no-shadow") shadow_on = false;
        else if (a == "--policy") use_policy = true;
        else if (a == "--v2" && i + 1 < argc) SuffixDrafter::set_v2_default(std::atoi(argv[++i]) != 0);
        else if (suite_path.empty()) suite_path = a;
    }
    if (suite_path.empty()) {
        std::fprintf(stderr, "usage: suffix_drafter_test --replay-suite SUITE_FILE [--tokenizer DIR] [--k 63] [--digit0 15] [--cons 12] [--no-shadow] [--policy] [--json-out OUT.json]\n");
        return 2;
    }
    strata::spec::PackBpeCodec pack_codec;
    if (!tok_dir.empty()) {
        std::string err;
        if (!pack_codec.load(tok_dir, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        (void) pack_codec.preload_merges();
    }
    std::ifstream in(suite_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", suite_path.c_str()); return 1; }

    struct CaseResult {
        std::string id, cat, expect_cue;
        size_t prompt_toks = 0, reply_toks = 0;
        int64_t steps = 0, props = 0, w16 = 0, w64 = 0, acc_sum = 0;
        int64_t src_props[8]{}, src_acc[8]{};
        int64_t decode_calls = 0, encode_calls = 0;
        double mean_us = 0.0, p95_us = 0.0;
    };
    std::vector<CaseResult> results;
    std::string header;
    while (std::getline(in, header)) {
        if (header.empty()) continue;
        if (!header.empty() && header.back() == '\r') header.pop_back();
        std::istringstream hs(header);
        std::string tag, id, cat, expect_cue;
        size_t plen = 0, rlen = 0;
        if (!(hs >> tag >> id >> cat >> expect_cue >> plen >> rlen) || tag != "CASE") continue;
        std::string prompt_txt(plen, '\0'), reply_txt(rlen, '\0');
        if (plen > 0) in.read(prompt_txt.data(), (std::streamsize) plen);
        if (in.peek() == '\n') in.get();
        if (rlen > 0) in.read(reply_txt.data(), (std::streamsize) rlen);
        if (in.peek() == '\n') in.get();

        EvalBpeCodec eval_codec;
        CountingPackShim pack_shim{&pack_codec, 0, 0};
        std::vector<int32_t> prompt_ids, reply_ids;
        if (pack_codec.ready()) {
            pack_codec.encode(prompt_txt.data(), prompt_txt.size(), prompt_ids);
            pack_codec.encode(reply_txt.data(), reply_txt.size(), reply_ids);
        } else {
            eval_codec.encode_str(prompt_txt.data(), prompt_txt.size(), prompt_ids);
            eval_codec.encode_str(reply_txt.data(), reply_txt.size(), reply_ids);
            eval_codec.decode_calls = 0;
            eval_codec.encode_calls = 0;
        }
        if (reply_ids.size() < 2) continue;

        SuffixDrafter d(3, 64, prompt_ids.size() + reply_ids.size() + 256);
        if (digit0 >= 0) d.set_numeric(digit0);
        if (cons > 0) d.set_consensus(cons);
        if (shadow_on) d.set_shadow_codec(pack_codec.ready() ? pack_shim.api() : eval_codec.api());
        d.append(prompt_ids.data(), prompt_ids.size());
        d.set_prompt_len(prompt_ids.size());

        // Typical RTX 5090 Qwen4-35B W64 verify ms curve for --policy mode
        strata::spec::DraftPolicy policy(K + 1);
        if (use_policy) {
            std::vector<double> ms((size_t) (K + 1), 5.0);
            for (int t = 1; t <= K + 1; ++t) ms[(size_t) (t - 1)] = 4.2 + 0.18 * (double) (t - 1);
            policy.set_fixed_costs(ms.data(), K + 1, 0);
        }

        CaseResult r;
        r.id = id; r.cat = cat; r.expect_cue = expect_cue;
        r.prompt_toks = prompt_ids.size(); r.reply_toks = reply_ids.size();
        std::vector<int32_t> prop((size_t) K);
        std::vector<double> step_us;
        step_us.reserve(reply_ids.size());
        size_t pos = 0;
        // Feed first generated token as pending anchor (exact serve/CLI loop semantics)
        d.append(reply_ids[0]);
        pos = 1;
        while (pos < reply_ids.size()) {
            const int want = (int) std::min<size_t>((size_t) K, reply_ids.size() - pos);
            const auto t0 = std::chrono::steady_clock::now();
            int k = d.propose(want, prop.data());
            const int src = d.last_source();
            const int lm = d.last_match();
            if (use_policy && k > 0) {
                const auto pk = policy.choose(4, k, lm);
                if (!pk.lookup || pk.t < 2) k = 0;
                else k = std::min(k, pk.t - 1);
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            step_us.push_back(us);
            int acc = 0;
            if (k > 0) {
                ++r.props;
                if (k + 1 >= 16) ++r.w16;
                if (k + 1 >= 64) ++r.w64;
                while (acc < k && pos + (size_t) acc < reply_ids.size() && prop[(size_t) acc] == reply_ids[pos + (size_t) acc]) ++acc;
                r.acc_sum += acc;
                if (src >= 0 && src < 8) { ++r.src_props[src]; r.src_acc[src] += acc; }
                d.observe(k, acc);
                if (use_policy) policy.observe(true, k + 1, acc, lm, 4.2 + 0.18 * (double) k);
            } else if (use_policy) {
                policy.observe(false, 4, 2, 0, 4.74);
            }
            const size_t adv = std::min<size_t>((size_t) acc + 1, reply_ids.size() - pos);
            d.append(reply_ids.data() + pos, adv);
            pos += adv;
            ++r.steps;
        }
        r.decode_calls = pack_codec.ready() ? pack_shim.decode_calls : eval_codec.decode_calls;
        r.encode_calls = pack_codec.ready() ? pack_shim.encode_calls : eval_codec.encode_calls;
        if (!step_us.empty()) {
            double sum = 0.0;
            for (double v : step_us) sum += v;
            r.mean_us = sum / (double) step_us.size();
            std::sort(step_us.begin(), step_us.end());
            r.p95_us = step_us[(size_t) (0.95 * (double) (step_us.size() - 1))];
        }
        results.push_back(r);
        const double tv = r.steps > 0 ? (double) (r.reply_toks - 1) / (double) r.steps : 0.0;
        std::printf("%-26s %-14s p=%5zu r=%4zu  tok/vf=%5.2f  w16=%4.0f%%  src[raw=%4lld num=%4lld json=%4lld diff=%4lld line=%4lld]  sh_bld=%lld/%lld  p95=%5.1fus\n",
                    r.id.c_str(), r.cat.c_str(), r.prompt_toks, r.reply_toks, tv,
                    100.0 * (double) r.w16 / (double) std::max<int64_t>(1, r.steps),
                    (long long) r.src_acc[1], (long long) r.src_acc[2], (long long) r.src_acc[3],
                    (long long) r.src_acc[4], (long long) r.src_acc[5],
                    (long long) r.decode_calls, (long long) r.encode_calls, r.p95_us);
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\"cases\":[\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            const double tv = r.steps > 0 ? (double) (r.reply_toks - 1) / (double) r.steps : 0.0;
            jf << "  {\"id\":\"" << r.id << "\",\"cat\":\"" << r.cat << "\",\"expect_cue\":\"" << r.expect_cue
               << "\",\"prompt_toks\":" << r.prompt_toks << ",\"reply_toks\":" << r.reply_toks
               << ",\"steps\":" << r.steps << ",\"tok_per_verify\":" << tv
               << ",\"w16_share\":" << (r.steps > 0 ? (double) r.w16 / (double) r.steps : 0.0)
               << ",\"w64_share\":" << (r.steps > 0 ? (double) r.w64 / (double) r.steps : 0.0)
               << ",\"acc_raw\":" << r.src_acc[1] << ",\"acc_num\":" << r.src_acc[2]
               << ",\"acc_json\":" << r.src_acc[3] << ",\"acc_diff\":" << r.src_acc[4]
               << ",\"acc_line\":" << r.src_acc[5]
               << ",\"decode_calls\":" << r.decode_calls << ",\"encode_calls\":" << r.encode_calls
               << ",\"mean_us\":" << r.mean_us << ",\"p95_us\":" << r.p95_us << "}"
               << (i + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "]}\n";
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--replay-suite") == 0) {
        return run_replay_suite(argc, argv);
    }
    if (argc >= 3 && std::strcmp(argv[1], "--bpe-encode") == 0) {
        strata::spec::PackBpeCodec codec;
        std::string err;
        if (!codec.load(argv[2], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        std::vector<int32_t> ids;
        if (!codec.encode(input.data(), input.size(), ids)) return 1;
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", (int) ids[i]);
        std::printf("\n");
        return 0;
    }
    if (argc >= 6 && std::strcmp(argv[1], "--replay-shadow") == 0) {
        strata::spec::PackBpeCodec codec;
        std::string err;
        if (!codec.load(argv[2], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const int K = std::max(1, std::atoi(argv[3]));
        const std::vector<int32_t> prompt = read_ids(argv[4]);
        const std::vector<int32_t> reply = read_ids(argv[5]);
        auto run_one = [&](bool use_shadow) {
            SuffixDrafter d(3, 64, prompt.size() + reply.size() + 1024);
            if (use_shadow) d.set_shadow_codec(codec.shadow_codec());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            std::vector<int32_t> prop((size_t) K);
            int64_t steps = 0, props = 0, acc_sum = 0, sh_props = 0, sh_acc = 0;
            size_t pos = 0;
            while (pos < reply.size()) {
                const int want = (int) std::min<size_t>((size_t) K, reply.size() - pos);
                const int k = d.propose(want, prop.data());
                const int src = d.last_source();
                int acc = 0;
                if (k > 0) {
                    ++props;
                    while (acc < k && pos + (size_t) acc < reply.size() && prop[(size_t) acc] == reply[pos + (size_t) acc]) ++acc;
                    acc_sum += acc;
                    if (src >= 3) { ++sh_props; sh_acc += acc; }
                    d.observe(k, acc);
                }
                const size_t adv = std::min<size_t>((size_t) acc + 1, reply.size() - pos);
                d.append(reply.data() + pos, adv);
                pos += adv;
                ++steps;
            }
            const double al = steps > 0 ? (double) reply.size() / (double) steps : 0.0;
            std::printf("%s: steps=%lld tok=%zu al=%.3f props=%lld acc=%lld shadow_props=%lld shadow_acc=%lld\n",
                        use_shadow ? "shadow" : "base  ", (long long) steps, reply.size(), al,
                        (long long) props, (long long) acc_sum, (long long) sh_props, (long long) sh_acc);
        };
        run_one(false);
        run_one(true);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
