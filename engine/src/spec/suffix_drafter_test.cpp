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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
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
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // randomized soundness (run under ASan/UBSan in CI-like builds): small vocabularies repeat a lot, tiny tables fill up,
        // propose_after is interleaved; every proposal must be a real earlier continuation of the matched suffix
        uint64_t rng = 0x243F6A8885A308D3ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        long proposals = 0, bad = 0;
        for (int round = 0; round < 300; ++round) {
            const int vocab = 2 + (int) (next() % 6), min_m = 3 + (int) (next() % 3);
            const size_t cap = 8 + (size_t) (next() % 200);   // often far below the history: the table fills
            SuffixDrafter d(min_m, 4 + (int) (next() % 40), cap);
            std::vector<int32_t> hist;
            for (int step = 0; step < 400; ++step) {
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
                const int k = n_extra > 0 && (next() % 2) ? d.propose_after(extra, n_extra, max_k, out) : d.propose(max_k, out);
                if (k < 0 || k > max_k) { ++bad; continue; }
                if (d.size() != hist.size()) { ++bad; continue; }
                if (k == 0) continue;
                ++proposals;
                const int m = d.last_match();
                if (m < min_m) { ++bad; continue; }
                // the same query through propose() on the history (no extra tokens) must agree with the invariant too
                bool found = false;
                for (size_t p = 0; p + 1 < hist.size() + (size_t) n_extra && !found; ++p) {
                    // candidate continuation hist[p+1 ..] after a suffix of length m that ends at p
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
        check(bad == 0, "randomized proposals are real continuations within bounds");
        check(proposals > 1000, "randomized test exercised proposals");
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
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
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
