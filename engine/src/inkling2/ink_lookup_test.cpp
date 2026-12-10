#include "ink_lookup.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    using namespace ink2;
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };

    // ---- switch parsing
    chk(lookup_parse_match(nullptr) == 0 && lookup_parse_match("") == 0 && lookup_parse_match("0") == 0, "unset, empty, 0 = off");
    chk(lookup_parse_match("1") == kLookupDefaultMatch, "1 = default match length");
    chk(lookup_parse_match("2") == 2 && lookup_parse_match("5") == 5 && lookup_parse_match("16") == 16, "2..16 = that length");
    chk(lookup_parse_match("17") == 0 && lookup_parse_match("-3") == 0 && lookup_parse_match("x") == 0 && lookup_parse_match("4x") == 0 && lookup_parse_match("99999") == 0, "out of range / text = off");
    chk(lookup_parse_max(nullptr) == kLookupDefaultMax && lookup_parse_max("") == kLookupDefaultMax, "max default");
    chk(lookup_parse_max("1") == 1 && lookup_parse_max("7") == 7 && lookup_parse_max("3") == 3, "max 1..7");
    chk(lookup_parse_max("0") == kLookupDefaultMax && lookup_parse_max("8") == kLookupDefaultMax && lookup_parse_max("q") == kLookupDefaultMax, "max out of range = default");
    {
        const LookupCfg c = lookup_cfg("3", "5");
        chk(c.on() && c.match == 3 && c.max_draft == 5, "cfg from env");
        chk(!lookup_cfg(nullptr, "5").on(), "cfg off without the match switch");
    }

    // ---- basic match: history  a b c d e f  a b c   -> last 3 tokens "a b c" occurred at 0..2, continuation d e f ...
    {
        std::vector<int32_t> h = {1, 2, 3, 4, 5, 6, 1, 2, 3};
        LookupIndex ix;
        int32_t out[8] = {};
        int k = ix.draft(h, 3, 6, out);
        chk(k == 6 && out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 1 && out[4] == 2 && out[5] == 3, "continuation of the earlier occurrence (to the end of the history)");
        k = ix.draft(h, 3, 2, out);
        chk(k == 2 && out[0] == 4 && out[1] == 5, "max_draft caps the continuation");
        chk(ix.draft(h, 4, 6, out) == 0, "a 4-gram 'f a b c' never occurred before");
    }
    // ---- most recent occurrence wins
    {
        std::vector<int32_t> h = {7, 8, 9, 100, 7, 8, 9, 200, 300, 7, 8, 9};
        LookupIndex ix;
        int32_t out[8] = {};
        const int k = ix.draft(h, 3, 3, out);
        chk(k == 3 && out[0] == 200 && out[1] == 300 && out[2] == 7, "the most recent earlier occurrence (7 8 9 -> 200 300 7), not the first");
    }
    // ---- the suffix itself is never its own match (it has no successor), too-short history, n larger than the history
    {
        std::vector<int32_t> h = {1, 2, 3, 4};
        LookupIndex ix;
        int32_t out[8] = {};
        chk(ix.draft(h, 3, 4, out) == 0, "no earlier occurrence: no draft");
        std::vector<int32_t> h2 = {5};
        chk(ix.draft(h2, 2, 4, out) == 0, "history shorter than n+1: no draft");
        std::vector<int32_t> h3;
        chk(ix.draft(h3, 2, 4, out) == 0, "empty history");
    }
    // ---- overlapping repetition (a a a a a): continuation may run into the suffix region but never past the end
    {
        std::vector<int32_t> h = {9, 9, 9, 9, 9, 9};
        LookupIndex ix;
        int32_t out[8] = {};
        const int k = ix.draft(h, 2, 7, out);
        // last 2 tokens (4,5) = 9 9; most recent earlier end position with a successor is 4 (tokens 3,4), continuation = hist[5] only
        chk(k == 1 && out[0] == 9, "periodic text: the continuation is cut at the end of the history");
    }
    // ---- incremental growth equals a rebuild from scratch (the serve loop appends tokens one at a time)
    {
        std::vector<int32_t> h;
        LookupIndex inc;
        uint32_t s = 12345u;
        int mismatches = 0, hits = 0;
        for (int step = 0; step < 4000; ++step) {
            s = s * 1664525u + 1013904223u;
            // a small alphabet makes repeats frequent
            h.push_back(static_cast<int32_t>((s >> 16) % 9u));
            int32_t a[8] = {}, b[8] = {};
            const int ka = inc.draft(h, 3, 6, a);
            LookupIndex fresh;
            const int kb = (step % 97 == 0) ? fresh.draft(h, 3, 6, b) : ka;     // rebuild only every 97th step (cost)
            if (step % 97 == 0) {
                if (ka != kb) ++mismatches;
                else for (int i = 0; i < ka; ++i) if (a[i] != b[i]) ++mismatches;
            }
            if (ka > 0) ++hits;
        }
        chk(mismatches == 0, "incremental index == fresh index");
        chk(hits > 1000, "a 9-symbol alphabet gives many 3-gram hits");
    }
    // ---- brute-force reference: the draft is the continuation of the most recent earlier occurrence
    {
        std::vector<int32_t> h;
        uint32_t s = 777u;
        int wrong = 0;
        LookupIndex ix;
        for (int step = 0; step < 1500; ++step) {
            s = s * 1103515245u + 12345u;
            h.push_back(static_cast<int32_t>((s >> 16) % 6u));
            const int n = 3;
            int32_t a[8] = {};
            const int ka = ix.draft(h, n, 5, a);
            int ref_k = 0;
            int32_t r[8] = {};
            const long sz = static_cast<long>(h.size());
            if (sz >= n + 1) {
                for (long e = sz - 2; e >= n - 1; --e) {
                    bool eq = true;
                    for (int i = 0; i < n; ++i) if (h[e - n + 1 + i] != h[sz - n + i]) { eq = false; break; }
                    if (eq) {
                        long avail = sz - 1 - e;
                        ref_k = static_cast<int>(avail < 5 ? avail : 5);
                        for (int i = 0; i < ref_k; ++i) r[i] = h[e + 1 + i];
                        break;
                    }
                }
            }
            if (ka != ref_k) ++wrong;
            else for (int i = 0; i < ka; ++i) if (a[i] != r[i]) ++wrong;
        }
        chk(wrong == 0, "matches the brute-force scan at every step");
    }
    // ---- reset / new request / shrunk history
    {
        LookupIndex ix;
        std::vector<int32_t> h = {1, 2, 3, 1, 2, 3};
        int32_t out[8] = {};
        chk(ix.draft(h, 3, 4, out) == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3 && ix.indexed_grams() > 0, "first request");   // 1 2 3 ended at 2: the continuation is hist[3..5]
        ix.reset();
        chk(ix.indexed_grams() == 0, "reset empties the index");
        std::vector<int32_t> g = {4, 4, 5, 6, 4, 4, 5};
        const int k = ix.draft(g, 3, 4, out);
        chk(k == 4 && out[0] == 6 && out[1] == 4 && out[2] == 4 && out[3] == 5, "a new request after reset sees only its own history");
        std::vector<int32_t> shrunk = {8, 8, 8, 8};
        const int k2 = ix.draft(shrunk, 3, 4, out);
        chk(k2 == 1 && out[0] == 8, "a history that shrank rebuilds (no stale n-grams of the longer one)");
    }
    // ---- governor
    {
        LookupGov g;
        chk(g.allow(), "allowed at start");
        g.feedback(0);
        chk(g.allow(), "one empty window does not pause");
        g.feedback(0);                                   // second consecutive window with no accepted draft: pause
        int paused = 0;
        for (int i = 0; i < kLookupCoolSteps + 4; ++i) if (!g.allow()) ++paused;
        chk(paused == kLookupCoolSteps, "pause lasts exactly kLookupCoolSteps steps");
        chk(g.allow(), "allowed again after the pause");
        g.feedback(0);
        g.feedback(3);                                   // an accepted draft clears the run
        g.feedback(0);
        chk(g.allow(), "an accepted draft token clears the zero run");
        g.reset();
        chk(g.zero_run == 0 && g.cool == 0, "reset");
    }
    // ---- window cost model (ink-cap numbers 1.56 / 1.76 / 2.07 at M = 5 / 8 / 12, the share 0.15 reproduces them within 0.04)
    {
        chk(std::fabs(lookup_window_cost(1) - 1.0) < 1e-12, "one row = plain step");
        chk(std::fabs(lookup_window_cost(5) - 1.56) < 0.06, "M=5 about 1.56x");
        chk(std::fabs(lookup_window_cost(8) - 1.76) < 0.06, "M=8 about 1.76x");
        chk(std::fabs(lookup_window_cost(12) - 2.07) < 0.10, "M=12 about 2.07x");
        chk(lookup_window_cost(7) > lookup_window_cost(6) && lookup_window_cost(6) > lookup_window_cost(5), "monotone in the rows");
    }
    // ---- stats line
    {
        LookupStats st;
        st.steps = 100; st.hits = 40; st.drafted = 200; st.accepted = 150; st.zero_windows = 3; st.paused = 5;
        const std::string l = st.line();
        chk(l.find("lookup windows 40 (40.0% of steps)") != std::string::npos && l.find("accepted 150 (75.0%)") != std::string::npos, "stats line");
        LookupStats z;
        chk(z.line().find("(0.0% of steps)") != std::string::npos, "stats line with no steps does not divide by zero");
    }
    if (bad) return 1;
    std::printf("ink_lookup_test: ok\n");
    return 0;
}
