// q4_draft_sim.cpp - replays the host draft sources (q4_draft.hpp) over recorded greedy outputs, without a GPU.
//   g++ -std=c++17 -O2 -I engine/include -I engine/src/q4lite engine/src/q4lite/q4_draft_sim.cpp engine/src/q4lite/q4_draft.cpp engine/src/spec/suffix_drafter.cpp -o q4_draft_sim
//   q4_draft_sim FILE --lookup M --max-t T --digit0 15 [--cost "2:6.23,3:7.02,..."] [--mtp-tok R] [--mtp-ms MS]
// FILE: two lines per prompt: the prompt ids, then the greedy output ids (comma separated).  Per prompt it prints the rounds a decoder would run when every
// round is a host window when a source proposes (otherwise an MTP round of width 3 that keeps --mtp-tok tokens on average), the tokens per round, the share of
// output tokens that came from host windows, and the tok/s the cost table predicts (cost = verify ms of a window of N rows, + --mtp-ms drafter ms a round).
#include "q4_draft.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::q4lite;

static std::vector<int> parse(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) ++p;
        if (!*p) break;
        char* e = nullptr;
        v.push_back((int) std::strtol(p, &e, 10));
        p = e;
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    LookupCfg cfg;
    double mtp_tok = 2.7, mtp_ms = 1.5;
    std::map<int, double> cost = {{2, 6.23}, {3, 7.02}, {4, 7.95}, {6, 12.6}, {8, 14.7}, {12, 19.8}, {16, 32.5}};
    int min_gain_n = 0;   // host windows narrower than this are not used
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--lookup") cfg.min_match = std::atoi(argv[++i]);
        else if (a == "--max-t") cfg.max_t = std::atoi(argv[++i]);
        else if (a == "--cons") cfg.cons_single = std::atoi(argv[++i]);
        else if (a == "--digit0") cfg.digit0 = std::atoi(argv[++i]);
        else if (a == "--mtp-tok") mtp_tok = std::atof(argv[++i]);
        else if (a == "--mtp-ms") mtp_ms = std::atof(argv[++i]);
        else if (a == "--min-n") min_gain_n = std::atoi(argv[++i]);
        else if (a == "--cost") {
            cost.clear();
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) cost[std::atoi(t.c_str())] = std::atof(t.c_str() + t.find(':') + 1);
        }
    }
    auto c_of = [&](int n) {   // linear interpolation, extrapolated with the last slope
        auto hi = cost.lower_bound(n);
        if (hi == cost.begin()) return hi->second;
        if (hi == cost.end()) { auto a = std::prev(cost.end()); auto b = std::prev(a); return a->second + (n - a->first) * (a->second - b->second) / (a->first - b->first); }
        auto lo = std::prev(hi);
        if (hi->first == n) return hi->second;
        return lo->second + (n - lo->first) * (hi->second - lo->second) / (double) (hi->first - lo->first);
    };
    FILE* f = std::fopen(argv[1], "r");
    if (!f) return 2;
    std::string l0, l1, l2;
    auto getline = [&](std::string& s) { s.clear(); int c; while ((c = std::fgetc(f)) != EOF && c != '\n') s.push_back((char) c); return c != EOF || !s.empty(); };
    int idx = 0;
    while (getline(l0) && getline(l1) && getline(l2)) {   // '#name', prompt ids, output ids
        const std::string name = l0.substr(l0.empty() ? 0 : 1);
        const std::vector<int> prompt = parse(l1), out = parse(l2);
        if (out.size() < 4) continue;
        HostDrafter hd(cfg, prompt.size() + out.size() + 64);
        std::vector<int> seq = prompt;
        seq.push_back(out[0]);
        size_t made = 1;   // out[0] is the pending token
        long rounds = 0, host_rounds = 0, host_tokens = 0, host_drafted = 0, tokens = 0, width_sum = 0;
        double ms = 0;
        long by_src[4] = {0, 0, 0, 0}, acc_src[4] = {0, 0, 0, 0}, dr_src[4] = {0, 0, 0, 0};
        double mtp_credit = 0;
        while (made < out.size()) {
            hd.sync(seq);
            int d[16], src = 0, match = 0;
            const int room = (int) std::min<size_t>(cfg.max_t, out.size() - made + 1);
            int nd = room >= 2 ? hd.propose(room - 1, d, &src, &match) : 0;
            if (nd + 1 < min_gain_n) nd = 0;
            if (nd > 0) {
                int a = 0;
                while (a < nd && made + a < out.size() && d[a] == out[made + a]) ++a;
                const int keep = a + 1;   // a accepted drafts + the target's own token
                ++rounds; ++host_rounds;
                tokens += keep; host_tokens += keep; host_drafted += nd; width_sum += nd + 1;
                by_src[src]++; acc_src[src] += a; dr_src[src] += nd;
                ms += c_of(nd + 1) + mtp_ms;
                for (int j = 0; j < keep && made < out.size(); ++j) seq.push_back(out[made++]);
            } else {
                // an MTP round: width 3, keeps mtp_tok tokens on average (the measured figure of the kind), fractional credit
                mtp_credit += mtp_tok;
                const int keep = (int) mtp_credit;
                mtp_credit -= keep;
                ++rounds; tokens += keep; width_sum += 3;
                ms += c_of(3) + mtp_ms;
                for (int j = 0; j < (keep > 0 ? keep : 1) && made < out.size(); ++j) seq.push_back(out[made++]);
            }
        }
        std::printf("%-12s out %5zu  rounds %5ld  tok/round %.2f  width %.1f  host rounds %.0f%%  host tokens %.0f%%  src[lk %ld/%ld num %ld/%ld]  predicted %.0f tok/s\n",
                    name.c_str(), out.size(), rounds, tokens / (double) std::max(1L, rounds), width_sum / (double) std::max(1L, rounds),
                    100.0 * host_rounds / std::max(1L, rounds), 100.0 * host_tokens / std::max(1L, (long) out.size()), acc_src[1], dr_src[1], acc_src[2], dr_src[2],
                    1000.0 * (out.size() - 1) / std::max(1e-9, ms));
        ++idx;
    }
    return 0;
}
