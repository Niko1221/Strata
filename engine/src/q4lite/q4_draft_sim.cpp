// q4_draft_sim.cpp - replays the host draft sources (q4_draft.hpp + ShadowSam + DraftPolicy) over recorded greedy outputs, without a GPU.
//   g++ -std=c++20 -O2 -I engine/include -I engine/src/q4lite engine/src/q4lite/q4_draft_sim.cpp engine/src/q4lite/q4_draft.cpp \
//       engine/src/spec/suffix_drafter.cpp engine/src/spec/pack_bpe_codec.cpp engine/src/spec/draft_policy.cpp -o q4_draft_sim
//   q4_draft_sim FILE --lookup M --max-t T --digit0 15 [--tokenizer PACK_OR_TOK_DIR] [--policy] [--lookup-sizes "16,32,48,64"]
//                [--cost "2:6.23,3:7.02,..."] [--mtp-tok R] [--mtp-ms MS] [--min-n N] [--v2 0|1]
// FILE: three lines per prompt: '#name', prompt ids, greedy output ids (comma or space separated).
#include "q4_draft.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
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
    std::map<int, double> cost = {{2, 6.23}, {3, 7.02}, {4, 7.95}, {6, 12.6}, {8, 14.7}, {12, 19.8}, {16, 32.5}, {32, 48.0}, {64, 72.0}};
    int min_gain_n = 0;   // host windows narrower than this are not used
    std::string tok_dir;
    bool use_policy = false;
    std::string lookup_sizes;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--lookup" && i + 1 < argc) cfg.min_match = std::atoi(argv[++i]);
        else if (a == "--max-t" && i + 1 < argc) cfg.max_t = std::clamp(std::atoi(argv[++i]), 2, 64);
        else if (a == "--cons" && i + 1 < argc) cfg.cons_single = std::atoi(argv[++i]);
        else if (a == "--digit0" && i + 1 < argc) cfg.digit0 = std::atoi(argv[++i]);
        else if (a == "--mtp-tok" && i + 1 < argc) mtp_tok = std::atof(argv[++i]);
        else if (a == "--mtp-ms" && i + 1 < argc) mtp_ms = std::atof(argv[++i]);
        else if (a == "--min-n" && i + 1 < argc) min_gain_n = std::atoi(argv[++i]);
        else if (a == "--tokenizer" && i + 1 < argc) tok_dir = argv[++i];
        else if (a == "--policy") use_policy = true;
        else if (a == "--lookup-sizes" && i + 1 < argc) lookup_sizes = argv[++i];
        else if (a == "--v2" && i + 1 < argc) strata::spec::SuffixDrafter::set_v2_default(std::atoi(argv[++i]) != 0);
        else if (a == "--v3" && i + 1 < argc) strata::spec::SuffixDrafter::set_v3_default(std::atoi(argv[++i]) != 0);
        else if (a == "--cost" && i + 1 < argc) {
            cost.clear();
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) {
                const size_t colon = t.find(':');
                if (colon != std::string::npos) cost[std::atoi(t.c_str())] = std::atof(t.c_str() + colon + 1);
            }
        }
    }
    strata::spec::PackBpeCodec codec;
    if (!tok_dir.empty()) {
        std::string bpe_err;
        if (!codec.load(tok_dir, bpe_err)) {
            std::fprintf(stderr, "q4_draft_sim: %s\n", bpe_err.c_str());
            return 2;
        }
        (void) codec.preload_merges();
    }
    auto c_of = [&](int n) {   // linear interpolation, extrapolated with the last slope
        auto hi = cost.lower_bound(n);
        if (hi == cost.begin()) return hi->second;
        if (hi == cost.end()) {
            if (cost.size() < 2) return cost.begin()->second;
            auto a = std::prev(cost.end());
            auto b = std::prev(a);
            return a->second + (n - a->first) * (a->second - b->second) / (a->first - b->first);
        }
        auto lo = std::prev(hi);
        if (hi->first == n) return hi->second;
        return lo->second + (n - lo->first) * (hi->second - lo->second) / (double) (hi->first - lo->first);
    };
    uint64_t size_mask_lo = 0, size_mask_hi = 0;
    if (!lookup_sizes.empty()) {
        std::stringstream ss(lookup_sizes);
        std::string item;
        for (int t = 1; t <= 8; ++t) size_mask_lo |= (1ull << t);
        while (std::getline(ss, item, ',')) {
            const int t = std::atoi(item.c_str());
            if (t >= 1 && t < 64) size_mask_lo |= (1ull << t);
            else if (t >= 64 && t <= strata::spec::DraftPolicy::kMaxT) size_mask_hi |= (1ull << (t - 64));
        }
    }
    FILE* f = std::fopen(argv[1], "r");
    if (!f) return 2;
    std::string l0, l1, l2;
    auto getline = [&](std::string& s) { s.clear(); int c; while ((c = std::fgetc(f)) != EOF && c != '\n') s.push_back((char) c); return c != EOF || !s.empty(); };
    while (getline(l0) && getline(l1) && getline(l2)) {   // '#name', prompt ids, output ids
        const std::string name = l0.substr(l0.empty() ? 0 : 1);
        const std::vector<int> prompt = parse(l1), out = parse(l2);
        if (out.size() < 4) continue;
        HostDrafter hd(cfg, prompt.size() + out.size() + 64);
        if (codec.ready()) hd.set_shadow_codec(codec.shadow_codec());
        hd.set_prompt_len(prompt.size());
        strata::spec::DraftPolicy policy(std::clamp(cfg.max_t, 2, strata::spec::DraftPolicy::kMaxT));
        if (use_policy) {
            std::vector<double> ctab((size_t) std::clamp(cfg.max_t, 2, strata::spec::DraftPolicy::kMaxT));
            for (size_t t = 0; t < ctab.size(); ++t) ctab[t] = c_of((int) t + 1) + mtp_ms;
            policy.set_fixed_costs(ctab.data(), (int) ctab.size(), 0);
            if (size_mask_lo != 0 || size_mask_hi != 0) policy.set_sizes(size_mask_lo, size_mask_hi);
        }
        std::vector<int> seq = prompt;
        seq.push_back(out[0]);
        size_t made = 1;   // out[0] is the pending token
        long rounds = 0, host_rounds = 0, tokens = 0, width_sum = 0, w64_rounds = 0;
        double ms = 0;
        long by_src[8] = {}, acc_src[8] = {}, dr_src[8] = {};
        double mtp_credit = 0;
        double cpu_us_sum = 0.0;
        while (made < out.size()) {
            const auto t_cpu0 = std::chrono::steady_clock::now();
            hd.sync(seq);
            int d[64], src = 0, match = 0;
            const int room = (int) std::min<size_t>((size_t) std::clamp(cfg.max_t, 2, 64), out.size() - made + 1);
            int nd = room >= 2 ? hd.propose(room - 1, d, &src, &match) : 0;
            const int raw_src = hd.last_source();
            if (use_policy && nd > 0) {
                const auto pk = policy.choose(3, nd, match);
                if (!pk.lookup || pk.t < 2) nd = 0;
                else nd = std::min(nd, pk.t - 1);
            }
            if (nd + 1 < min_gain_n) nd = 0;
            const double step_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_cpu0).count();
            cpu_us_sum += step_us;
            if (nd > 0) {
                int a = 0;
                while (a < nd && made + (size_t) a < out.size() && d[a] == out[made + (size_t) a]) ++a;
                const int keep = a + 1;   // a accepted drafts + the target's own token
                hd.observe(nd, a);
                if (use_policy) policy.observe(true, nd + 1, a, match, c_of(nd + 1) + mtp_ms);
                ++rounds; ++host_rounds;
                if (nd + 1 >= 16) ++w64_rounds;
                tokens += keep; width_sum += nd + 1;
                const int sb = (raw_src >= 0 && raw_src < 8) ? raw_src : src;
                by_src[sb]++; acc_src[sb] += a; dr_src[sb] += nd;
                ms += c_of(nd + 1) + mtp_ms;
                for (int j = 0; j < keep && made < out.size(); ++j) seq.push_back(out[made++]);
            } else {
                // an MTP round: width 3, keeps mtp_tok tokens on average (the measured figure of the kind), fractional credit
                mtp_credit += mtp_tok;
                const int keep = (int) mtp_credit;
                mtp_credit -= keep;
                const int k_emit = keep > 0 ? keep : 1;
                if (use_policy) policy.observe(false, 3, std::max(0, k_emit - 1), 0, c_of(3) + mtp_ms);
                ++rounds; tokens += k_emit; width_sum += 3;
                ms += c_of(3) + mtp_ms;
                for (int j = 0; j < k_emit && made < out.size(); ++j) seq.push_back(out[made++]);
            }
        }
        std::printf("%-14s out %5zu  rounds %5ld  tok/round %.2f  width %.1f  host %.0f%%  w16+ %.0f%%  src[lk %ld/%ld num %ld/%ld json %ld/%ld diff %ld/%ld line %ld/%ld]  cpu %.1fus  pred %.0f tok/s\n",
                    name.c_str(), out.size(), rounds, tokens / (double) std::max(1L, rounds), width_sum / (double) std::max(1L, rounds),
                    100.0 * host_rounds / std::max(1L, rounds), 100.0 * w64_rounds / std::max(1L, rounds),
                    acc_src[1], dr_src[1], acc_src[2], dr_src[2], acc_src[3], dr_src[3], acc_src[4], dr_src[4], acc_src[5], dr_src[5],
                    cpu_us_sum / (double) std::max(1L, rounds),
                    1000.0 * (out.size() - 1) / std::max(1e-9, ms));
    }
    std::fclose(f);
    return 0;
}
