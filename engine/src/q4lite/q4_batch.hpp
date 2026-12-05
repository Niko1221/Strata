// src/q4lite/q4_batch.hpp - drivers for the batch slots (--parallel N): the engine-level self test `--par-test` (prompts alone, then together; per-slot ids compared with the lone run,
// aggregate tok/s) and the helpers the serve scheduler uses.  Everything here runs through Q4Engine::select_slot / forward_batch (q4_engine.hpp).
#pragma once

#include "q4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::q4lite {

// prefill ids into the CURRENT slot from an empty state, chunk by chunk; the greedy token after the last id goes to *first
inline bool slot_prefill(Q4Engine& E, const std::vector<int>& ids, int chunk, int* first, std::string& err) {
    E.reset();
    size_t done = 0;
    int am = -1;
    while (done < ids.size()) {
        const int n = static_cast<int>(std::min<size_t>(chunk, ids.size() - done));
        const bool last = done + n == ids.size();
        if (!last) E.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(chunk, ids.size() - done - n)));
        if (!E.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &am : nullptr)) return false;
        done += n;
    }
    *first = am;
    return true;
}

// the engine's own single-sequence greedy decode (slot 0, CUDA graphs): the reference of a lone request
inline bool solo_greedy(Q4Engine& E, const std::vector<int>& ids, int gen, int chunk, std::vector<int>& out, double* decode_s, std::string& err) {
    out.clear();
    E.select_slot(0);
    int cur = -1;
    if (!slot_prefill(E, ids, chunk, &cur, err)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    for (int g = 0; g < gen; ++g) {
        out.push_back(cur);
        int nxt = -1;
        if (g + 1 < gen && !E.forward(&cur, 1, 1, nullptr, err, &nxt)) return false;
        cur = nxt;
    }
    if (decode_s) *decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    return true;
}

// all prompts together, prompt p in slot p (P <= E.slots()): every prompt is prefilled in its slot, then one batched step per token.  Rows are the P slots in order.
inline bool batch_greedy(Q4Engine& E, const std::vector<std::vector<int>>& prompts, int gen, int chunk, std::vector<std::vector<int>>& out, double* decode_s, std::string& err) {
    const int P = static_cast<int>(prompts.size());
    if (P < 1 || P > E.slots()) { err = "batch_greedy: " + std::to_string(P) + " prompts for " + std::to_string(E.slots()) + " slots"; return false; }
    out.assign(P, {});
    std::vector<int> cur(P, -1), rows(P), nxt(P, -1);
    for (int p = 0; p < P; ++p) {
        E.select_slot(p);
        if (!slot_prefill(E, prompts[p], chunk, &cur[p], err)) return false;
        rows[p] = p;
    }
    E.select_slot(0);
    if (E.opt.profile) E.profile_report(true);   // --profile: the report after the run is the batched decode steps only
    const auto t1 = std::chrono::steady_clock::now();
    for (int g = 0; g < gen; ++g) {
        for (int p = 0; p < P; ++p) out[p].push_back(cur[p]);
        if (g + 1 >= gen) break;
        if (!E.forward_batch(rows.data(), cur.data(), P, nullptr, err, nxt.data())) return false;
        cur = nxt;
    }
    if (decode_s) *decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    return true;
}

// --par-test: for groups of up to E.slots() prompts: the lone runs, the batched run, per-prompt identity and the aggregate decode rate
inline int par_selftest(Q4Engine& E, const std::vector<std::vector<int>>& plist, int gen, int chunk) {
    std::string err;
    const int S = E.slots();
    int n_same = 0, n_all = 0;
    double solo_s = 0, batch_s = 0;
    long solo_tok = 0, batch_tok = 0;
    for (size_t g0 = 0; g0 < plist.size(); g0 += S) {
        const size_t g1 = std::min(plist.size(), g0 + static_cast<size_t>(S));
        std::vector<std::vector<int>> grp(plist.begin() + g0, plist.begin() + g1), solo(grp.size()), bat;
        for (size_t i = 0; i < grp.size(); ++i) {
            double s = 0;
            if (!solo_greedy(E, grp[i], gen, chunk, solo[i], &s, err)) { std::fprintf(stderr, "par-test solo: %s\n", err.c_str()); return 1; }
            solo_s += s;
            solo_tok += gen - 1;
        }
        double bs = 0;
        if (E.opt.profile) E.profile_report(true);   // the profile below is the batched decode only (plus the prompts)
        if (!batch_greedy(E, grp, gen, chunk, bat, &bs, err)) { std::fprintf(stderr, "par-test batch: %s\n", err.c_str()); return 1; }
        batch_s += bs;
        if (E.opt.profile) std::printf("batch profile (%zu slots, %d steps):\n%s", grp.size(), gen - 1, E.profile_report(true).c_str());
        batch_tok += static_cast<long>(grp.size()) * (gen - 1);
        int same = 0;
        for (size_t i = 0; i < grp.size(); ++i) {
            const bool eq = solo[i] == bat[i];
            same += eq ? 1 : 0;
            ++n_all;
            n_same += eq ? 1 : 0;
            if (!eq) {
                size_t d = 0;
                while (d < solo[i].size() && d < bat[i].size() && solo[i][d] == bat[i][d]) ++d;
                std::printf("  prompt %zu: DIFFERENT, first difference at token %zu (alone %d, batch %d)\n", g0 + i, d, d < solo[i].size() ? solo[i][d] : -1, d < bat[i].size() ? bat[i][d] : -1);
            }
        }
        std::printf("group %zu..%zu (%zu slots): %d / %zu identical to the lone run; batch decode %.2f s (%.1f tok/s aggregate)\n", g0, g1 - 1, grp.size(), same, grp.size(), bs,
                    static_cast<double>(grp.size()) * (gen - 1) / std::max(1e-9, bs));
    }
    std::printf("PAR-TEST: %d / %d prompts identical to the lone run; lone %.1f tok/s (%ld tokens), batched %.1f tok/s aggregate (%ld tokens, %d slots)\n", n_same, n_all,
                solo_tok / std::max(1e-9, solo_s), solo_tok, batch_tok / std::max(1e-9, batch_s), batch_tok, S);
    return n_same == n_all ? 0 : 3;
}

}  // namespace strata::q4lite
