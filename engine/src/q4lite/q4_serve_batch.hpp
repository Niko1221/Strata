// src/q4lite/q4_serve_batch.hpp - `strata-q4-lite --serve --parallel N`: continuous batching over the engine's batch slots (q4_engine.hpp select_slot / forward_batch).
//
// The protocol is the one the Python server already speaks to the other engines (docs/BATCHING.md), on top of the single-request lines of q4_serve.hpp:
//   INFO ... batch_slots=K           the slots the engine runs
//   BGEN <slot> <max_new> [keys] <ids>    read the prompt in <slot> (PP lines, [RESUME n]; the first token comes from the prompt's logits: T <id>, STAT, DONE), then BADM <slot> 1|0
//                                    (1 = the slot goes on decoding).  A free slot only (ERR BGEN: no such free slot).  The slot keeps its conversation: a later BGEN whose prompt extends it reads only the new tokens.
//   BCO <slot> <ids>                 read a prompt into a free slot ahead of its BGEN (the server's STRATA_COALESCE_PREFILL): all the BCO / BGEN prompts that arrived together are read in ONE pass over their rows;
//                                    BCOK <slot> <tokens> when the slot holds it (the logits of its last token are kept: the BGEN with the same prompt reads nothing: RESUME <tokens-1>)
//   BT <slot> <id>                   a token of a decoding slot, one per batched step
//   BDONE <slot> <generated> <stop|length|cancel|nonfinite> <ms>     (generated counts the admission's token)
//   BSTOP <slot>                     end that slot at its next step (BDONE ... cancel)
//   GEN ...                          the single request (slot 0; MTP when loaded) - only while no slot decodes (ERR GEN: batch slots busy)
//   STOP                             ends the request being read / the solo request at its next chunk / token
// One loop: new requests join between steps; each pass reads one prompt chunk (of the oldest admission, or of all the waiting ones together: one chunk of rows in all), then runs ONE decode step for every decoding slot (dense, hyper-connection,
// router and expert work batched over the slots' tokens; the recurrences per slot).  Greedy rows take the device argmax; sampled rows / penalties use the logits on the host.
// MTP (when loaded) runs for the single request only (the drafter holds one sequence); with the Loop on the engine has one slot and this loop is not used.
#pragma once

#include "q4_batch.hpp"
#include "q4_serve.hpp"
#include "../program/prefill_yield.hpp"   // STRATA_PREFILL_YIELD_TOKENS: the pass's tokens beside decoding slots

#include <functional>

namespace strata::q4lite {

inline int q4_serve_batch(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx, S = E.slots();
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d image_solo=1 loop=0 batch_slots=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.vision && E.mm_enabled() ? 1 : 0, S, cfg.extra_info.c_str(),
          cfg.slot_sig.empty() ? "" : " slot_files=1");
    proto("READY %d stop", max_ctx);

    bool mm_dirty = false;   // the engine's M-RoPE table holds a picture request's positions (picture requests run alone, as the single request)
    enum class St { Idle, Prefill, Decode };
    struct Sl {
        St st = St::Idle;
        GenReq q;
        std::vector<int> tok;       // the slot's conversation: the prompt and what it generated (the last token is pending: not fed yet while decoding)
        int fed = 0;                // positions of tok that are resident (== E.slot_pos(k) when valid)
        int T0 = 0, start = 0, done = 0, made = 0, limit = 0, pending = -1, goal = 0;   // goal: where the read of the prompt ends (T0)
        std::mt19937_64 rng;
        double t_prompt0 = 0, t_dec0 = 0, prompt_ms = 0;
        std::vector<float> lg;      // the logits of the prompt's last token (the first token)
        bool stop_req = false;
        bool co = false;            // BCO: the prompt is being read for a BGEN that comes later (no request yet)
        std::vector<float> colg;    // the logits of a BCO prompt's last token, kept for that BGEN (valid while the slot holds exactly that prompt: colg_ok)
        bool colg_ok = false;
        std::string held;           // a BGEN that arrived while the slot was still reading its BCO prompt
    };
    std::vector<Sl> sl(S);
    std::deque<int> adm;            // slots being read, oldest first
    LineInput in;
    in.start();
    std::string line, err;
    std::vector<int> cnt;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    auto any_decode = [&]() { for (const Sl& s : sl) if (s.st == St::Decode) return true; return false; };
    auto any_busy = [&]() { for (const Sl& s : sl) if (s.st != St::Idle) return true; return false; };

    // ---- the single request (GEN): slot 0, the engine's graph decode, MTP when loaded (the loop of q4_serve.hpp, on slot 0's conversation)
    auto solo = [&](const std::string& gline) -> int {
        GenReq q;
        std::string perr;
        in.stop.store(false);
        if (!parse_gen(gline, q, perr)) { proto("ERR %s", perr.c_str()); return 0; }
        const double t_pic0 = now_s();
        MmPrompt mp;
        const int pr = pictures_prepare(E, cfg, q, mp);   // pictures: encoded here, the run expanded, the M-RoPE table built (a single request only: the table is the engine's one)
        if (pr < 0) return 0;
        const bool mm_req = pr > 0;
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return 0; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return 0; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return 0; }
        Sl& s = sl[0];
        E.select_slot(0);
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { s.tok.clear(); s.fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (!mm_req && s.fed > 0 && E.pos() == s.fed && common >= s.fed && s.fed < T0) start = s.fed;
        if (start == 0) { E.reset(); s.fed = 0; }
        if (spec) spec->resume_at(start);
        s.tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        int done = start, last_off = 0, last_n = 0;
        bool cancelled = false;
        std::vector<float> lg;
        std::vector<const float*> crow;
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (mm_req) chunk_rows(E, mp, done, n, crow);
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) { proto("ERR mtp: %s", err.c_str()); return 1; }
            }
            done += n;
            s.fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            return 0;
        }
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            apply_penalties(lg.data(), V, q, s.tok, cnt);
            const int next = pick(lg.data(), V, q, rng);
            s.tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && !mm_req && made == 1) {
                SpecSampling sp;
                sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                    !spec->decode(s.tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto("T %d", t);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      if (in.stop.load()) { finish = "cancel"; return false; }
                                      return true;
                                  },
                                  [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, nullptr, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                s.fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                if (!E.forward(&s.tok.back(), 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                s.fed = E.pos();
                continue;
            }
            if (!E.forward(&next, 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            s.fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.reset(); if (spec) spec->reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
        return 0;
    };

    // ---- BGEN: take a free slot, set the request up (prefix reuse), queue it for its prompt chunks
    std::function<bool(int, bool)> finish_admission;   // (declared first: a BGEN whose prompt a BCO already read finishes at once)
    auto admit = [&](const std::string& bline, bool co) {
        const size_t p1 = bline.find(' ');
        const size_t p2 = p1 == std::string::npos ? p1 : bline.find(' ', p1 + 1);
        if (p2 == std::string::npos) { proto(co ? "ERR expected: BCO <slot> <ids>" : "ERR expected: BGEN <slot> <max_new> [key=value ...] <ids>"); return; }
        const int k = std::atoi(bline.substr(p1 + 1, p2 - p1 - 1).c_str());
        GenReq q;
        std::string perr;
        if (!parse_gen((co ? "GEN 1" : "GEN") + bline.substr(p2), q, perr)) { proto("ERR %s", perr.c_str()); return; }
        if (k < 0 || k >= S || sl[k].st != St::Idle) { proto(co ? "ERR BCO: no such free slot" : "ERR BGEN: no such free slot"); return; }
        if (q.has_image) { proto("ERR image: a picture request runs as a single request (GEN) while no other request is running"); return; }
        if (mm_dirty) {   // the last single request was a picture: the identity table back, and slot 0 starts over (its cells were rotated by the picture's positions)
            std::string e2;
            bool mf = false;
            const MmPrompt none;
            mm_table_for(E, false, none, mm_dirty, e2, mf);
            if (mf) { proto("ERR image: %s", e2.c_str()); return; }
            sl[0].tok.clear(); sl[0].fed = 0; sl[0].colg_ok = false;
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return; }
        if (!co) in.stop.store(false);   // a STOP that ended the single request just before this BGEN (the server stops the solo request and re-sends it as a slot) must not cancel this admission
        Sl& s = sl[k];
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        // the slot already holds exactly this prompt (a BCO read it, the logits of its last token are kept)
        const bool same = s.colg_ok && s.fed == T0 && static_cast<int>(s.tok.size()) == T0 && common == T0 && E.slot_pos(k) == T0 && s.colg.size() >= static_cast<size_t>(V);
        if (co && same) { proto("BCOK %d %d", k, T0); return; }
        s.q = q;
        s.rng.seed(q.seed ? q.seed : std::random_device{}());
        s.T0 = T0;
        s.limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        s.made = 0;
        s.stop_req = false;
        s.t_prompt0 = now_s();
        s.co = co;
        s.goal = T0;
        if (same) {   // nothing to read: the first token comes from the kept logits
            s.start = T0 - 1;
            s.done = T0;
            s.lg = std::move(s.colg);
            s.colg_ok = false;
            s.st = St::Prefill;
            adm.push_back(k);
            s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
            proto("RESUME %d", s.start);
            proto("PP %d %d %.0f %.1f", T0, T0, s.prompt_ms, 0.0);
            finish_admission(k, false);
            return;
        }
        s.colg_ok = false;
        s.colg.clear();
        s.colg.shrink_to_fit();
        int start = 0;
        if (s.fed > 0 && E.slot_pos(k) == s.fed && common >= s.fed && s.fed < T0) start = s.fed;
        E.select_slot(k);
        if (start == 0) { E.reset(); s.fed = 0; }
        if (k == 0 && spec) spec->reset();   // slot 0 is about to move without the drafter
        s.tok.assign(q.ids.begin(), q.ids.end());
        s.start = start;
        s.done = start;
        s.lg.clear();
        s.st = St::Prefill;
        if (start > 0 && !co) proto("RESUME %d", start);
        adm.push_back(k);
    };

    // the end of an admission: the first token from the prompt's logits, then DONE and BADM
    finish_admission = [&](int k, bool cancelled) -> bool {
        Sl& s = sl[k];
        adm.erase(std::find(adm.begin(), adm.end(), k));
        const char* finish = "length";
        int made = 0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", s.T0, s.prompt_ms, s.start);
            proto("BADM %d 0", k);
            s.st = St::Idle;
            return true;
        }
        bool goes_on = false;
        if (s.limit < 1) {
            finish = "length";
        } else if (s.lg.size() < static_cast<size_t>(V) || !finite_row(s.lg.data(), V)) {
            finish = "nonfinite";
        } else {
            apply_penalties(s.lg.data(), V, s.q, s.tok, cnt);
            const int next = pick(s.lg.data(), V, s.q, s.rng);
            s.tok.push_back(next);
            made = 1;
            s.made = 1;
            proto("T %d", next);
            if (is_eos(next)) finish = "stop";
            else if (s.limit <= 1) finish = "length";
            else if (in.stop.load()) finish = "cancel";
            else { goes_on = true; s.pending = next; }
        }
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=0.00 prefill_tps=%.1f", cfg.h2d_mb_per_tok,
              s.T0 - s.start > 0 ? (s.T0 - s.start) / std::max(1e-9, s.prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f 0.0 %s 0 0 %d 0 0", made, s.T0, s.prompt_ms, finish, s.start);
        proto("BADM %d %d", k, goes_on ? 1 : 0);
        if (goes_on) { s.st = St::Decode; s.t_dec0 = now_s(); }
        else s.st = St::Idle;
        return true;
    };

    auto end_slot = [&](int k, const char* finish) {
        Sl& s = sl[k];
        proto("BDONE %d %d %s %.1f", k, s.made, finish, (now_s() - s.t_dec0) * 1000.0);
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        s.st = St::Idle;
    };

    auto handle = [&](const std::string& l) -> int {   // 0 go on, 1 quit, 2 fatal
        if (l == "QUIT") return 1;
        if (l.empty()) return 0;
        if (l.rfind("BGEN ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 5);
            if (k >= 0 && k < S && sl[k].st == St::Prefill && sl[k].co) { sl[k].held = l; return 0; }   // the slot is still reading its BCO prompt: the BGEN follows it
            admit(l, false);
            return 0;
        }
        if (l.rfind("BCO ", 0) == 0) { admit(l, true); return 0; }
        if (l.rfind("BSTOP ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 6);
            if (k >= 0 && k < S) sl[k].stop_req = true;
            return 0;
        }
        if (l.rfind("BYIELD ", 0) == 0) return 0;   // (a prompt being read does not give way: it finishes)
        if (l.rfind("BSAVE ", 0) == 0 || l.rfind("BRESTORE ", 0) == 0) {   // slot files: an idle slot's conversation to / from a file, between two steps
            const bool save = l[1] == 'S';
            const size_t at = save ? 6 : 9;
            const size_t sp = l.find(' ', at);
            std::string path;
            Q4Engine::SlotFile r;
            if (sp == std::string::npos || !slot_file_path(l, sp + 1, path)) { slot_file_refused("invalid", "expected: BSAVE <slot> <path> / BRESTORE <slot> <path>"); return 0; }
            const int k = std::atoi(l.substr(at, sp - at).c_str());
            if (cfg.slot_sig.empty()) { slot_file_refused("invalid", "this engine was started without slot files"); return 0; }
            if (k < 0 || k >= S || sl[k].st != St::Idle || !sl[k].held.empty()) { slot_file_refused("invalid", "no such idle slot"); return 0; }
            Sl& s = sl[k];
            std::string e2;
            if (save) {
                if (k == 0 && mm_dirty) { slot_file_refused("invalid", "a conversation with pictures is not written out"); return 0; }
                const std::vector<int> held(s.tok.begin(), s.tok.begin() + std::min<size_t>(s.tok.size(), static_cast<size_t>(std::max(0, s.fed))));
                if (held.empty() || E.slot_pos(k) != s.fed) { slot_file_refused("invalid", "the slot holds no conversation"); return 0; }
                if (E.slot_save(k, held, cfg.slot_sig, path, r, e2)) slot_file_done(true, r);
                else slot_file_refused(r.kind, e2);
                return 0;
            }
            if (k == 0 && mm_dirty) {   // the identity M-RoPE table back first (slot 0 held a picture request)
                bool mf = false;
                const MmPrompt none;
                mm_table_for(E, false, none, mm_dirty, e2, mf);
                if (mf) { proto("ERR image: %s", e2.c_str()); return 2; }
            }
            std::vector<int> ids;
            const bool ok = E.slot_restore(k, cfg.slot_sig, path, ids, r, e2);
            if (k == 0 && spec) spec->reset();   // the drafter held slot 0's old conversation
            s.colg_ok = false;
            s.colg.clear();
            if (ok) { s.tok = ids; s.fed = static_cast<int>(ids.size()); slot_file_done(false, r); }
            else { s.tok.clear(); s.fed = 0; slot_file_refused(r.kind, e2); }
            return 0;
        }
        if (l.rfind("GEN ", 0) == 0) {
            if (any_busy()) { proto("ERR GEN: batch slots busy"); return 0; }
            return solo(l) ? 2 : 0;
        }
        proto("ERR expected: GEN / BGEN / BSTOP <slot> / STOP / QUIT");
        return 0;
    };

    std::vector<int> rows, ids, am, jk, jn, jw, jids;
    std::vector<float> lgall, jl;
    for (;;) {
        // ---- lines: block when there is nothing to run, otherwise take what has arrived
        if (!any_busy()) {
            if (!in.next(line)) break;
            const int h = handle(line);
            if (h == 1) break;
            if (h == 2) return 1;
            continue;
        }
        bool quit = false;
        while (in.try_next(line)) {
            const int h = handle(line);
            if (h == 1) { quit = true; break; }
            if (h == 2) return 1;
        }
        if (quit || (in.at_eof() && !any_busy())) break;

        // ---- one prompt chunk of the oldest admission
        // (STRATA_PREFILL_YIELD_TOKENS=N, opt-in: with a slot decoding the pass reads at most N tokens - prefill_yield.hpp; off, or with no slot
        // decoding, `pass` is cfg.chunk and nothing below changes - so the decode step below comes every N prompt tokens)
        const int pass = cfg.prefill_yield_tokens > 0 ? strata::program::prefill_yield::q4_pass_tokens(cfg.chunk, cfg.prefill_yield_tokens, cfg.prefill_yield_exact, any_decode())
                                                      : cfg.chunk;
        if (adm.size() > 1 || (adm.size() == 1 && sl[adm.front()].co)) {
            // several prompts at once (BGEN / BCO lines that arrived together): ONE pass over the rows of all of them, so every routed expert and dense weight is read once for all the prompts.
            // The pass holds at most one chunk of rows; the shortest remainders are served in full, the longer ones share what is left.
            std::vector<int> order(adm.begin(), adm.end());
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sl[a].goal - sl[a].done < sl[b].goal - sl[b].done; });
            int left = pass, cnt = static_cast<int>(order.size());
            jk.clear(); jn.clear(); jw.clear(); jids.clear();
            for (int k : order) {
                const Sl& s = sl[k];
                const int share = std::max(1, left / cnt--);
                const int take = std::min(std::min(s.goal - s.done, share), left);
                if (take < 1) continue;
                left -= take;
                jk.push_back(k);
                jn.push_back(take);
                jw.push_back(s.done + take >= s.goal ? 1 : 0);
                jids.insert(jids.end(), s.q.ids.begin() + s.done, s.q.ids.begin() + s.done + take);
            }
            jl.clear();
            if (!E.forward_segments(jk.data(), jn.data(), jw.data(), static_cast<int>(jk.size()), jids.data(), &jl, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            int lr = 0;
            const double tnow = now_s();
            bool stopped = false;
            for (size_t j = 0; j < jk.size(); ++j) {
                const int k = jk[j];
                Sl& s = sl[k];
                s.done += jn[j];
                s.fed = s.done;
                const float* row = jw[j] ? jl.data() + static_cast<size_t>(lr++) * V : nullptr;
                if (s.co) {
                    if (!jw[j]) continue;
                    s.colg.assign(row, row + V);
                    s.colg_ok = true;
                    s.co = false;
                    s.st = St::Idle;
                    adm.erase(std::find(adm.begin(), adm.end(), k));
                    proto("BCOK %d %d", k, s.T0);
                    if (!s.held.empty()) { std::string h = std::move(s.held); s.held.clear(); admit(h, false); }
                    continue;
                }
                s.prompt_ms = (tnow - s.t_prompt0) * 1000.0;
                proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
                if (jw[j]) { s.lg.assign(row, row + V); finish_admission(k, false); }
                else if (s.stop_req) finish_admission(k, true);
                else if (in.stop.load() && !stopped) { stopped = true; finish_admission(k, true); }   // STOP ends the oldest prompt still being read
            }
            if (stopped) in.stop.store(false);
        } else if (!adm.empty()) {
            const int k = adm.front();
            Sl& s = sl[k];
            E.select_slot(k);
            const int n = std::min(pass, s.T0 - s.done);
            const bool last = s.done + n >= s.T0;
            if (!last) E.hint_next(s.q.ids.data() + s.done + n, std::min(pass, s.T0 - s.done - n));
            s.lg.clear();
            if (!E.forward(s.q.ids.data() + s.done, n, last ? 1 : 0, last ? &s.lg : nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            s.done += n;
            s.fed = s.done;
            s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
            proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
            if (last) finish_admission(k, false);
            else if (in.stop.load() || s.stop_req) { in.stop.store(false); finish_admission(k, true); }
        }

        // ---- one decode step for every decoding slot
        rows.clear();
        ids.clear();
        bool need_lg = false;
        for (int k = 0; k < S; ++k) {
            Sl& s = sl[k];
            if (s.st != St::Decode) continue;
            if (s.stop_req) { end_slot(k, "cancel"); continue; }
            rows.push_back(k);
            ids.push_back(s.pending);
            need_lg = need_lg || s.q.temperature > 0.0f || s.q.has_penalty();
        }
        if (rows.empty()) continue;
        const int B = static_cast<int>(rows.size());
        am.assign(B, -1);
        if (!E.forward_batch(rows.data(), ids.data(), B, need_lg ? &lgall : nullptr, err, am.data())) { proto("ERR forward: %s", err.c_str()); return 1; }
        if (rows.front() == 0 && spec) spec->reset();
        for (int r = 0; r < B; ++r) {
            const int k = rows[r];
            Sl& s = sl[k];
            s.fed = E.slot_pos(k);
            int next = am[r];
            if (need_lg && (s.q.temperature > 0.0f || s.q.has_penalty())) {
                float* row = lgall.data() + static_cast<size_t>(r) * V;
                if (!finite_row(row, V)) { end_slot(k, "nonfinite"); continue; }
                apply_penalties(row, V, s.q, s.tok, cnt);
                next = pick(row, V, s.q, s.rng);
            }
            s.tok.push_back(next);
            ++s.made;
            proto("BT %d %d", k, next);
            if (is_eos(next)) end_slot(k, "stop");
            else if (s.made >= s.limit) end_slot(k, "length");
            else s.pending = next;
        }
    }
    return 0;
}

}  // namespace strata::q4lite
